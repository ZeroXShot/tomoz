//! The HTTP server and the compaction loop.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinSet;

use crate::s3::{Gateway, handle};
use crate::store::Store;

/// Maximum time allowed to receive HTTP request headers (Slowloris guard).
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Abandoned multipart uploads older than this are reaped automatically.
const UPLOAD_MAX_AGE_SECS: u64 = 24 * 3600;

/// Base backoff after a failed compaction (doubles per failure up to 1 hour).
const BACKOFF_BASE_SECS: u64 = 60;
const BACKOFF_MAX_SECS: u64 = 3600;

/// Serves `gateway` on `listener` until `shutdown` resolves, then stops
/// accepting connections and waits (up to 30 s) for requests in flight.
///
/// # Errors
///
/// I/O errors of the listener.
pub async fn serve(
    gateway: Arc<Gateway>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()>,
) -> std::io::Result<()> {
    let limit = Arc::new(Semaphore::new(gateway.config.limits.max_connections));
    let graceful = hyper_util::server::graceful::GracefulShutdown::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            () = &mut shutdown => break,
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(a) => a,
                    Err(e) => {
                        tracing::warn!(error = %e, "accept failed");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                };
                let Ok(permit) = limit.clone().try_acquire_owned() else {
                    tracing::warn!(%peer, "connection limit reached, dropping connection");
                    continue;
                };
                let _ = stream.set_nodelay(true);
                let gw = gateway.clone();
                let conn = http1::Builder::new()
                    .timer(TokioTimer::new())
                    .header_read_timeout(HEADER_READ_TIMEOUT)
                    .keep_alive(true)
                    .serve_connection(TokioIo::new(stream), service_fn(move |req| handle(gw.clone(), req)));
                let watched = graceful.watch(conn);
                tokio::spawn(async move {
                    if let Err(e) = watched.await {
                        tracing::debug!(%peer, error = %e, "connection closed with an error");
                    }
                    drop(permit);
                });
            }
        }
    }
    tracing::info!("shutting down: waiting for requests in flight");
    tokio::select! {
        () = graceful.shutdown() => {}
        () = tokio::time::sleep(Duration::from_secs(30)) => tracing::warn!("requests still in flight after 30 s"),
    }
    Ok(())
}

/// Compacts quiet series forever (cancel the task to stop it).
pub async fn compactor(store: Arc<Store>, quiet: u64, min_objects: u32, interval: Duration, workers: usize) {
    let (_tx, rx) = watch::channel(false);
    compactor_until(store, quiet, min_objects, interval, workers, rx).await;
}

/// Compacts quiet series until `shutdown` becomes `true`, then waits for any
/// compactions already in progress to finish. Failed series back off
/// exponentially (reset when new objects arrive for the series).
pub async fn compactor_until(
    store: Arc<Store>,
    quiet: u64,
    min_objects: u32,
    interval: Duration,
    workers: usize,
    mut shutdown: watch::Receiver<bool>,
) {
    let slots = Arc::new(Semaphore::new(workers));
    let running = Arc::new(Mutex::new(HashSet::<String>::new()));
    let backoff = Arc::new(Mutex::new(HashMap::<String, (u32, Instant, i64)>::new()));
    let mut active = JoinSet::new();
    let mut last_reap = Instant::now();
    loop {
        while active.try_join_next().is_some() {}
        tokio::select! {
            res = shutdown.changed() => {
                if res.is_err() || *shutdown.borrow() {
                    break;
                }
            }
            () = tokio::time::sleep(interval) => {}
        }
        if *shutdown.borrow() {
            break;
        }
        if last_reap.elapsed() >= Duration::from_secs(3600) {
            last_reap = Instant::now();
            let s = store.clone();
            if let Ok(Ok(n)) = tokio::task::spawn_blocking(move || s.reap_uploads(UPLOAD_MAX_AGE_SECS)).await
                && n > 0
            {
                tracing::info!(reaped = n, "removed expired multipart uploads");
            }
        }
        let s = store.clone();
        let due = match tokio::task::spawn_blocking(move || s.due_with_activity(quiet, min_objects)).await {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                tracing::error!(error = %e, "listing series due for compaction failed");
                continue;
            }
            Err(_) => continue,
        };
        let now = Instant::now();
        for (series, last_put) in due {
            if *shutdown.borrow() {
                break;
            }
            {
                let mut bo = backoff.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(&(_, retry_at, failed_put)) = bo.get(&series) {
                    if last_put == failed_put && now < retry_at {
                        continue;
                    }
                    if last_put != failed_put {
                        bo.remove(&series);
                    }
                }
            }
            if !running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(series.clone()) {
                continue;
            }
            let permit = tokio::select! {
                res = shutdown.changed() => {
                    running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&series);
                    if res.is_err() || *shutdown.borrow() {
                        break;
                    }
                    continue;
                }
                p = slots.clone().acquire_owned() => match p {
                    Ok(p) => p,
                    Err(_) => {
                        running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&series);
                        return;
                    }
                }
            };
            let (s, r, bo) = (store.clone(), running.clone(), backoff.clone());
            active.spawn(async move {
                let name = series.replace('\u{0}', "/");
                let key = series.clone();
                let s2 = s.clone();
                let result = tokio::task::spawn_blocking(move || s2.compact(&key)).await;
                match result {
                    Ok(Ok(c)) if c.objects > 0 => {
                        bo.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&series);
                        tracing::info!(
                            series = %name,
                            objects = c.objects,
                            input_bytes = c.input_bytes,
                            archive_bytes = c.archive_bytes,
                            ratio = c.input_bytes as f64 / c.archive_bytes.max(1) as f64,
                            "compacted series"
                        );
                    }
                    Ok(Ok(_)) => {
                        bo.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&series);
                    }
                    Ok(Err(e)) => {
                        s.metrics().compaction_failures.inc();
                        let wait = record_failure(&bo, &series, last_put);
                        tracing::error!(series = %name, error = %e, retry_in_secs = wait, "compaction failed");
                    }
                    Err(e) => {
                        s.metrics().compaction_failures.inc();
                        let wait = record_failure(&bo, &series, last_put);
                        tracing::error!(series = %name, error = %e, retry_in_secs = wait, "compaction task panicked");
                    }
                }
                r.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&series);
                drop(permit);
            });
        }
    }
    if !active.is_empty() {
        tracing::info!(in_flight = active.len(), "waiting for compactions in progress");
    }
    while active.join_next().await.is_some() {}
}

fn record_failure(backoff: &Mutex<HashMap<String, (u32, Instant, i64)>>, series: &str, last_put: i64) -> u64 {
    let mut map = backoff.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let fails = map.get(series).map_or(0, |&(f, _, _)| f).saturating_add(1);
    let secs = BACKOFF_BASE_SECS.saturating_mul(1u64 << (fails - 1).min(6)).min(BACKOFF_MAX_SECS);
    map.insert(series.to_owned(), (fails, Instant::now() + Duration::from_secs(secs), last_put));
    secs
}
