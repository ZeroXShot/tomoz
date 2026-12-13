//! Memory-bounded cache of archive bytes, archive metadata and decoded slabs.
//!
//! Restoring one object from an archive needs the archive, its decompressed
//! metadata and the decoded slab of slices that holds the object's pixels.
//! Viewers read a series object after object, so caching the slab turns a
//! series read into one decode per slab instead of one per object.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

use lru::LruCache;
use tomoz_codec::Volume;

/// What a cache entry holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheKey {
    /// An archive file and its metadata.
    Archive(i64),
    /// A decoded slab: (archive, stack, slab index).
    Slab(i64, usize, usize),
}

/// An archive held in memory.
pub struct ArchiveEntry {
    /// The archive file.
    pub bytes: Vec<u8>,
    /// Its decompressed metadata.
    pub metadata: Vec<u8>,
}

/// A cached value.
#[derive(Clone)]
pub enum Cached {
    /// An archive.
    Archive(Arc<ArchiveEntry>),
    /// Decoded slices.
    Slab(Arc<Volume>),
}

impl Cached {
    fn bytes(&self) -> u64 {
        match self {
            Self::Archive(a) => (a.bytes.len() + a.metadata.len()) as u64,
            Self::Slab(v) => v.raw_bytes() as u64,
        }
    }
}

struct Inflight {
    done: Mutex<Option<Result<Cached, ()>>>,
    ready: Condvar,
}

struct Inner {
    lru: LruCache<CacheKey, Cached>,
    used: u64,
    inflight: HashMap<CacheKey, Arc<Inflight>>,
}

/// LRU cache with a byte budget and single-flight coalescing of misses.
pub struct Cache {
    inner: Mutex<Inner>,
    budget: u64,
}

struct InflightGuard<'a> {
    cache: &'a Cache,
    key: CacheKey,
    slot: Arc<Inflight>,
    finished: bool,
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.cache.lock().inflight.remove(&self.key);
            let mut done = self.slot.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            *done = Some(Err(()));
            self.slot.ready.notify_all();
        }
    }
}

impl Cache {
    /// An empty cache of at most `budget` bytes.
    #[must_use]
    pub fn new(budget: u64) -> Self {
        Self { inner: Mutex::new(Inner { lru: LruCache::unbounded(), used: 0, inflight: HashMap::new() }), budget }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The entry for `key`, marked as recently used.
    pub fn get(&self, key: &CacheKey) -> Option<Cached> {
        self.lock().lru.get(key).cloned()
    }

    /// Returns the cached entry for `key`, or calls `load` once even when
    /// several threads miss the same key concurrently. Returns `(value, hit)`,
    /// where `hit` is `true` for a cache hit or a coalesced wait.
    ///
    /// # Errors
    ///
    /// Any error returned by `load`.
    pub fn get_or_load<E>(&self, key: CacheKey, load: impl FnOnce() -> Result<Cached, E>) -> Result<(Cached, bool), E> {
        let waiter = {
            let mut inner = self.lock();
            if let Some(v) = inner.lru.get(&key) {
                return Ok((v.clone(), true));
            }
            if let Some(slot) = inner.inflight.get(&key) {
                Some(slot.clone())
            } else {
                let slot = Arc::new(Inflight { done: Mutex::new(None), ready: Condvar::new() });
                inner.inflight.insert(key, slot.clone());
                drop(inner);
                let mut guard = InflightGuard { cache: self, key, slot: slot.clone(), finished: false };
                let res = load();
                let outcome = match &res {
                    Ok(v) => {
                        self.insert(key, v.clone());
                        Ok(v.clone())
                    }
                    Err(_) => Err(()),
                };
                self.lock().inflight.remove(&key);
                {
                    let mut done = slot.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    *done = Some(outcome);
                    slot.ready.notify_all();
                }
                guard.finished = true;
                return res.map(|v| (v, false));
            }
        };
        if let Some(slot) = waiter {
            let mut done = slot.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            while done.is_none() {
                done = slot.ready.wait(done).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if let Some(Ok(v)) = done.as_ref() {
                return Ok((v.clone(), true));
            }
        }
        load().map(|v| (v, false))
    }

    /// Inserts an entry, evicting the least recently used ones beyond the
    /// budget. Entries larger than the whole budget are not kept.
    pub fn insert(&self, key: CacheKey, value: Cached) {
        let size = value.bytes();
        if size > self.budget {
            return;
        }
        let mut inner = self.lock();
        if let Some(old) = inner.lru.put(key, value) {
            inner.used -= old.bytes();
        }
        inner.used += size;
        while inner.used > self.budget {
            match inner.lru.pop_lru() {
                Some((_, v)) => inner.used -= v.bytes(),
                None => break,
            }
        }
    }

    /// Drops every entry of an archive.
    pub fn forget_archive(&self, id: i64) {
        let mut inner = self.lock();
        let keys: Vec<CacheKey> = inner
            .lru
            .iter()
            .map(|(k, _)| *k)
            .filter(|k| matches!(k, CacheKey::Archive(a) | CacheKey::Slab(a, _, _) if *a == id))
            .collect();
        for k in keys {
            if let Some(v) = inner.lru.pop(&k) {
                inner.used -= v.bytes();
            }
        }
    }

    /// Bytes in use.
    pub fn used(&self) -> u64 {
        self.lock().used
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab(n: usize) -> Cached {
        Cached::Slab(Arc::new(Volume::new(1, 1, n, 8, false, vec![0; n]).unwrap()))
    }

    #[test]
    fn evicts_least_recently_used_within_budget() {
        let c = Cache::new(100);
        c.insert(CacheKey::Slab(1, 0, 0), slab(20)); // 40 bytes (2 B/sample)
        c.insert(CacheKey::Slab(1, 0, 1), slab(20)); // 40 bytes
        assert!(c.get(&CacheKey::Slab(1, 0, 0)).is_some());
        c.insert(CacheKey::Slab(2, 0, 0), slab(20)); // 40 bytes -> evicts (1, 0, 1)
        assert_eq!(c.used(), 80);
        assert!(c.get(&CacheKey::Slab(1, 0, 1)).is_none(), "least recently used goes first");
        assert!(c.get(&CacheKey::Slab(1, 0, 0)).is_some());
        c.insert(CacheKey::Slab(3, 0, 0), slab(60)); // 120 > 100 -> rejected
        assert!(c.used() <= 100);
        c.forget_archive(1);
        assert!(c.get(&CacheKey::Slab(1, 0, 0)).is_none());
    }

    #[test]
    fn concurrent_misses_coalesce_into_one_load() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let cache = Arc::new(Cache::new(1 << 20));
        let loads = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (c, l, b) = (cache.clone(), loads.clone(), barrier.clone());
                std::thread::spawn(move || {
                    b.wait();
                    c.get_or_load(CacheKey::Slab(7, 0, 0), || -> Result<Cached, ()> {
                        l.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Ok(slab(10))
                    })
                    .unwrap()
                })
            })
            .collect();
        let hits = handles.into_iter().map(|h| h.join().unwrap().1).filter(|&hit| hit).count();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(hits, 7);
    }
}
