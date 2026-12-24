// The demo viewer: opens a Tomoz container — or compresses DICOM (.dcm /
// folders), NIfTI-1 (.nii / .nii.gz), NumPy (.npy) or a synthetic phantom —
// entirely in the browser, renders grayscale and RGB slices with zero-copy
// WASM tile random access, background adjacent-slab prefetching, and full
// SHA-256 verification.

import { colors, ditherTile, lamp, tileMap, wordmark } from "./pixel.mjs";

const $ = (id) => document.getElementById(id);

const SLAB_CACHE_MAX_BYTES = 128 << 20; // 128 MiB decoded slab LRU cache
const SLAB_CACHE_MIN_ENTRIES = 4;
const SLAB_CACHE_MAX_ENTRIES = 64;
const SCRUB_DEBOUNCE_MS = 75;
const SLAB_BADGE_DELAY_MS = 100;

// ---------------------------------------------------------------- workers

class WorkerClient {
  #worker;
  #pending = new Map();
  #nextId = 1;
  #onProgress = null;

  constructor(onProgress = null) {
    this.#onProgress = onProgress;
    this.#spawn();
  }

  #spawn() {
    this.#worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
    this.#worker.onmessage = ({ data: { id, progress, result, error } }) => {
      if (progress !== undefined) {
        if (this.#pending.has(id)) this.#onProgress?.(progress);
        return;
      }
      const p = this.#pending.get(id);
      if (!p) return;
      this.#pending.delete(id);
      if (error) p.reject(new Error(error));
      else p.resolve(result);
    };
    this.#worker.onerror = (ev) => {
      const err = new Error(ev?.message || "worker error");
      for (const p of this.#pending.values()) p.reject(err);
      this.#pending.clear();
    };
  }

  call(op, args = {}, transfer = []) {
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#worker.postMessage({ id, op, ...args }, transfer);
    });
  }

  abortAll(reason = "cancelled") {
    const err = new Error(reason);
    err.cancelled = true;
    for (const p of this.#pending.values()) p.reject(err);
    this.#pending.clear();
    this.#worker.terminate();
    this.#spawn();
  }

  terminate() {
    const err = new Error("worker closed");
    err.cancelled = true;
    for (const p of this.#pending.values()) p.reject(err);
    this.#pending.clear();
    this.#worker.terminate();
  }
}

const encodeWorker = new WorkerClient((p) => updateBusyProgress(p));
const decodeWorker = new WorkerClient();
let prefetchWorker = null; // lazily created for multi-slab containers

// ---------------------------------------------------------------- formatting & log

const fmt = new Intl.NumberFormat("en-US");
const bytesText = (n) => `${fmt.format(n)} B`;
const ms = (t) => `${t.toFixed(1)} ms`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function log(text) {
  const line = document.createElement("li");
  const t = new Date();
  const time = document.createElement("time");
  time.textContent = t.toTimeString().slice(0, 8);
  line.append(time, document.createTextNode(text));
  $("log").prepend(line);
  while ($("log").children.length > 40) $("log").lastChild.remove();
}

// Lamp states, redrawn when the theme changes.
const lamps = { "status-lamp": "off", "verify-lamp": "off" };
function setLamp(id, state) {
  lamps[id] = state;
  lamp($(id), state);
}

function setStatus(state, text) {
  setLamp("status-lamp", state);
  $("status").textContent = text;
}

// ---------------------------------------------------------------- busy / progress UI

const busy = {
  active: false,
  baseLabel: "",
  detail: "",
  startedAt: 0,
  tickTimer: null,
  dots: 0,
  cancelFn: null,
  done: null,
  total: null,
};

function renderBusyFrame() {
  if (!busy.active) return;
  const suffix = ".".repeat((busy.dots % 3) + 1);
  const elapsed = ((performance.now() - busy.startedAt) / 1000).toFixed(1);
  const pct =
    busy.done !== null && busy.total > 0 ? ` (${Math.min(100, Math.round((100 * busy.done) / busy.total))}%)` : "";
  const title = `${busy.baseLabel}${pct}${suffix}`;
  $("status").textContent = `${title} · ${elapsed} s`;
  $("overlay-title").textContent = title;
  $("overlay-detail").textContent = busy.detail;
  $("overlay-elapsed").textContent = `${elapsed} s elapsed`;
}

function setProgressBars(done, total) {
  busy.done = done;
  busy.total = total;
  const bars = [
    [$("status-progress"), $("status-progress-fill")],
    [$("overlay-progress"), $("overlay-progress-fill")],
  ];
  const determinate = done !== null && total > 0;
  const pct = determinate ? `${Math.max(2, Math.min(100, (100 * done) / total)).toFixed(1)}%` : "";
  for (const [bar, fill] of bars) {
    bar.hidden = false;
    bar.classList.toggle("indeterminate", !determinate);
    fill.style.width = determinate ? pct : "";
  }
}

function beginBusy({ label, detail = "", done = null, total = null, onCancel = null, showOverlay = true }) {
  endBusy();
  busy.active = true;
  busy.baseLabel = label;
  busy.detail = detail;
  busy.startedAt = performance.now();
  busy.dots = 0;
  busy.cancelFn = onCancel;
  setLamp("status-lamp", "busy");
  setProgressBars(done, total);
  $("overlay-cancel").hidden = !onCancel;
  $("stage-overlay").hidden = !showOverlay;
  renderBusyFrame();
  busy.tickTimer = setInterval(() => {
    busy.dots++;
    renderBusyFrame();
  }, 300);
}

function updateBusyProgress({ label, detail, done = null, total = null }) {
  if (!busy.active) return;
  if (label !== undefined) busy.baseLabel = label;
  if (detail !== undefined) busy.detail = detail;
  setProgressBars(done, total);
  renderBusyFrame();
}

function endBusy() {
  if (busy.tickTimer) {
    clearInterval(busy.tickTimer);
    busy.tickTimer = null;
  }
  busy.active = false;
  busy.cancelFn = null;
  $("status-progress").hidden = true;
  $("stage-overlay").hidden = true;
  $("overlay-cancel").hidden = true;
}

// Corner slab decode badge (shown only when a cold slab decode takes > 100 ms)
const slabBadge = {
  delayTimer: null,
  dotTimer: null,
  dots: 0,
  slabIndex: -1,
};

function showSlabBadgeDelayed(slabIndex) {
  hideSlabBadge();
  slabBadge.slabIndex = slabIndex;
  slabBadge.delayTimer = setTimeout(() => {
    slabBadge.dots = 0;
    const tick = () => {
      const suffix = ".".repeat((slabBadge.dots % 3) + 1);
      $("slab-badge-text").textContent = `Decoding slab ${slabBadge.slabIndex + 1}${suffix}`;
      slabBadge.dots++;
    };
    tick();
    $("slab-badge").hidden = false;
    slabBadge.dotTimer = setInterval(tick, 280);
  }, SLAB_BADGE_DELAY_MS);
}

function hideSlabBadge() {
  if (slabBadge.delayTimer) {
    clearTimeout(slabBadge.delayTimer);
    slabBadge.delayTimer = null;
  }
  if (slabBadge.dotTimer) {
    clearInterval(slabBadge.dotTimer);
    slabBadge.dotTimer = null;
  }
  slabBadge.slabIndex = -1;
  $("slab-badge").hidden = true;
}

// ---------------------------------------------------------------- main-thread slab LRU cache

const slabCache = new Map(); // slabIndex -> Int16Array | Uint16Array (LRU by insertion order)
let slabCacheBytes = 0;

function clearSlabCache() {
  slabCache.clear();
  slabCacheBytes = 0;
}

function getCachedSlab(index) {
  const data = slabCache.get(index);
  if (!data) return null;
  slabCache.delete(index);
  slabCache.set(index, data);
  return data;
}

function putCachedSlab(index, data) {
  if (slabCache.has(index)) {
    slabCacheBytes -= slabCache.get(index).byteLength;
    slabCache.delete(index);
  }
  slabCache.set(index, data);
  slabCacheBytes += data.byteLength;
  while (
    slabCache.size > SLAB_CACHE_MIN_ENTRIES &&
    (slabCacheBytes > SLAB_CACHE_MAX_BYTES || slabCache.size > SLAB_CACHE_MAX_ENTRIES)
  ) {
    const oldestKey = slabCache.keys().next().value;
    slabCacheBytes -= slabCache.get(oldestKey).byteLength;
    slabCache.delete(oldestKey);
  }
}

// ---------------------------------------------------------------- state

const view = {
  info: null,
  bytes: 0,
  generation: 0, // incremented every time a new container is mounted
  z: 0,
  shown: -1,
  decoding: false,
  scrubTimer: null,
  pixels: null, // current slice subarray/view
  imageData: null, // reused ImageData buffer
  tileMapKey: "",
  window: 400,
  level: 40,
  auto: true,
  invert: false,
  profile: "turbo", // currently selected profile button
  committedProfile: "turbo", // profile of the currently displayed container
  version: 2,
  committedVersion: 2,
  committedLabel: "",
  downloadName: "volume.tmz",
  lastSource: null, // { volume, label, metadata, details, tileOptions } for re-compression
  containerBytes: null, // compressed .tmz Uint8Array (for Save & prefetch worker)
  prefetching: new Set(),
  prefetchReady: false,
  prefetchRunning: false,
  prefetchQueue: [],
};

// ---------------------------------------------------------------- header

function row(term, value, wide = false) {
  const dt = document.createElement("dt");
  dt.textContent = term;
  const dd = document.createElement("dd");
  dd.textContent = value;
  if (wide) dd.className = "wide";
  return [dt, dd];
}

function showHeader(info, bytes, encoded) {
  const channels = info.channels || 1;
  const samples = info.depth * info.height * info.width * channels;
  const stripes = Math.ceil(info.height / info.stripe);
  const slabs = Math.ceil(info.depth / info.slab);
  const shapeText =
    channels === 3
      ? `${info.depth} × ${info.height} × ${info.width} × 3 (RGB)`
      : `${info.depth} × ${info.height} × ${info.width}`;
  const fmtText = `TMZ${info.version || 1} (${info.predictor || "neural"}${info.colorTransform === "ycocgr" ? " + YCoCg-R" : ""})`;
  const items = [
    row("format", fmtText),
    row("shape", shapeText),
    row("samples", `${info.bits}-bit ${info.signed ? "signed" : "unsigned"}${channels === 3 ? " RGB" : ""}`),
    row("tiles", `${info.tiles}: ${plural(slabs, "slab")} of ${info.slab} slices × ${plural(stripes, "stripe")} of ${info.stripe} rows`),
    row("packing", info.packed ? "histogram" : "none"),
    row("container", bytesText(bytes)),
    row("rate", `${((8 * bytes) / samples).toFixed(3)} bits per ${channels === 3 ? "sample" : "voxel"}`),
    row("ratio", `${((2 * samples) / bytes).toFixed(2)} : 1 against 16-bit samples`),
  ];
  if (info.metadataBytes > 0) {
    items.push(row("metadata", `${bytesText(info.metadataBytes)}${encoded?.details?.niftiHeaderPreserved ? " (NIfTI-1 header)" : ""}`));
  }
  if (encoded) {
    const mbs = encoded.rawBytes / 1e6 / Math.max(1e-6, encoded.seconds);
    items.splice(
      5,
      0,
      row("encoded", `${encoded.source} [${encoded.profile}], ${(encoded.seconds * 1000).toFixed(0)} ms (${mbs.toFixed(1)} MB/s)`),
    );
    const d = encoded.details;
    if (d?.modality) items.push(row("modality", d.modality));
    if (d?.spacingMm) items.push(row("spacing", `${d.spacingMm.map((v) => v.toFixed(2)).join(" × ")} mm`));
    else if (d?.pixelSpacing) {
      const sp = d.sliceThickness
        ? `${d.sliceThickness.toFixed(2)} × ${d.pixelSpacing[0].toFixed(2)} × ${d.pixelSpacing[1].toFixed(2)} mm`
        : `${d.pixelSpacing[0].toFixed(2)} × ${d.pixelSpacing[1].toFixed(2)} mm`;
      items.push(row("spacing", sp));
    }
    if (d?.seriesUid) items.push(row("series UID", d.seriesUid, true));
  }
  if (info.predictor !== "turbo") {
    items.push(row("2-D model", info.model2d, true));
    items.push(row("3-D model", info.model3d, true));
  }
  items.push(row("SHA-256", info.sha256, true));
  $("header").replaceChildren(...items.flat());
}

// ---------------------------------------------------------------- slices & rendering

// Fast 1st–99th percentile auto-window (computed once on open or when clicking
// "Auto W/L", instead of sorting 40K values on every slice change).
function autoWindow(pixels) {
  if ((view.info?.channels || 1) === 3) {
    const maxVal = (1 << view.info.bits) - 1;
    view.window = Math.max(1, maxVal);
    view.level = Math.round(maxVal / 2);
    return;
  }
  const step = Math.max(1, Math.floor(pixels.length / 8192));
  let min = Infinity;
  for (let i = 0; i < pixels.length; i += step) {
    if (pixels[i] < min) min = pixels[i];
  }
  const sample = [];
  for (let i = 0; i < pixels.length; i += step) {
    if (pixels[i] !== min) sample.push(pixels[i]);
  }
  if (sample.length === 0) sample.push(min);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.01)];
  const hi = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.99))];
  view.window = Math.max(1, hi - lo);
  view.level = Math.round((hi + lo) / 2);
}

function render() {
  const { info, pixels } = view;
  if (!info || !pixels) return;
  const canvas = $("view");
  if (canvas.width !== info.width || canvas.height !== info.height) {
    canvas.width = info.width;
    canvas.height = info.height;
    view.imageData = null;
  }
  const g = canvas.getContext("2d");
  if (!view.imageData || view.imageData.width !== info.width || view.imageData.height !== info.height) {
    view.imageData = g.createImageData(info.width, info.height);
  }
  const image = view.imageData;
  const lo = view.level - view.window / 2;
  const scale = 255 / view.window;
  const out = image.data;
  if ((info.channels || 1) === 3) {
    const nPix = info.width * info.height;
    for (let i = 0, s = 0, j = 0; i < nPix; i++, s += 3, j += 4) {
      let r = ((pixels[s] - lo) * scale) | 0;
      let gr = ((pixels[s + 1] - lo) * scale) | 0;
      let b = ((pixels[s + 2] - lo) * scale) | 0;
      out[j] = r < 0 ? 0 : r > 255 ? 255 : r;
      out[j + 1] = gr < 0 ? 0 : gr > 255 ? 255 : gr;
      out[j + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      out[j + 3] = 255;
    }
    $("wl").textContent = view.auto ? `RGB ${info.bits}-bit (true color)` : `RGB W ${view.window}  L ${view.level}`;
  } else {
    const invert = view.invert;
    for (let i = 0, j = 0; i < pixels.length; i++, j += 4) {
      let v = ((pixels[i] - lo) * scale) | 0;
      if (v < 0) v = 0;
      else if (v > 255) v = 255;
      if (invert) v = 255 - v;
      out[j] = v;
      out[j + 1] = v;
      out[j + 2] = v;
      out[j + 3] = 255;
    }
    $("wl").textContent = `W ${view.window}  L ${view.level}${view.auto ? "  (auto)" : ""}${invert ? "  (inv)" : ""}`;
  }
  g.putImageData(image, 0, 0);
  fitCanvas();
}

function fitCanvas() {
  const { info } = view;
  if (!info) return;
  const box = $("stage");
  const k = Math.min(box.clientWidth / info.width, box.clientHeight / info.height);
  const scale = k >= 1 ? Math.floor(k) : k;
  $("view").style.width = `${Math.max(1, Math.floor(info.width * scale))}px`;
  $("view").style.height = `${Math.max(1, Math.floor(info.height * scale))}px`;
}

function drawTiles(force = false) {
  const { info } = view;
  if (!info) return;
  const slabs = Math.ceil(info.depth / info.slab);
  const stripes = Math.ceil(info.height / info.stripe);
  const current = Math.floor(view.z / info.slab);
  const cached = [...slabCache.keys()];
  const prefetching = [...view.prefetching];
  const key = `${slabs}:${stripes}:${current}:${cached.join(",")}:${prefetching.join(",")}:${$("tiles").parentElement.clientWidth}`;
  if (!force && key === view.tileMapKey) return;
  view.tileMapKey = key;
  tileMap($("tiles"), { slabs, stripes, current, cached, prefetching });
}

function sliceViewFromSlab(slabData, slabIndex, z) {
  const { info } = view;
  const channels = info.channels || 1;
  const plane = info.height * info.width * channels;
  const offset = (z - slabIndex * info.slab) * plane;
  return slabData.subarray(offset, offset + plane);
}

// ---------------------------------------------------------------- background prefetching

function schedulePrefetch(currentSlab) {
  if (!view.info || !view.prefetchReady || !prefetchWorker) return;
  const totalSlabs = Math.ceil(view.info.depth / view.info.slab);
  if (totalSlabs <= 1) return;
  const candidates = [currentSlab + 1, currentSlab - 1, currentSlab + 2, currentSlab - 2].filter(
    (s) => s >= 0 && s < totalSlabs && !slabCache.has(s) && !view.prefetching.has(s),
  );
  view.prefetchQueue = candidates;
  drainPrefetch();
}

async function drainPrefetch() {
  if (view.prefetchRunning || !view.prefetchReady || !prefetchWorker) return;
  const gen = view.generation;
  view.prefetchRunning = true;
  try {
    while (view.prefetchQueue.length > 0 && view.generation === gen) {
      const s = view.prefetchQueue.shift();
      if (slabCache.has(s) || view.prefetching.has(s)) continue;
      view.prefetching.add(s);
      drawTiles();
      try {
        const r = await prefetchWorker.call("decodeSlab", { slabIndex: s });
        if (view.generation !== gen) break;
        putCachedSlab(s, r.data);
      } catch (e) {
        if (e?.cancelled) break;
      } finally {
        view.prefetching.delete(s);
        if (view.generation === gen) drawTiles();
      }
    }
  } finally {
    view.prefetchRunning = false;
  }
}

// ---------------------------------------------------------------- slice display

function presentCachedSlice(z, slabIndex, slabData, runAutoWindow = false) {
  view.pixels = sliceViewFromSlab(slabData, slabIndex, z);
  view.shown = z;
  if (runAutoWindow) autoWindow(view.pixels);
  render();
  drawTiles();
  schedulePrefetch(slabIndex);
}

async function showSlice(z, { fromSlider = false, initWindow = false } = {}) {
  if (!view.info) return;
  z = Math.max(0, Math.min(view.info.depth - 1, z));
  view.z = z;
  $("slice").value = String(z);
  $("slice-label").textContent = `slice ${z + 1} / ${view.info.depth}`;

  const slabIndex = Math.floor(z / view.info.slab);
  const cached = getCachedSlab(slabIndex);
  if (cached) {
    if (view.scrubTimer) {
      clearTimeout(view.scrubTimer);
      view.scrubTimer = null;
    }
    presentCachedSlice(z, slabIndex, cached, initWindow);
    return;
  }

  drawTiles();

  // While actively dragging the range slider across uncached slabs, debounce
  // the WASM decode briefly so dragging from slice 1 to 200 skips intermediate
  // slabs instead of queuing work behind them.
  if (fromSlider) {
    if (view.scrubTimer) clearTimeout(view.scrubTimer);
    view.scrubTimer = setTimeout(() => {
      view.scrubTimer = null;
      decodeLatestSlab(initWindow);
    }, SCRUB_DEBOUNCE_MS);
    return;
  }
  await decodeLatestSlab(initWindow);
}

async function decodeLatestSlab(initWindow = false) {
  if (view.decoding || !view.info) return;
  const gen = view.generation;
  view.decoding = true;
  let needWindow = initWindow;
  try {
    while (view.shown !== view.z && view.generation === gen && view.info) {
      const wantZ = view.z;
      const wantSlab = Math.floor(wantZ / view.info.slab);
      const cached = getCachedSlab(wantSlab);
      if (cached) {
        presentCachedSlice(wantZ, wantSlab, cached, needWindow);
        needWindow = false;
        continue;
      }
      showSlabBadgeDelayed(wantSlab);
      const r = await decodeWorker.call("decodeSlab", { slabIndex: wantSlab });
      hideSlabBadge();
      if (view.generation !== gen) return;
      putCachedSlab(wantSlab, r.data);
      const z0 = wantSlab * view.info.slab;
      const z1 = Math.min(view.info.depth, z0 + view.info.slab);
      const stripes = Math.ceil(view.info.height / view.info.stripe);
      log(`decoded slab ${wantSlab} (slices ${z0 + 1}–${z1}, ${plural(stripes, "tile")}) in ${ms(r.ms)}`);
      // If the user kept scrolling inside this same slab while it decoded, show
      // their latest slice immediately!
      const showZ = Math.floor(view.z / view.info.slab) === wantSlab ? view.z : wantZ;
      presentCachedSlice(showZ, wantSlab, r.data, needWindow);
      needWindow = false;
    }
  } catch (e) {
    hideSlabBadge();
    if (!e?.cancelled && view.generation === gen) {
      setStatus("fail", e.message);
      log(`error: ${e.message}`);
    }
  } finally {
    hideSlabBadge();
    view.decoding = false;
  }
}

// ---------------------------------------------------------------- opening & mounting

function suggestedTmzName(label) {
  const clean = String(label || "volume")
    .replace(/\.nii\.gz$/i, "")
    .replace(/\.(tmz|nii|dcm|dicom|ima|npy)$/i, "")
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return `${clean || "volume"}.tmz`;
}

function updateProfileButtons(workingProfile = null) {
  for (const b of document.querySelectorAll("[data-profile]")) {
    const p = b.dataset.profile;
    b.setAttribute("aria-pressed", String(p === view.profile));
    b.classList.toggle("working", p === workingProfile);
  }
}

async function mountContainer(result, label, { keepSlice = false, keepWindow = false } = {}) {
  const gen = ++view.generation;
  if (view.scrubTimer) {
    clearTimeout(view.scrubTimer);
    view.scrubTimer = null;
  }
  hideSlabBadge();
  clearSlabCache();
  view.prefetching.clear();
  view.prefetchQueue = [];
  view.prefetchReady = false;
  if (prefetchWorker) {
    prefetchWorker.abortAll("new container");
  }

  const containerBytes = result.containerBytes;
  view.containerBytes = containerBytes;
  if (result.source !== undefined) view.lastSource = result.source;
  else if (result.kind === "tmz") view.lastSource = null;

  // Pin container zero-copy inside decodeWorker's WASM memory.
  await decodeWorker.call("loadContainer", { bytes: containerBytes });
  if (view.generation !== gen) return;

  const prevZ = view.z;
  view.info = result.info;
  view.bytes = result.bytes;
  view.shown = -1;
  view.tileMapKey = "";
  if (!keepWindow) {
    view.auto = true;
    view.invert = result.encoded?.details?.photometric === "MONOCHROME1";
  }
  view.committedProfile = result.encoded?.profile || view.profile;
  view.committedVersion = result.info.version || 2;
  view.committedLabel = label;
  view.downloadName = suggestedTmzName(result.encoded?.source || label);

  showHeader(result.info, result.bytes, result.encoded);
  $("slice").max = String(result.info.depth - 1);
  $("slice").disabled = result.info.depth < 2;
  $("verify").disabled = false;
  $("save").hidden = !result.encoded;
  setLamp("verify-lamp", "off");
  $("verify-result").textContent = "";
  document.body.classList.add("loaded");
  updateProfileButtons(null);
  endBusy();
  setStatus("on", label);

  if (result.encoded) {
    const d = result.encoded.details;
    const extra =
      d?.filesSkipped > 0
        ? ` (${d.filesUsed} used, ${d.filesSkipped} skipped${d.seriesCount > 1 ? ` across ${d.seriesCount} series` : ""})`
        : "";
    log(
      `compressed ${label} [${result.encoded.profile}]: ${bytesText(result.encoded.rawBytes)} → ${bytesText(result.bytes)}${extra}`,
    );
  } else {
    log(`opened ${label}`);
  }

  // Lazily warm background prefetch worker for multi-slab containers so
  // adjacent slabs pre-decode on a second CPU core.
  const totalSlabs = Math.ceil(result.info.depth / result.info.slab);
  if (totalSlabs > 1) {
    if (!prefetchWorker) prefetchWorker = new WorkerClient();
    prefetchWorker
      .call("loadContainer", { bytes: containerBytes })
      .then(() => {
        if (view.generation !== gen) return;
        view.prefetchReady = true;
        schedulePrefetch(Math.floor(view.z / view.info.slab));
      })
      .catch(() => {});
  }

  const targetZ = keepSlice ? Math.min(prevZ, result.info.depth - 1) : Math.floor(result.info.depth / 2);
  await showSlice(targetZ, { initWindow: !keepWindow });
}

let activeJobId = 0;

async function openFileList(fileList) {
  const files = Array.from(fileList).filter((f) => f && f.size > 0);
  if (files.length === 0) return;
  const jobId = ++activeJobId;
  encodeWorker.abortAll("replaced by new open");
  const label = files.length === 1 ? files[0].name : `${files.length} files`;
  const lower = files[0].name.toLowerCase();
  const isTmz = files.length === 1 && lower.endsWith(".tmz");

  beginBusy({
    label: isTmz ? `opening ${label}` : `reading ${label}`,
    detail: files.length > 1 ? `0 / ${files.length} files` : `${bytesText(files[0].size)}`,
    done: files.length > 1 ? 0 : null,
    total: files.length > 1 ? files.length : null,
    onCancel: () => {
      activeJobId++;
      encodeWorker.abortAll("cancelled by user");
      endBusy();
      updateProfileButtons(null);
      if (view.info) setStatus("on", view.committedLabel);
      else setStatus("off", "cancelled");
      log(`cancelled opening ${label}`);
    },
  });

  try {
    const payloads = [];
    const transfers = [];
    for (let i = 0; i < files.length; i++) {
      if (activeJobId !== jobId) return;
      const f = files[i];
      const buf = await f.arrayBuffer();
      payloads.push({ name: f.webkitRelativePath || f.name, bytes: buf });
      transfers.push(buf);
      if (files.length > 1 && ((i + 1) % 8 === 0 || i + 1 === files.length)) {
        updateBusyProgress({
          label: `reading ${files.length} files`,
          detail: `${i + 1} / ${files.length} files loaded`,
          done: i + 1,
          total: files.length,
        });
      }
    }
    if (activeJobId !== jobId) return;
    if (!isTmz) {
      updateBusyProgress({
        label: `compressing ${label} (${view.profile})`,
        detail: "preparing volume in WebAssembly",
        done: null,
        total: null,
      });
    }
    const res = await encodeWorker.call(
      "parseAndEncode",
      { files: payloads, profile: view.profile, version: view.version },
      transfers,
    );
    if (activeJobId !== jobId) return;
    await mountContainer(res, res.encoded?.source || files[0].name);
  } catch (e) {
    if (e?.cancelled || activeJobId !== jobId) return;
    endBusy();
    updateProfileButtons(null);
    setStatus("fail", e.message);
    log(`error: ${e.message}`);
  }
}

async function collectDroppedFiles(dataTransfer) {
  const items = Array.from(dataTransfer.items || []);
  const entries = items.map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (entries.length === 0) return Array.from(dataTransfer.files || []);
  const out = [];
  const walk = async (entry) => {
    if (entry.isFile) {
      const f = await new Promise((resolve, reject) => entry.file(resolve, reject));
      out.push(f);
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (batch.length === 0) break;
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const e of entries) await walk(e);
  return out;
}

async function openUrl(url) {
  const jobId = ++activeJobId;
  beginBusy({ label: `fetching ${url}`, detail: "downloading container" });
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const buffer = await response.arrayBuffer();
    if (activeJobId !== jobId) return;
    const name = new URL(url, location.href).pathname.split("/").pop() || "container";
    const res = await encodeWorker.call(
      "parseAndEncode",
      { files: [{ name, bytes: buffer }], profile: view.profile, version: view.version },
      [buffer],
    );
    if (activeJobId !== jobId) return;
    await mountContainer(res, name);
  } catch (e) {
    if (e?.cancelled || activeJobId !== jobId) return;
    endBusy();
    setStatus("fail", `${url}: ${e.message}`);
  }
}

async function verify() {
  $("verify").disabled = true;
  setLamp("verify-lamp", "busy");
  let vDots = 0;
  const vStart = performance.now();
  const vTimer = setInterval(() => {
    const suffix = ".".repeat((vDots++ % 3) + 1);
    const sec = ((performance.now() - vStart) / 1000).toFixed(1);
    $("verify-result").textContent = `decoding every tile and checking SHA-256${suffix} (${sec} s)`;
  }, 300);
  $("verify-result").textContent = "decoding every tile and checking SHA-256.";
  try {
    const r = await decodeWorker.call("verify");
    clearInterval(vTimer);
    const ok = r.digest === r.expected;
    setLamp("verify-lamp", ok ? "on" : "fail");
    $("verify-result").textContent = ok
      ? `bit-exact: WebCrypto SHA-256 of the ${bytesText(r.rawBytes)} decoded equals the header (${ms(r.decodeMs)}, ${(r.rawBytes / 1e3 / r.decodeMs).toFixed(1)} MB/s)`
      : `MISMATCH: decoded ${r.digest}`;
    log(ok ? `verified full decode in ${ms(r.decodeMs)}` : "verification failed");
  } catch (e) {
    clearInterval(vTimer);
    setLamp("verify-lamp", "fail");
    $("verify-result").textContent = e.message;
  } finally {
    $("verify").disabled = false;
  }
}

function save() {
  if (!view.containerBytes) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([view.containerBytes], { type: "application/octet-stream" }));
  a.download = view.downloadName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}

// ---------------------------------------------------------------- theme & profile

function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
  for (const b of document.querySelectorAll("[data-set-theme]")) {
    const active = (theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "carbon" : "paper")) === b.dataset.setTheme;
    b.setAttribute("aria-pressed", String(active));
  }
  document.documentElement.style.setProperty("--dither", ditherTile(colors().faint, 0.07));
  wordmark($("wordmark"));
  for (const [id, state] of Object.entries(lamps)) lamp($(id), state);
  drawTiles(true);
}

function storedTheme() {
  try {
    return localStorage.getItem("tomoz-theme");
  } catch {
    return null;
  }
}

async function selectProfile(profile, version) {
  const sameAsCommitted = view.info && view.committedProfile === profile && view.committedVersion === version && !busy.active;
  if (sameAsCommitted) return;

  view.profile = profile;
  view.version = version;

  if (!view.lastSource) {
    updateProfileButtons(null);
    return;
  }

  // Cancel any in-flight compression immediately so switching from Max -> Fast
  // never queues behind a slow re-encode.
  const jobId = ++activeJobId;
  encodeWorker.abortAll("profile switched");
  updateProfileButtons(profile);

  const vol = view.lastSource.volume;
  const shape =
    (vol.channels || 1) === 3
      ? `${vol.depth} × ${vol.height} × ${vol.width} × 3`
      : `${vol.depth} × ${vol.height} × ${vol.width}`;

  beginBusy({
    label: `re-compressing with ${profile}`,
    detail: `${shape} · ${(vol.data.byteLength / 1e6).toFixed(1)} MB · TMZ${version}`,
    onCancel: () => {
      activeJobId++;
      encodeWorker.abortAll("cancelled by user");
      endBusy();
      view.profile = view.committedProfile;
      view.version = view.committedVersion;
      updateProfileButtons(null);
      if (view.info) setStatus("on", view.committedLabel);
      log(`cancelled re-compression to ${profile} (kept ${view.committedProfile})`);
    },
  });

  try {
    const res = await encodeWorker.call("encodeVolume", {
      source: view.lastSource,
      profile,
      version,
    });
    if (activeJobId !== jobId) return;
    await mountContainer(res, res.encoded?.source || view.committedLabel || "volume", {
      keepSlice: true,
      keepWindow: true,
    });
  } catch (e) {
    if (e?.cancelled || activeJobId !== jobId) return;
    endBusy();
    view.profile = view.committedProfile;
    view.version = view.committedVersion;
    updateProfileButtons(null);
    setStatus("fail", e.message);
    log(`error: ${e.message}`);
  }
}

// ---------------------------------------------------------------- wiring

$("overlay-cancel").addEventListener("click", () => {
  busy.cancelFn?.();
});

$("file").addEventListener("change", (e) => {
  if (e.target.files?.length) openFileList(e.target.files);
  e.target.value = "";
});
$("folder").addEventListener("change", (e) => {
  if (e.target.files?.length) openFileList(e.target.files);
  e.target.value = "";
});
$("phantom").addEventListener("click", async () => {
  const jobId = ++activeJobId;
  encodeWorker.abortAll("replaced by phantom");
  updateProfileButtons(view.profile);
  beginBusy({
    label: `compressing sample CT (${view.profile})`,
    detail: `64 × 256 × 256 · 8.4 MB · TMZ${view.version}`,
    onCancel: () => {
      activeJobId++;
      encodeWorker.abortAll("cancelled by user");
      endBusy();
      updateProfileButtons(null);
      if (view.info) setStatus("on", view.committedLabel);
      else setStatus("off", "cancelled");
    },
  });
  try {
    const res = await encodeWorker.call("phantom", { profile: view.profile, version: view.version });
    if (activeJobId !== jobId) return;
    await mountContainer(res, "synthetic chest CT");
  } catch (e) {
    if (e?.cancelled || activeJobId !== jobId) return;
    endBusy();
    updateProfileButtons(null);
    setStatus("fail", e.message);
  }
});
for (const b of document.querySelectorAll("[data-profile]")) {
  b.addEventListener("click", () => selectProfile(b.dataset.profile, Number(b.dataset.version)));
}
$("verify").addEventListener("click", verify);
$("save").addEventListener("click", save);
$("slice").addEventListener("input", (e) => showSlice(Number(e.target.value), { fromSlider: true }));
$("slice").addEventListener("change", (e) => showSlice(Number(e.target.value), { fromSlider: false }));
$("auto").addEventListener("click", () => {
  view.auto = true;
  if (view.pixels) autoWindow(view.pixels);
  render();
});

const drop = document.body;
drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  document.body.classList.add("dragging");
});
drop.addEventListener("dragleave", (e) => {
  if (e.target === document.body || !document.body.contains(e.relatedTarget)) document.body.classList.remove("dragging");
});
drop.addEventListener("drop", async (e) => {
  e.preventDefault();
  document.body.classList.remove("dragging");
  try {
    const files = await collectDroppedFiles(e.dataTransfer);
    if (files.length > 0) await openFileList(files);
  } catch (err) {
    setStatus("fail", err.message);
    log(`error: ${err.message}`);
  }
});

const stage = $("view");
let dragFrom = null;
stage.addEventListener("pointerdown", (e) => {
  dragFrom = { x: e.clientX, y: e.clientY, window: view.window, level: view.level };
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener("pointermove", (e) => {
  if (!dragFrom || !view.info) return;
  const range = 2 ** view.info.bits;
  const k = range / 1500;
  view.auto = false;
  view.window = Math.max(1, Math.round(dragFrom.window + (e.clientX - dragFrom.x) * k));
  view.level = Math.round(dragFrom.level - (e.clientY - dragFrom.y) * k);
  render();
});
stage.addEventListener("pointerup", () => {
  dragFrom = null;
});
stage.addEventListener(
  "wheel",
  (e) => {
    if (!view.info) return;
    e.preventDefault();
    const z = Math.max(0, Math.min(view.info.depth - 1, view.z + Math.sign(e.deltaY)));
    if (z !== view.z) showSlice(z);
  },
  { passive: false },
);
document.addEventListener("keydown", (e) => {
  if (!view.info || (e.target instanceof HTMLInputElement && e.target.type !== "range")) return;
  const step = { ArrowUp: -1, ArrowDown: 1, PageUp: -10, PageDown: 10 }[e.key];
  if (step === undefined) return;
  e.preventDefault();
  showSlice(Math.max(0, Math.min(view.info.depth - 1, view.z + step)));
});
for (const b of document.querySelectorAll("[data-set-theme]")) {
  b.addEventListener("click", () => {
    try {
      localStorage.setItem("tomoz-theme", b.dataset.setTheme);
    } catch {
      // Private mode: the choice lasts for this page only.
    }
    applyTheme(b.dataset.setTheme);
  });
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(storedTheme()));
new ResizeObserver(() => {
  fitCanvas();
  drawTiles(true);
}).observe($("stage"));

applyTheme(storedTheme());
setStatus("off", "no volume: open or drop .tmz, .dcm (or folder), .nii/.nii.gz, .npy, or click Sample CT");
const src = new URLSearchParams(location.search).get("src");
if (src) openUrl(src);
