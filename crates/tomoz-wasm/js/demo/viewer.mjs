// The demo viewer: opens a Tomoz container — or compresses DICOM (.dcm /
// folders), NIfTI-1 (.nii / .nii.gz), NumPy (.npy) or a synthetic phantom —
// entirely in the browser, renders grayscale and RGB slices with tile-level
// random access, and verifies decoded samples against the header SHA-256.

import { colors, ditherTile, lamp, tileMap, wordmark } from "./pixel.mjs";

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
const pending = new Map();
let nextId = 1;

worker.onmessage = ({ data: { id, result, error } }) => {
  const p = pending.get(id);
  pending.delete(id);
  if (error) p.reject(new Error(error));
  else p.resolve(result);
};

function call(op, args = {}, transfer = []) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, op, ...args }, transfer);
  });
}

const fmt = new Intl.NumberFormat("en-US");
const bytesText = (n) => `${fmt.format(n)} B`;
const ms = (t) => `${t.toFixed(1)} ms`;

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

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// ---------------------------------------------------------------- state

const view = {
  info: null,
  bytes: 0,
  z: 0,
  shown: -1,
  loading: false,
  pixels: null, // current slice samples
  window: 400,
  level: 40,
  auto: true,
  invert: false,
  cached: [],
  profile: "turbo",
  version: 2,
  downloadName: "volume.tmz",
  canReencode: false,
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

// ---------------------------------------------------------------- slices

// Window from the 1st to the 99th percentile, ignoring the lowest value
// (padding outside the field of view, or background). For RGB, default to the
// natural full sample range [0, 2^bits - 1].
function autoWindow(pixels) {
  if ((view.info?.channels || 1) === 3) {
    const maxVal = (1 << view.info.bits) - 1;
    view.window = Math.max(1, maxVal);
    view.level = Math.round(maxVal / 2);
    return;
  }
  const step = Math.max(1, Math.floor(pixels.length / 40000));
  let min = Infinity;
  for (let i = 0; i < pixels.length; i += step) min = Math.min(min, pixels[i]);
  const sample = [];
  for (let i = 0; i < pixels.length; i += step) if (pixels[i] !== min) sample.push(pixels[i]);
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
  }
  const g = canvas.getContext("2d");
  const image = g.createImageData(info.width, info.height);
  const lo = view.level - view.window / 2;
  const scale = 255 / view.window;
  const out = image.data;
  if ((info.channels || 1) === 3) {
    const nPix = info.width * info.height;
    for (let i = 0, s = 0, j = 0; i < nPix; i++, s += 3, j += 4) {
      out[j] = Math.max(0, Math.min(255, (pixels[s] - lo) * scale)) | 0;
      out[j + 1] = Math.max(0, Math.min(255, (pixels[s + 1] - lo) * scale)) | 0;
      out[j + 2] = Math.max(0, Math.min(255, (pixels[s + 2] - lo) * scale)) | 0;
      out[j + 3] = 255;
    }
    $("wl").textContent = view.auto ? `RGB ${info.bits}-bit (true color)` : `RGB W ${view.window}  L ${view.level}`;
  } else {
    const invert = view.invert;
    for (let i = 0, j = 0; i < pixels.length; i++, j += 4) {
      let v = Math.max(0, Math.min(255, (pixels[i] - lo) * scale)) | 0;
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

function drawTiles() {
  const { info } = view;
  if (!info) return;
  tileMap($("tiles"), {
    slabs: Math.ceil(info.depth / info.slab),
    stripes: Math.ceil(info.height / info.stripe),
    current: Math.floor(view.z / info.slab),
    cached: view.cached,
  });
}

async function showSlice(z) {
  view.z = z;
  $("slice").value = String(z);
  $("slice-label").textContent = `slice ${z + 1} / ${view.info.depth}`;
  drawTiles();
  if (view.loading) return; // the loop below picks up the latest request
  view.loading = true;
  try {
    while (view.shown !== view.z) {
      const want = view.z;
      const r = await call("slice", { z: want });
      view.pixels = r.data;
      view.shown = want;
      view.cached = r.cachedSlabs;
      if (!r.cached) {
        const z0 = r.slab * view.info.slab;
        const z1 = Math.min(view.info.depth, z0 + view.info.slab);
        const stripes = Math.ceil(view.info.height / view.info.stripe);
        log(`decoded slab ${r.slab} (slices ${z0 + 1}–${z1}, ${plural(stripes, "tile")}) in ${ms(r.ms)}`);
      }
      if (view.auto) autoWindow(view.pixels);
      render();
      drawTiles();
    }
  } catch (e) {
    setStatus("fail", e.message);
    log(`error: ${e.message}`);
  } finally {
    view.loading = false;
  }
}

// ---------------------------------------------------------------- opening

function suggestedTmzName(label) {
  const clean = String(label || "volume")
    .replace(/\.nii\.gz$/i, "")
    .replace(/\.(tmz|nii|dcm|dicom|ima|npy)$/i, "")
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return `${clean || "volume"}.tmz`;
}

async function opened(result, label, keepSlice = false) {
  const prevZ = view.z;
  view.info = result.info;
  view.bytes = result.bytes;
  view.shown = -1;
  view.cached = [];
  view.auto = true;
  view.invert = result.encoded?.details?.photometric === "MONOCHROME1";
  view.canReencode = Boolean(result.encoded);
  view.downloadName = suggestedTmzName(result.encoded?.source || label);
  showHeader(result.info, result.bytes, result.encoded);
  $("slice").max = String(result.info.depth - 1);
  $("slice").disabled = result.info.depth < 2;
  $("verify").disabled = false;
  $("save").hidden = !result.encoded;
  setLamp("verify-lamp", "off");
  $("verify-result").textContent = "";
  document.body.classList.add("loaded");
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
  const targetZ = keepSlice ? Math.min(prevZ, result.info.depth - 1) : Math.floor(result.info.depth / 2);
  await showSlice(targetZ);
}

async function openFileList(fileList) {
  const files = Array.from(fileList).filter((f) => f && f.size > 0);
  if (files.length === 0) return;
  const label = files.length === 1 ? files[0].name : `${files.length} files`;
  setStatus("busy", `reading ${label}`);
  try {
    const payloads = [];
    const transfers = [];
    for (const f of files) {
      const buf = await f.arrayBuffer();
      payloads.push({ name: f.webkitRelativePath || f.name, bytes: buf });
      transfers.push(buf);
    }
    const lower = files[0].name.toLowerCase();
    const isTmz = files.length === 1 && lower.endsWith(".tmz");
    if (!isTmz) setStatus("busy", `compressing ${label} (${view.profile})`);
    const res = await call(
      "open",
      { files: payloads, profile: view.profile, version: view.version },
      transfers,
    );
    await opened(res, res.encoded?.source || files[0].name);
  } catch (e) {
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
  setStatus("busy", `fetching ${url}`);
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const buffer = await response.arrayBuffer();
    const name = new URL(url, location.href).pathname.split("/").pop() || "container";
    const res = await call(
      "open",
      { files: [{ name, bytes: buffer }], profile: view.profile, version: view.version },
      [buffer],
    );
    await opened(res, name);
  } catch (e) {
    setStatus("fail", `${url}: ${e.message}`);
  }
}

async function verify() {
  $("verify").disabled = true;
  setLamp("verify-lamp", "busy");
  $("verify-result").textContent = "decoding every tile";
  try {
    const r = await call("verify");
    const ok = r.digest === r.expected;
    setLamp("verify-lamp", ok ? "on" : "fail");
    $("verify-result").textContent = ok
      ? `bit-exact: WebCrypto SHA-256 of the ${bytesText(r.rawBytes)} decoded equals the header (${ms(r.decodeMs)}, ${(r.rawBytes / 1e3 / r.decodeMs).toFixed(1)} MB/s)`
      : `MISMATCH: decoded ${r.digest}`;
    log(ok ? `verified full decode in ${ms(r.decodeMs)}` : "verification failed");
  } catch (e) {
    setLamp("verify-lamp", "fail");
    $("verify-result").textContent = e.message;
  } finally {
    $("verify").disabled = false;
  }
}

async function save() {
  const { bytes } = await call("download");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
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
  drawTiles();
}

function storedTheme() {
  try {
    return localStorage.getItem("tomoz-theme");
  } catch {
    return null;
  }
}

async function selectProfile(profile, version) {
  view.profile = profile;
  view.version = version;
  for (const b of document.querySelectorAll("[data-profile]")) {
    b.setAttribute("aria-pressed", String(b.dataset.profile === profile));
  }
  if (view.canReencode) {
    setStatus("busy", `re-compressing with ${profile}`);
    try {
      const res = await call("reencode", { profile, version });
      if (res) await opened(res, res.encoded?.source || "volume", true);
    } catch (e) {
      setStatus("fail", e.message);
      log(`error: ${e.message}`);
    }
  }
}

// ---------------------------------------------------------------- wiring

$("file").addEventListener("change", (e) => {
  if (e.target.files?.length) openFileList(e.target.files);
  e.target.value = "";
});
$("folder").addEventListener("change", (e) => {
  if (e.target.files?.length) openFileList(e.target.files);
  e.target.value = "";
});
$("phantom").addEventListener("click", async () => {
  setStatus("busy", `generating and compressing 64 × 256 × 256 synthetic chest CT (${view.profile})`);
  try {
    await opened(await call("phantom", { profile: view.profile, version: view.version }), "synthetic chest CT");
  } catch (e) {
    setStatus("fail", e.message);
  }
});
for (const b of document.querySelectorAll("[data-profile]")) {
  b.addEventListener("click", () => selectProfile(b.dataset.profile, Number(b.dataset.version)));
}
$("verify").addEventListener("click", verify);
$("save").addEventListener("click", save);
$("slice").addEventListener("input", (e) => showSlice(Number(e.target.value)));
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
  drawTiles();
}).observe($("stage"));

applyTheme(storedTheme());
setStatus("off", "no volume: open or drop .tmz, .dcm (or folder), .nii/.nii.gz, .npy, or click Sample CT");
const src = new URLSearchParams(location.search).get("src");
if (src) openUrl(src);
