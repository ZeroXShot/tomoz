// The codec worker for the demo viewer, off the main thread.
//
// The same module serves three lightweight roles:
//   - encode worker: parses DICOM/NIfTI/NPY and encodes .tmz containers
//     (cancellable via Worker.terminate() when switching profiles mid-encode);
//   - decode worker: holds a zero-copy pinned WASM Container for interactive
//     slab decoding and full SHA-256 verification;
//   - prefetch worker: holds a zero-copy pinned WASM Container to silently
//     pre-decode adjacent slabs (slab ± 1) on a second CPU core.

import { load } from "../tomoz.mjs";
import { detectKind, parseNifti, parseNpy, stackDicomFiles } from "./formats.mjs";

const tomozReady = load();

let activeContainer = null; // tomoz.Container (pinned zero-copy in WASM memory)
let activeInfo = null;

const now = () => performance.now();

function hex(buffer) {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

function postProgress(id, progress) {
  self.postMessage({ id, progress });
}

// A synthetic chest CT: reconstruction circle with padding outside, noisy
// air, table, subcutaneous fat, muscle, lungs with vessels, heart, aorta,
// vertebra and ribs, changing along the volume. Signed 12-bit samples in
// Hounsfield-like units.
function phantom(depth = 64, height = 256, width = 256) {
  let state = 0x2545f491;
  const rand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const gauss = () => rand() + rand() + rand() - 1.5; // std 0.5
  const inside = (y, x, cy, cx, ry, rx) => ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1;
  const vessels = Array.from({ length: 70 }, () => ({
    side: rand() < 0.5 ? -1 : 1,
    y: 0.32 + rand() * 0.3,
    x: 0.06 + rand() * 0.17,
    r: 0.004 + rand() * 0.008,
    dy: (rand() - 0.5) * 0.25,
    dx: (rand() - 0.5) * 0.25,
  }));
  const ribs = Array.from({ length: 22 }, (_, i) => ({ angle: (i / 22) * 2 * Math.PI + 0.07, phase: rand() * 6.28 }));
  const data = new Int16Array(depth * height * width);
  let i = 0;
  for (let z = 0; z < depth; z++) {
    const t = z / Math.max(1, depth - 1); // 0 (upper chest) .. 1 (lower)
    const lungRy = 0.17 + 0.05 * Math.sin(Math.PI * (0.15 + 0.8 * t));
    const heartR = 0.06 + 0.07 * t;
    for (let yi = 0; yi < height; yi++) {
      const y = yi / height;
      for (let xi = 0; xi < width; xi++) {
        const x = xi / width;
        let v;
        let sigma = 10;
        if ((y - 0.5) ** 2 + (x - 0.5) ** 2 > 0.249) {
          v = -2048; // outside the reconstruction circle
          sigma = 0;
        } else if (inside(y, x, 0.52, 0.5, 0.33, 0.43)) {
          v = -95; // subcutaneous fat
          if (inside(y, x, 0.52, 0.5, 0.3, 0.395)) {
            v = 45; // muscle and soft tissue
            for (const r of ribs) {
              const ry = 0.52 + 0.28 * Math.sin(r.angle);
              const rx = 0.5 + 0.37 * Math.cos(r.angle);
              if (Math.sin(r.phase + z * 0.35) > -0.2 && (y - ry) ** 2 + (x - rx) ** 2 < 0.00018) v = 760;
            }
            for (const side of [-1, 1]) {
              const cx = 0.5 + side * 0.17;
              if (inside(y, x, 0.47, cx, lungRy, 0.13) && !inside(y, x, 0.42, 0.5 + 0.06, heartR + 0.05, heartR + 0.06)) {
                v = -860;
                sigma = 14;
                for (const k of vessels) {
                  if (k.side !== side) continue;
                  const vy = k.y + k.dy * t;
                  const vx = 0.5 + side * (k.x + k.dx * t);
                  if ((y - vy) ** 2 + (x - vx) ** 2 < k.r * k.r) v = 30;
                }
              }
            }
            if (inside(y, x, 0.43, 0.56, heartR + 0.04, heartR + 0.05)) v = 40; // heart
            if (inside(y, x, 0.6, 0.45, 0.032, 0.032)) v = 170; // aorta (contrast)
            if (inside(y, x, 0.72, 0.5, 0.055, 0.06)) v = inside(y, x, 0.72, 0.5, 0.042, 0.047) ? 260 : 720; // vertebral body
            if (inside(y, x, 0.8, 0.5, 0.028, 0.075) && !inside(y, x, 0.775, 0.5, 0.012, 0.02)) v = 640; // posterior arch
          }
        } else if (y > 0.875 && y < 0.9 && Math.abs(x - 0.5) < 0.4) {
          v = 120; // table
        } else {
          v = -1000; // air
          sigma = 6;
        }
        data[i++] = Math.max(-2048, Math.min(2047, Math.round(v + gauss() * 2 * sigma)));
      }
    }
  }
  return { depth, height, width, bits: 12, signed: true, channels: 1, data };
}

// Choose an interactive browser slab depth so cold slab decodes stay responsive
// even on 512×512 CT volumes in neural profiles, while keeping 3-D inter-slice
// context strong (≥ 4 slices per slab whenever depth >= 4).
function interactiveSlab(volume, profile) {
  if (volume.depth <= 1) return 1;
  const plane = volume.height * volume.width * (volume.channels || 1);
  const budget = profile === "turbo" ? 2_097_152 : 1_048_576; // 2M samples turbo, 1M neural
  const target = Math.floor(budget / Math.max(1, plane));
  const minSlab = Math.min(4, volume.depth);
  return Math.max(minSlab, Math.min(32, volume.depth, target));
}

// "turbo" and the other profiles write different versions; no version is the
// newest one of the profile.
function resolveVersion(profile, version) {
  return profile === "turbo" ? 2 : version;
}

async function encodeSource(id, source, { profile = "turbo", version = 0, returnSource = false } = {}) {
  const tomoz = await tomozReady;
  const { volume, label, metadata, details, tileOptions = {} } = source;
  const resolvedVersion = resolveVersion(profile, version);
  const slab = tileOptions.slab ?? interactiveSlab(volume, profile);
  const options = {
    ...tileOptions,
    slab,
    profile,
    version: resolvedVersion,
    ...(metadata ? { metadata } : {}),
  };
  const shape =
    (volume.channels || 1) === 3
      ? `${volume.depth} × ${volume.height} × ${volume.width} × 3`
      : `${volume.depth} × ${volume.height} × ${volume.width}`;
  postProgress(id, {
    phase: "encode",
    label: `compressing ${label} with ${profile}`,
    detail: `${shape} · ${(volume.data.byteLength / 1e6).toFixed(1)} MB · slab ${slab}`,
    done: null,
    total: null,
  });
  const t0 = now();
  const containerBytes = tomoz.encode(volume, options);
  const seconds = (now() - t0) / 1000;
  const info = tomoz.info(containerBytes);
  const res = {
    kind: "encoded",
    info,
    containerBytes,
    bytes: containerBytes.byteLength,
    encoded: {
      source: label,
      profile,
      rawBytes: volume.data.byteLength,
      seconds,
      details,
    },
  };
  if (returnSource) res.source = source;
  return res;
}

async function parseAndEncode(id, { files, profile = "turbo", version = 0 }) {
  const list = files.map((f) => ({ name: f.name, bytes: new Uint8Array(f.bytes) }));
  if (list.length === 0) throw new Error("no files selected");
  const tomoz = await tomozReady;

  if (list.length === 1) {
    const [{ name, bytes }] = list;
    const kind = detectKind(name, bytes);
    if (kind === "tmz") {
      const info = tomoz.info(bytes);
      return { kind: "tmz", info, containerBytes: bytes, bytes: bytes.byteLength };
    }
    if (kind === "npy") {
      postProgress(id, { phase: "parse", label: `parsing ${name}`, detail: "NumPy array", done: null, total: null });
      const parsed = parseNpy(bytes);
      return encodeSource(id, { ...parsed, label: name }, { profile, version, returnSource: true });
    }
    if (kind === "nifti") {
      postProgress(id, {
        phase: "parse",
        label: `reading ${name}`,
        detail: name.toLowerCase().endsWith(".gz") ? "decompressing gzip + parsing NIfTI-1" : "parsing NIfTI-1",
        done: null,
        total: null,
      });
      const parsed = await parseNifti(bytes);
      return encodeSource(id, { ...parsed, label: name }, { profile, version, returnSource: true });
    }
    if (kind === "dicom") {
      postProgress(id, { phase: "parse", label: `parsing ${name}`, detail: "DICOM Part 10", done: null, total: null });
      const parsed = stackDicomFiles([{ name, bytes }], tomoz);
      return encodeSource(id, { ...parsed, label: name }, { profile, version, returnSource: true });
    }
    // Unknown extension: try Tomoz container first, then bare DICOM.
    try {
      const info = tomoz.info(bytes);
      return { kind: "tmz", info, containerBytes: bytes, bytes: bytes.byteLength };
    } catch {
      const parsed = stackDicomFiles([{ name, bytes }], tomoz);
      return encodeSource(id, { ...parsed, label: name }, { profile, version, returnSource: true });
    }
  }

  // Multiple files (e.g. a DICOM series or folder).
  postProgress(id, {
    phase: "parse",
    label: `parsing DICOM series`,
    detail: `0 / ${list.length} files`,
    done: 0,
    total: list.length,
  });
  const parsed = stackDicomFiles(list, tomoz, (done, total) => {
    postProgress(id, {
      phase: "parse",
      label: `parsing DICOM series`,
      detail: `${done} / ${total} files`,
      done,
      total,
    });
  });
  const mod = parsed.details.modality ? `${parsed.details.modality} ` : "";
  const label = `${mod}DICOM series (${parsed.details.filesUsed} files)`;
  return encodeSource(id, { ...parsed, label }, { profile, version, returnSource: true });
}

async function loadContainer({ bytes }) {
  const tomoz = await tomozReady;
  if (activeContainer) {
    activeContainer.close();
    activeContainer = null;
    activeInfo = null;
  }
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  activeContainer = tomoz.open(u8);
  activeInfo = activeContainer.info();
  return { info: activeInfo, bytes: activeContainer.byteLength };
}

function closeContainer() {
  if (activeContainer) {
    activeContainer.close();
    activeContainer = null;
    activeInfo = null;
  }
  return { ok: true };
}

async function decodeSlab({ slabIndex }) {
  await tomozReady;
  if (!activeContainer || !activeInfo) throw new Error("no container loaded");
  const z0 = slabIndex * activeInfo.slab;
  const z1 = Math.min(activeInfo.depth, z0 + activeInfo.slab);
  const t0 = now();
  const { data } = activeContainer.decode({ slices: [z0, z1] });
  const ms = now() - t0;
  return { slabIndex, data, ms };
}

async function verify() {
  await tomozReady;
  if (!activeContainer || !activeInfo) throw new Error("no container loaded");
  const t0 = now();
  const { data } = activeContainer.decode(); // also checks SHA-256 inside Rust
  const decodeMs = now() - t0;
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const digest = hex(await crypto.subtle.digest("SHA-256", bytes));
  return { decodeMs, digest, expected: activeInfo.sha256, rawBytes: data.byteLength };
}

function download() {
  if (!activeContainer) throw new Error("no container loaded");
  return { bytes: activeContainer.bytes() };
}

const handlers = {
  parseAndEncode: (id, args) => parseAndEncode(id, args),
  encodeVolume: (id, { source, profile, version }) => encodeSource(id, source, { profile, version, returnSource: false }),
  phantom: (id, { profile = "turbo", version = 0 } = {}) =>
    encodeSource(
      id,
      {
        volume: phantom(),
        label: "synthetic chest CT",
        metadata: null,
        details: { format: "Synthetic CT phantom" },
        tileOptions: { slab: 8, stripe: 64 },
      },
      { profile, version, returnSource: true },
    ),
  loadContainer: (_id, args) => loadContainer(args),
  closeContainer: () => closeContainer(),
  decodeSlab: (_id, args) => decodeSlab(args),
  verify: () => verify(),
  download: () => download(),
};

self.onmessage = async ({ data: { id, op, ...args } }) => {
  try {
    const result = await handlers[op](id, args);
    const transfer = [];
    if (result?.data?.buffer) transfer.push(result.data.buffer);
    if (result?.containerBytes instanceof Uint8Array) transfer.push(result.containerBytes.buffer);
    if (result?.bytes instanceof Uint8Array) transfer.push(result.bytes.buffer);
    if (result?.source?.volume?.data?.buffer) transfer.push(result.source.volume.data.buffer);
    if (result?.source?.metadata instanceof Uint8Array) transfer.push(result.source.metadata.buffer);
    self.postMessage({ id, result }, transfer);
  } catch (e) {
    self.postMessage({ id, error: e?.message ?? String(e) });
  }
};
