// The codec side of the demo viewer, off the main thread. Holds one container
// at a time and a small cache of decoded slabs, so scrolling inside a slab
// does not decode again.

import { load } from "../tomoz.mjs";
import { detectKind, parseNifti, parseNpy, stackDicomFiles } from "./formats.mjs";

const tomozReady = load();
const SLAB_CACHE = 6;

let container = null; // Uint8Array
let info = null;
let lastSource = null; // { volume, label, metadata, details, tileOptions }
const slabs = new Map(); // slab index -> Int16Array | Uint16Array (insertion order = LRU order)

const now = () => performance.now();

function hex(buffer) {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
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

function openContainer(bytes) {
  container = bytes;
  slabs.clear();
  info = null;
  return withTomoz((tomoz) => {
    info = tomoz.info(container);
    return { info, bytes: container.byteLength };
  });
}

async function withTomoz(f) {
  return f(await tomozReady);
}

function resolveVersion(profile, version, channels) {
  if (channels === 3 || profile === "turbo") return 2;
  return version || 0;
}

async function encodeSource(source, { profile = "balanced", version = 0 } = {}) {
  const tomoz = await tomozReady;
  const { volume, label, metadata, details, tileOptions = {} } = source;
  const resolvedVersion = resolveVersion(profile, version, volume.channels ?? 1);
  const options = {
    ...tileOptions,
    profile,
    ...(resolvedVersion ? { version: resolvedVersion } : {}),
    ...(metadata ? { metadata } : {}),
  };
  const t0 = now();
  const bytes = tomoz.encode(volume, options);
  const seconds = (now() - t0) / 1000;
  const opened = await openContainer(bytes);
  lastSource = source;
  return {
    ...opened,
    encoded: {
      source: label,
      profile,
      rawBytes: volume.data.byteLength,
      seconds,
      details,
    },
  };
}

async function openFiles({ files, profile = "turbo", version = 2 }) {
  const list = files.map((f) => ({ name: f.name, bytes: new Uint8Array(f.bytes) }));
  if (list.length === 0) throw new Error("no files selected");

  if (list.length === 1) {
    const [{ name, bytes }] = list;
    const kind = detectKind(name, bytes);
    if (kind === "tmz") {
      lastSource = null;
      return openContainer(bytes);
    }
    if (kind === "npy") {
      const parsed = parseNpy(bytes);
      return encodeSource({ ...parsed, label: name }, { profile, version });
    }
    if (kind === "nifti") {
      const parsed = await parseNifti(bytes);
      return encodeSource({ ...parsed, label: name }, { profile, version });
    }
    if (kind === "dicom") {
      const tomoz = await tomozReady;
      const parsed = stackDicomFiles([{ name, bytes }], tomoz);
      return encodeSource({ ...parsed, label: name }, { profile, version });
    }
    // Unknown extension: try Tomoz container first, then bare DICOM.
    try {
      lastSource = null;
      return await openContainer(bytes);
    } catch {
      const tomoz = await tomozReady;
      const parsed = stackDicomFiles([{ name, bytes }], tomoz);
      return encodeSource({ ...parsed, label: name }, { profile, version });
    }
  }

  // Multiple files (e.g. a DICOM series or folder).
  const tomoz = await tomozReady;
  const parsed = stackDicomFiles(list, tomoz);
  const mod = parsed.details.modality ? `${parsed.details.modality} ` : "";
  const label = `${mod}DICOM series (${parsed.details.filesUsed} files)`;
  return encodeSource({ ...parsed, label }, { profile, version });
}

async function slab(index) {
  if (slabs.has(index)) {
    const data = slabs.get(index);
    slabs.delete(index);
    slabs.set(index, data);
    return { data, ms: 0, cached: true };
  }
  const tomoz = await tomozReady;
  const z0 = index * info.slab;
  const z1 = Math.min(info.depth, z0 + info.slab);
  const t0 = now();
  const { data } = tomoz.decode(container, { slices: [z0, z1] });
  const ms = now() - t0;
  slabs.set(index, data);
  while (slabs.size > SLAB_CACHE) slabs.delete(slabs.keys().next().value);
  return { data, ms, cached: false };
}

async function slice(z) {
  const index = Math.floor(z / info.slab);
  const { data, ms, cached } = await slab(index);
  const channels = info.channels || 1;
  const plane = info.height * info.width * channels;
  const offset = (z - index * info.slab) * plane;
  const out = data.slice(offset, offset + plane);
  return { z, data: out, ms, cached, slab: index, cachedSlabs: [...slabs.keys()] };
}

async function verify() {
  const tomoz = await tomozReady;
  const t0 = now();
  const { data } = tomoz.decode(container); // also checks the SHA-256 itself
  const decodeMs = now() - t0;
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const digest = hex(await crypto.subtle.digest("SHA-256", bytes));
  return { decodeMs, digest, expected: info.sha256, rawBytes: data.byteLength };
}

const handlers = {
  open: (args) => openFiles(args),
  reencode: ({ profile, version }) => {
    if (!lastSource) return null;
    return encodeSource(lastSource, { profile, version });
  },
  // Small tiles, so that the tile map shows random access at work.
  phantom: ({ profile = "turbo", version = 2 } = {}) =>
    encodeSource(
      {
        volume: phantom(),
        label: "synthetic chest CT",
        metadata: null,
        details: { format: "Synthetic CT phantom" },
        tileOptions: { slab: 8, stripe: 64 },
      },
      { profile, version },
    ),
  slice: ({ z }) => slice(z),
  verify: () => verify(),
  download: () => ({ bytes: container.slice() }),
};

self.onmessage = async ({ data: { id, op, ...args } }) => {
  try {
    const result = await handlers[op](args);
    const transfer = result?.data ? [result.data.buffer] : result?.bytes instanceof Uint8Array ? [result.bytes.buffer] : [];
    self.postMessage({ id, result }, transfer);
  } catch (e) {
    self.postMessage({ id, error: e?.message ?? String(e) });
  }
};
