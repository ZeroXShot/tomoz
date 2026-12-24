// Browser and Node.js format readers for the Tomoz viewer:
//   - Tomoz containers (.tmz, TMZ1, TMZ2 and TMZ3)
//   - DICOM Part 10 files and multi-slice series (.dcm, .dicom, or extensionless DICM)
//   - NIfTI-1 volumes (.nii and .nii.gz, via Web DecompressionStream)
//   - NumPy integer arrays (.npy, 2-D, 3-D grayscale, or 4-D RGB)

const MAX_DECOMPRESSED_BYTES = 256 << 20; // 256 MiB (fits WebAssembly 32-bit address space)
const MAX_NIFTI_HEADER_BYTES = 16 << 20; // 16 MiB container metadata limit
const NIFTI_METADATA_TAG = [0x6e, 0x69, 0x66, 0x74, 0x69, 0x31, 0x00, 0x00]; // "nifti1\0\0"

const NIFTI_TYPES = {
  2: { name: "uint8", bits: 8, signed: false, channels: 1, bytesPerVoxel: 1 },
  256: { name: "int8", bits: 8, signed: true, channels: 1, bytesPerVoxel: 1 },
  4: { name: "int16", bits: 16, signed: true, channels: 1, bytesPerVoxel: 2 },
  512: { name: "uint16", bits: 16, signed: false, channels: 1, bytesPerVoxel: 2 },
  128: { name: "rgb24", bits: 8, signed: false, channels: 3, bytesPerVoxel: 3 },
};

const OTHER_NIFTI_NAMES = {
  1: "binary",
  8: "int32",
  16: "float32",
  32: "complex64",
  64: "float64",
  768: "uint32",
  1024: "int64",
  1280: "uint64",
  2304: "rgba32",
};

export function bitsFor(min, max, signed) {
  let bits = 1;
  if (signed) {
    while (bits < 16 && (min < -(2 ** (bits - 1)) || max > 2 ** (bits - 1) - 1)) bits++;
  } else {
    while (bits < 16 && max > 2 ** bits - 1) bits++;
  }
  return bits;
}

/** Detects container/input format from magic bytes first, then file name. */
export function detectKind(name, bytes) {
  if (bytes.byteLength >= 4) {
    if (
      bytes[0] === 0x54 &&
      bytes[1] === 0x4d &&
      bytes[2] === 0x5a &&
      (bytes[3] === 0x31 || bytes[3] === 0x32)
    ) {
      return "tmz";
    }
    if (
      bytes.byteLength >= 6 &&
      bytes[0] === 0x93 &&
      bytes[1] === 0x4e &&
      bytes[2] === 0x55 &&
      bytes[3] === 0x4d &&
      bytes[4] === 0x50 &&
      bytes[5] === 0x59
    ) {
      return "npy";
    }
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
      return "nifti";
    }
  }
  if (
    bytes.byteLength >= 132 &&
    bytes[128] === 0x44 &&
    bytes[129] === 0x49 &&
    bytes[130] === 0x43 &&
    bytes[131] === 0x4d
  ) {
    return "dicom";
  }
  if (bytes.byteLength >= 352) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, 352);
    if (
      (view.getInt32(0, true) === 348 || view.getInt32(0, false) === 348) &&
      bytes[344] === 0x6e &&
      bytes[345] === 0x2b &&
      bytes[346] === 0x31
    ) {
      return "nifti";
    }
  }
  const lower = (name || "").toLowerCase();
  if (lower.endsWith(".tmz")) return "tmz";
  if (lower.endsWith(".npy")) return "npy";
  if (lower.endsWith(".nii") || lower.endsWith(".nii.gz")) return "nifti";
  if (lower.endsWith(".dcm") || lower.endsWith(".dicom") || lower.endsWith(".ima")) return "dicom";
  return "unknown";
}

/** Decompresses a gzip buffer with a strict output size cap. */
export async function gunzipLimited(bytes, maxBytes = MAX_DECOMPRESSED_BYTES) {
  if (typeof DecompressionStream !== "function") {
    throw new Error("this browser does not support DecompressionStream('gzip'); open an uncompressed .nii file");
  }
  const ds = new DecompressionStream("gzip");
  const writer = ds.writable.getWriter();
  const writePromise = writer.write(bytes).then(() => writer.close());
  const reader = ds.readable.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        throw new Error(`decompressed file exceeds ${(maxBytes / (1 << 20)).toFixed(0)} MiB browser limit`);
      }
      chunks.push(value);
    }
  } finally {
    writePromise.catch(() => {});
  }
  await writePromise;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

/** Parses a NumPy .npy file of 8- or 16-bit integers (2-D, 3-D grayscale, or 4-D RGB). */
export function parseNpy(bytes) {
  const magic = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];
  if (bytes.byteLength < 10 || !magic.every((b, i) => bytes[i] === b)) throw new Error("not a .npy file");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const major = bytes[6];
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const start = major === 1 ? 10 : 12;
  const header = new TextDecoder().decode(bytes.subarray(start, start + headerLen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1];
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1]?.split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  if (!descr || !fortran || !shape) throw new Error("malformed .npy header");
  if (fortran === "True") throw new Error("Fortran-ordered arrays are not supported");
  let depth, height, width, channels;
  if (shape.length === 2) {
    [depth, height, width, channels] = [1, shape[0], shape[1], 1];
  } else if (shape.length === 3) {
    [depth, height, width, channels] = [shape[0], shape[1], shape[2], 1];
  } else if (shape.length === 4 && shape[3] === 3) {
    [depth, height, width, channels] = [shape[0], shape[1], shape[2], 3];
  } else {
    throw new Error(`expected a 2-D, 3-D or (D, H, W, 3) RGB array, got shape (${shape.join(", ")})`);
  }
  const n = depth * height * width * channels;
  const body = bytes.subarray(start + headerLen);
  const types = { "|u1": Uint8Array, "|i1": Int8Array, "<u2": Uint16Array, "<i2": Int16Array };
  const Kind = types[descr];
  if (!Kind) throw new Error(`dtype ${descr} is not supported: use 8- or 16-bit little-endian integers`);
  const signed = Kind === Int16Array || Kind === Int8Array;
  if (channels === 3 && signed) throw new Error("RGB .npy arrays must be unsigned (uint8 or uint16)");
  if (body.byteLength < n * Kind.BYTES_PER_ELEMENT) throw new Error(".npy data is truncated");
  const raw = new Kind(body.slice(0, n * Kind.BYTES_PER_ELEMENT).buffer);
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = raw[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const data = signed ? Int16Array.from(raw) : Uint16Array.from(raw);
  return {
    volume: { depth, height, width, bits: bitsFor(min, max, signed), signed, channels, data },
    metadata: null,
    details: { format: "NumPy .npy", dtype: descr },
  };
}

/**
 * Parses a single-file NIfTI-1 (`.nii` or `.nii.gz`) image.
 * Preserves the exact `b"nifti1\0\0"` header envelope for integer grayscale
 * volumes so saved `.tmz` containers decode byte-for-byte with `tomoz decode`
 * and `tomoz.nnunet.TomozIO`.
 */
export async function parseNifti(bytes) {
  const gzipped = bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  const raw = gzipped ? await gunzipLimited(bytes) : bytes;
  if (raw.byteLength < 352) throw new Error("too short for a NIfTI-1 file");

  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let bigEndian;
  if (view.getInt32(0, true) === 348) bigEndian = false;
  else if (view.getInt32(0, false) === 348) bigEndian = true;
  else throw new Error("not a NIfTI-1 file (sizeof_hdr is not 348)");

  const le = !bigEndian;
  if (raw[344] !== 0x6e || raw[345] !== 0x2b || raw[346] !== 0x31) {
    throw new Error("only single-file NIfTI-1 images (magic 'n+1') are supported");
  }

  const dims = [];
  for (let i = 0; i < 8; i++) dims.push(Math.max(0, view.getInt16(40 + 2 * i, le)));
  const ndim = dims[0];
  if (ndim < 2 || ndim > 4) throw new Error(`NIfTI dimensionality ${ndim} is not supported (expected 2–4)`);
  const width = Math.max(1, dims[1]);
  const height = Math.max(1, dims[2]);
  const depth = (ndim >= 3 ? Math.max(1, dims[3]) : 1) * (ndim >= 4 ? Math.max(1, dims[4]) : 1);

  const datatype = view.getInt16(70, le);
  const bitpix = view.getInt16(72, le);
  const spec = NIFTI_TYPES[datatype];
  if (!spec) {
    const label = OTHER_NIFTI_NAMES[datatype] ?? `datatype ${datatype}`;
    throw new Error(
      `NIfTI ${label} (${bitpix}-bit) is not supported: Tomoz losslessly encodes 8-/16-bit integers (uint8, int8, uint16, int16) and rgb24`,
    );
  }
  if (bitpix !== spec.bytesPerVoxel * 8) {
    throw new Error(`NIfTI bitpix ${bitpix} does not match ${spec.name}`);
  }

  const voxOffset = view.getFloat32(108, le);
  if (!Number.isFinite(voxOffset) || voxOffset < 352 || !Number.isInteger(voxOffset) || voxOffset > MAX_NIFTI_HEADER_BYTES) {
    throw new Error(`invalid NIfTI vox_offset ${voxOffset}`);
  }
  const offset = voxOffset | 0;
  const voxels = depth * height * width;
  const samplesCount = voxels * spec.channels;
  if (samplesCount > 1 << 27) {
    throw new Error(`NIfTI volume (${depth}×${height}×${width}×${spec.channels}) exceeds WebAssembly 128M-sample limit`);
  }
  const expectedBytes = voxels * spec.bytesPerVoxel;
  if (raw.byteLength < offset + expectedBytes) {
    throw new Error(`NIfTI voxel data truncated (${raw.byteLength - offset} < ${expectedBytes} bytes)`);
  }

  let data;
  if (spec.bytesPerVoxel === 1) {
    if (spec.signed) {
      data = new Int16Array(samplesCount);
      for (let i = 0; i < samplesCount; i++) {
        const b = raw[offset + i];
        data[i] = b > 127 ? b - 256 : b;
      }
    } else {
      data = new Uint16Array(samplesCount);
      for (let i = 0; i < samplesCount; i++) data[i] = raw[offset + i];
    }
  } else if (spec.bytesPerVoxel === 3) {
    data = new Uint16Array(samplesCount);
    for (let i = 0; i < samplesCount; i++) data[i] = raw[offset + i];
  } else if (spec.signed) {
    data = new Int16Array(samplesCount);
    for (let i = 0; i < samplesCount; i++) data[i] = view.getInt16(offset + 2 * i, le);
  } else {
    data = new Uint16Array(samplesCount);
    for (let i = 0; i < samplesCount; i++) data[i] = view.getUint16(offset + 2 * i, le);
  }

  const sx = Math.abs(view.getFloat32(80, le)) || 1;
  const sy = Math.abs(view.getFloat32(84, le)) || 1;
  const sz = ndim >= 3 ? Math.abs(view.getFloat32(88, le)) || 1 : 0;
  let slope = view.getFloat32(112, le);
  let intercept = view.getFloat32(116, le);
  if (!Number.isFinite(slope) || slope === 0) {
    slope = 1;
    intercept = 0;
  } else if (!Number.isFinite(intercept)) {
    intercept = 0;
  }

  // Exact CLI/nnU-Net v2 metadata envelope for integer grayscale NIfTI.
  let metadata = null;
  if (spec.channels === 1) {
    metadata = new Uint8Array(NIFTI_METADATA_TAG.length + 1 + offset);
    metadata.set(NIFTI_METADATA_TAG, 0);
    metadata[NIFTI_METADATA_TAG.length] = bigEndian ? 1 : 0;
    metadata.set(raw.subarray(0, offset), NIFTI_METADATA_TAG.length + 1);
  }

  return {
    volume: { depth, height, width, bits: spec.bits, signed: spec.signed, channels: spec.channels, data },
    metadata,
    details: {
      format: gzipped ? "NIfTI-1 (.nii.gz)" : "NIfTI-1 (.nii)",
      datatype: spec.name,
      spacingMm: sz > 0 ? [sz, sy, sx] : [sy, sx],
      slope,
      intercept,
      niftiHeaderPreserved: metadata !== null,
    },
  };
}

/**
 * Parses one or more DICOM Part 10 files (or an entire folder), groups by
 * Series Instance UID, sorts slices in anatomical order (`slicePosition` ->
 * `instanceNumber` -> filename), and stacks them into a Tomoz volume.
 */
export function stackDicomFiles(files, tomoz, onProgress = null) {
  if (!files || files.length === 0) throw new Error("no DICOM files provided");
  const parsed = [];
  let nonDicomSkipped = 0;
  let lastErr = null;
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    try {
      const item = tomoz.parseDicom(file.bytes);
      parsed.push({ name: file.name, ...item });
    } catch (e) {
      lastErr = e;
      if (files.length === 1) throw e;
      nonDicomSkipped++;
    }
    if (onProgress && ((i + 1) % 8 === 0 || i + 1 === files.length)) {
      onProgress(i + 1, files.length);
    }
  }
  if (parsed.length === 0) {
    throw lastErr ?? new Error("no readable uncompressed DICOM images found");
  }

  // Group by SeriesInstanceUID; pick the largest series by frame count.
  const bySeries = new Map();
  for (const p of parsed) {
    const key = p.seriesUid ?? "__single__";
    if (!bySeries.has(key)) bySeries.set(key, []);
    bySeries.get(key).push(p);
  }
  let chosen = null;
  let maxFrames = -1;
  for (const group of bySeries.values()) {
    const frames = group.reduce((s, x) => s + x.frames, 0);
    if (frames > maxFrames) {
      maxFrames = frames;
      chosen = group;
    }
  }

  // Ensure consistent geometry within the chosen series.
  const byGeom = new Map();
  for (const p of chosen) {
    const gk = `${p.rows}x${p.columns}x${p.samplesPerPixel}x${p.signed ? 1 : 0}`;
    if (!byGeom.has(gk)) byGeom.set(gk, []);
    byGeom.get(gk).push(p);
  }
  let slices = chosen;
  let geomSkipped = 0;
  if (byGeom.size > 1) {
    if (files.length === 2 && bySeries.size === 1) {
      throw new Error("selected DICOM files have incompatible matrix dimensions or pixel formats");
    }
    let best = null;
    let bestFrames = -1;
    for (const g of byGeom.values()) {
      const f = g.reduce((s, x) => s + x.frames, 0);
      if (f > bestFrames) {
        bestFrames = f;
        best = g;
      }
    }
    geomSkipped = chosen.length - best.length;
    slices = best;
  }

  const allHavePos = slices.every((s) => typeof s.slicePosition === "number" && Number.isFinite(s.slicePosition));
  const allHaveInst = slices.every((s) => typeof s.instanceNumber === "number");
  slices.sort((a, b) => {
    if (allHavePos && a.slicePosition !== b.slicePosition) return a.slicePosition - b.slicePosition;
    if (allHaveInst && a.instanceNumber !== b.instanceNumber) return a.instanceNumber - b.instanceNumber;
    return a.name.localeCompare(b.name, undefined, { numeric: true });
  });

  const first = slices[0];
  const depth = slices.reduce((s, x) => s + x.frames, 0);
  const height = first.rows;
  const width = first.columns;
  const channels = first.samplesPerPixel;
  const signed = first.signed;
  const bits = Math.max(...slices.map((s) => s.bitsStored));
  const totalSamples = depth * height * width * channels;
  if (totalSamples > 1 << 27) {
    throw new Error(`DICOM series (${depth}×${height}×${width}×${channels}) exceeds WebAssembly 128M-sample limit`);
  }

  const data = signed ? new Int16Array(totalSamples) : new Uint16Array(totalSamples);
  let cursor = 0;
  for (const s of slices) {
    data.set(s.data, cursor);
    cursor += s.data.length;
  }

  const skippedTotal = nonDicomSkipped + geomSkipped + (parsed.length - chosen.length);
  return {
    volume: { depth, height, width, bits, signed, channels, data },
    metadata: null,
    details: {
      format: slices.length > 1 ? `DICOM series (${slices.length} files)` : "DICOM (.dcm)",
      modality: first.modality,
      seriesUid: first.seriesUid,
      photometric: first.photometric,
      filesUsed: slices.length,
      filesSkipped: skippedTotal,
      seriesCount: bySeries.size,
      pixelSpacing: first.pixelSpacing,
      sliceThickness: first.sliceThickness,
      rescaleSlope: first.rescaleSlope,
      rescaleIntercept: first.rescaleIntercept,
    },
  };
}
