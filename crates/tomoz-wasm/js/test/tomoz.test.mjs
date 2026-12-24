// Tests of the WebAssembly build: `npm test` after `npm run build`.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { before, describe, test } from "node:test";
import { gzipSync } from "node:zlib";

import { load, TomozError } from "../tomoz.mjs";
import { detectKind, parseNifti, parseNpy, stackDicomFiles } from "../demo/formats.mjs";
import { phantom } from "./phantom.mjs";

const casesUrl = new URL("../../../tomoz-codec/tests/conformance/cases.json", import.meta.url);
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const bytesOf = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

function makeDicom({ rows, cols, spp = 1, planar = 0, bits = 16, signed = false, sliceZ = 0, instanceNum = 1, seriesUid = "1.2.3.4", modality = "CT", pixels }) {
  const parts = [];
  const push = (arr) => parts.push(new Uint8Array(arr));
  const u16 = (v) => new Uint8Array([v & 0xff, (v >> 8) & 0xff]);
  const u32 = (v) => new Uint8Array([v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff, (v >>> 24) & 0xff]);
  const enc = new TextEncoder();

  const makeEl = (group, elem, vr, valBytes) => {
    const pad = valBytes.byteLength % 2;
    const len = valBytes.byteLength + pad;
    const longVr = ["OB", "OW", "SQ", "UN", "UC", "UR", "UT"].includes(vr);
    const hdr = new Uint8Array(longVr ? 12 : 8);
    hdr[0] = group & 0xff;
    hdr[1] = (group >> 8) & 0xff;
    hdr[2] = elem & 0xff;
    hdr[3] = (elem >> 8) & 0xff;
    hdr[4] = vr.charCodeAt(0);
    hdr[5] = vr.charCodeAt(1);
    if (longVr) {
      hdr[6] = 0;
      hdr[7] = 0;
      hdr.set(u32(len), 8);
    } else {
      hdr.set(u16(len), 6);
    }
    const out = new Uint8Array(hdr.byteLength + len);
    out.set(hdr, 0);
    out.set(valBytes, hdr.byteLength);
    if (pad) out[out.byteLength - 1] = vr === "UI" || vr === "OB" || vr === "OW" ? 0 : 0x20;
    return out;
  };

  push(new Uint8Array(128));
  push(enc.encode("DICM"));
  const ts = makeEl(0x0002, 0x0010, "UI", enc.encode("1.2.840.10008.1.2.1"));
  push(makeEl(0x0002, 0x0000, "UL", u32(ts.byteLength)));
  push(ts);
  push(makeEl(0x0008, 0x0060, "CS", enc.encode(modality)));
  push(makeEl(0x0020, 0x000e, "UI", enc.encode(seriesUid)));
  push(makeEl(0x0020, 0x0013, "IS", enc.encode(String(instanceNum))));
  push(makeEl(0x0020, 0x0032, "DS", enc.encode(`0\\0\\${sliceZ}`)));
  push(makeEl(0x0020, 0x0037, "DS", enc.encode("1\\0\\0\\0\\1\\0")));
  push(makeEl(0x0028, 0x0002, "US", u16(spp)));
  push(makeEl(0x0028, 0x0004, "CS", enc.encode(spp === 3 ? "RGB" : "MONOCHROME2")));
  if (spp === 3) push(makeEl(0x0028, 0x0006, "US", u16(planar)));
  push(makeEl(0x0028, 0x0010, "US", u16(rows)));
  push(makeEl(0x0028, 0x0011, "US", u16(cols)));
  push(makeEl(0x0028, 0x0100, "US", u16(bits)));
  push(makeEl(0x0028, 0x0101, "US", u16(bits)));
  push(makeEl(0x0028, 0x0102, "US", u16(bits - 1)));
  push(makeEl(0x0028, 0x0103, "US", u16(signed ? 1 : 0)));
  push(makeEl(0x7fe0, 0x0010, bits === 8 ? "OB" : "OW", pixels));

  const total = parts.reduce((s, p) => s + p.byteLength, 0);
  const res = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    res.set(p, off);
    off += p.byteLength;
  }
  return res;
}

function makeNifti({ dims, datatype, bitpix, bigEndian = false, voxelBytes }) {
  const buf = new Uint8Array(352 + voxelBytes.byteLength);
  const dv = new DataView(buf.buffer);
  const le = !bigEndian;
  dv.setInt32(0, 348, le);
  dv.setInt16(40, dims.length, le);
  for (let i = 0; i < dims.length; i++) dv.setInt16(42 + 2 * i, dims[i], le);
  dv.setInt16(70, datatype, le);
  dv.setInt16(72, bitpix, le);
  dv.setFloat32(80, 0.75, le);
  dv.setFloat32(84, 0.75, le);
  dv.setFloat32(88, 2.5, le);
  dv.setFloat32(108, 352, le);
  dv.setFloat32(112, 1, le);
  dv.setFloat32(116, 0, le);
  buf[344] = 0x6e; // 'n'
  buf[345] = 0x2b; // '+'
  buf[346] = 0x31; // '1'
  buf.set(voxelBytes, 352);
  return buf;
}

let tomoz;
before(async () => {
  tomoz = await load();
});

describe("conformance", async () => {
  const doc = JSON.parse(await readFile(casesUrl, "utf8"));
  for (const c of doc.cases) {
    test(c.name, () => {
      const volume = phantom(c);
      assert.equal(sha256(bytesOf(volume.data)), c.samples_sha256, "phantom generator differs from the Rust one");
      const profile = c.profile ?? "balanced";
      const version = c.version ?? 1;
      const container = tomoz.encode(volume, { slab: c.slab, stripe: c.stripe, packing: c.packing, profile, version });
      assert.equal(sha256(container), c.container_sha256, "the WebAssembly build encodes differently from native");
      assert.equal(container.byteLength, c.container_bytes);

      const decoded = tomoz.decode(container);
      assert.deepEqual(
        { ...decoded, data: undefined },
        { depth: c.depth, height: c.height, width: c.width, bits: c.bits, signed: c.signed, channels: 1, data: undefined },
      );
      assert.deepEqual(decoded.data, volume.data);

      const start = Math.floor(c.depth / 2);
      const part = tomoz.decode(container, { slices: [start, c.depth] });
      assert.equal(part.depth, c.depth - start);
      assert.deepEqual(part.data, volume.data.subarray(start * c.height * c.width));

      const info = tomoz.info(container);
      assert.equal(info.version, version);
      assert.equal(info.channels, 1);
      assert.equal(info.sha256, c.samples_sha256);
      if (profile === "turbo") {
        assert.equal(info.predictor, "turbo");
      } else {
        const profiles = version === 3 ? doc.profiles_v3 : doc.profiles;
        const models = profiles?.[profile] ?? { model_2d: doc.model_2d, model_3d: doc.model_3d };
        assert.equal(info.model2d, models.model_2d);
        assert.equal(info.model3d, models.model_3d);
      }
    });
  }
});

describe("api", () => {
  test("accepts any array of samples", () => {
    const data = [0, 1, 2, 3, 4, 5, 6, 1023];
    const container = tomoz.encode({ depth: 2, height: 2, width: 2, bits: 10, data });
    assert.deepEqual(Array.from(tomoz.decode(container).data), data);
    const signed = tomoz.encode({ depth: 1, height: 2, width: 2, bits: 16, signed: true, data: [-32768, -1, 0, 32767] });
    assert.deepEqual(Array.from(tomoz.decode(signed.buffer).data), [-32768, -1, 0, 32767]);
  });

  test("reports invalid volumes", () => {
    assert.throws(() => tomoz.encode({ depth: 1, height: 1, width: 2, bits: 8, data: [0, 256] }), TomozError);
    assert.throws(() => tomoz.encode({ depth: 1, height: 1, width: 3, bits: 8, data: [0] }), /1 samples for 1×1×3/);
    assert.throws(() => tomoz.encode({ depth: -1, height: 1, width: 1, bits: 8, data: [] }), RangeError);
  });

  test("reports corrupt containers and keeps working", () => {
    const volume = phantom({ depth: 3, height: 16, width: 16, bits: 12, signed: false, seed: 9, noise: 30, step: 1 });
    const container = tomoz.encode(volume);
    assert.throws(() => tomoz.decode(new Uint8Array([1, 2, 3])), /not a Tomoz/);
    for (const at of [container.byteLength - 1, Math.floor(container.byteLength / 2), 40]) {
      const bad = container.slice();
      bad[at] ^= 0x10;
      assert.throws(() => tomoz.decode(bad), TomozError);
    }
    assert.throws(() => tomoz.decode(container.subarray(0, container.byteLength - 7)), TomozError);
    assert.throws(() => tomoz.decode(container, { slices: [2, 9] }), TomozError);
    assert.throws(() => tomoz.decode(container, { slices: [2, 2] }), RangeError);
    assert.deepEqual(tomoz.decode(container).data, volume.data);
  });

  test("loads from bytes", async () => {
    const bytes = await readFile(new URL("../tomoz_wasm.wasm", import.meta.url));
    const other = await load(bytes);
    const container = other.encode({ depth: 1, height: 1, width: 1, bits: 1, data: [1] });
    assert.deepEqual(Array.from(tomoz.decode(container).data), [1]);
  });

  test("supports turbo, fast, balanced and max profiles (newest version by default, older ones opt-in)", () => {
    const volume = phantom({ depth: 4, height: 24, width: 24, bits: 12, signed: true, seed: 11, noise: 40, step: 1 });
    const ids = new Set();
    for (const profile of ["fast", "balanced", "max"]) {
      const container = tomoz.encode(volume, { profile });
      const info = tomoz.info(container);
      assert.equal(info.version, 3);
      assert.equal(info.predictor, "neural");
      ids.add(`${info.model2d}:${info.model3d}`);
      assert.deepEqual(tomoz.decode(container).data, volume.data);

      for (const version of [1, 2]) {
        const older = tomoz.encode(volume, { profile, version });
        assert.equal(tomoz.info(older).version, version);
        assert.deepEqual(tomoz.decode(older).data, volume.data);
      }
    }
    assert.equal(ids.size, 3);

    const turbo = tomoz.encode(volume, { profile: "turbo" });
    const tInfo = tomoz.info(turbo);
    assert.equal(tInfo.version, 2);
    assert.equal(tInfo.predictor, "turbo");
    assert.deepEqual(tomoz.decode(turbo).data, volume.data);
    assert.deepEqual(tomoz.decode(turbo, { slices: [2, 4] }).data, volume.data.subarray(2 * 24 * 24));

    assert.throws(() => tomoz.encode(volume, { profile: "unknown" }), RangeError);
    assert.throws(() => tomoz.encode(volume, { version: 4 }), RangeError);
  });

  test("zero-copy pinned Container handle (open/info/decode/bytes/close)", () => {
    const volume = phantom({ depth: 6, height: 24, width: 24, bits: 12, signed: true, seed: 21, noise: 35, step: 1 });
    const encoded = tomoz.encode(volume, { slab: 2, profile: "balanced" });
    const handle = tomoz.open(encoded);
    assert.equal(handle.byteLength, encoded.byteLength);
    assert.equal(handle.closed, false);
    assert.equal(handle.info().version, 3);
    assert.deepEqual(handle.bytes(), encoded);
    assert.deepEqual(handle.decode().data, volume.data);
    assert.deepEqual(handle.decode({ slices: [2, 4] }).data, volume.data.subarray(2 * 24 * 24, 4 * 24 * 24));
    handle.close();
    handle.close(); // idempotent
    assert.equal(handle.closed, true);
    assert.throws(() => handle.info(), /closed/);
    assert.throws(() => handle.decode(), /closed/);
    assert.throws(() => tomoz.open(new Uint8Array([1, 2, 3])), TomozError);
  });

  test("supports lossless RGB (YCoCg-R 8-bit and direct 16-bit) and metadata", () => {
    const depth = 3, height = 16, width = 16;
    const rgb8 = new Uint16Array(depth * height * width * 3);
    for (let i = 0; i < rgb8.length; i++) rgb8[i] = (i * 29 + 11) & 0xff;
    const meta = new TextEncoder().encode("nifti1\0\0test-meta");
    const c8 = tomoz.encode({ depth, height, width, bits: 8, channels: 3, data: rgb8 }, { profile: "turbo", metadata: meta });
    const i8 = tomoz.info(c8);
    assert.equal(i8.version, 2);
    assert.equal(i8.channels, 3);
    assert.equal(i8.colorTransform, "ycocgr");
    assert.equal(i8.metadataBytes, meta.byteLength);
    const d8 = tomoz.decode(c8);
    assert.equal(d8.channels, 3);
    assert.deepEqual(d8.data, rgb8);
    const s8 = tomoz.decode(c8, { slices: [1, 2] });
    assert.deepEqual(s8.data, rgb8.subarray(height * width * 3, 2 * height * width * 3));

    const rgb16 = new Uint16Array(2 * 8 * 8 * 3);
    for (let i = 0; i < rgb16.length; i++) rgb16[i] = (i * 997) & 0xffff;
    const c16 = tomoz.encode({ depth: 2, height: 8, width: 8, bits: 16, channels: 3, data: rgb16 }, { profile: "turbo" });
    assert.equal(tomoz.info(c16).colorTransform, "none");
    assert.deepEqual(tomoz.decode(c16).data, rgb16);
  });
});

describe("viewer formats (.dcm and .nii/.nii.gz)", () => {
  test("parses and stacks multi-slice DICOM in anatomical order + planar RGB DICOM", () => {
    const makeSlicePx = (base) => {
      const a = new Int16Array(8 * 8);
      for (let i = 0; i < a.length; i++) a[i] = base + i;
      return new Uint8Array(a.buffer);
    };
    // Intentionally pass out-of-order z positions: +10, -5, +2.5
    const f1 = makeDicom({ rows: 8, cols: 8, bits: 16, signed: true, sliceZ: 10.0, instanceNum: 3, pixels: makeSlicePx(300) });
    const f2 = makeDicom({ rows: 8, cols: 8, bits: 16, signed: true, sliceZ: -5.0, instanceNum: 1, pixels: makeSlicePx(-100) });
    const f3 = makeDicom({ rows: 8, cols: 8, bits: 16, signed: true, sliceZ: 2.5, instanceNum: 2, pixels: makeSlicePx(100) });
    assert.equal(detectKind("IM0001", f1), "dicom");

    const stacked = stackDicomFiles(
      [
        { name: "slice_a.dcm", bytes: f1 },
        { name: "README.txt", bytes: new TextEncoder().encode("ignore me") },
        { name: "slice_b.dcm", bytes: f2 },
        { name: "slice_c.dcm", bytes: f3 },
      ],
      tomoz,
    );
    assert.equal(stacked.volume.depth, 3);
    assert.equal(stacked.details.filesUsed, 3);
    assert.equal(stacked.details.filesSkipped, 1);
    assert.equal(stacked.volume.data[0], -100);
    assert.equal(stacked.volume.data[64], 100);
    assert.equal(stacked.volume.data[128], 300);

    const encoded = tomoz.encode(stacked.volume, { profile: "turbo" });
    assert.deepEqual(tomoz.decode(encoded).data, stacked.volume.data);

    // Planar RGB DICOM (PlanarConfiguration = 1)
    const nPix = 6 * 6;
    const planarBytes = new Uint8Array(nPix * 3);
    for (let p = 0; p < nPix; p++) {
      planarBytes[p] = p; // R
      planarBytes[nPix + p] = 100 + p; // G
      planarBytes[2 * nPix + p] = 200 - p; // B
    }
    const rgbDcm = makeDicom({ rows: 6, cols: 6, spp: 3, planar: 1, bits: 8, signed: false, modality: "SC", pixels: planarBytes });
    const parsedRgb = tomoz.parseDicom(rgbDcm);
    assert.equal(parsedRgb.samplesPerPixel, 3);
    assert.equal(parsedRgb.data[0], 0);
    assert.equal(parsedRgb.data[1], 100);
    assert.equal(parsedRgb.data[2], 200);
    assert.equal(parsedRgb.data[3], 1);
    assert.equal(parsedRgb.data[4], 101);
    assert.equal(parsedRgb.data[5], 199);
  });

  test("parses .nii and .nii.gz (int16 LE/BE and rgb24) with CLI-compatible metadata", async () => {
    const voxels = new Int16Array(2 * 4 * 5);
    for (let i = 0; i < voxels.length; i++) voxels[i] = i * 50 - 800;
    const nii = makeNifti({ dims: [5, 4, 2], datatype: 4, bitpix: 16, voxelBytes: new Uint8Array(voxels.buffer) });
    const niiGz = new Uint8Array(gzipSync(nii));
    assert.equal(detectKind("scan.nii", nii), "nifti");
    assert.equal(detectKind("scan.nii.gz", niiGz), "nifti");

    const parsed = await parseNifti(niiGz);
    assert.equal(parsed.volume.depth, 2);
    assert.equal(parsed.volume.height, 4);
    assert.equal(parsed.volume.width, 5);
    assert.equal(parsed.volume.bits, 16);
    assert.equal(parsed.volume.signed, true);
    assert.deepEqual(parsed.volume.data, voxels);
    // Exact CLI b"nifti1\0\0" + endianness flag + 352-byte header
    assert.equal(parsed.metadata.byteLength, 8 + 1 + 352);
    assert.equal(new TextDecoder().decode(parsed.metadata.subarray(0, 6)), "nifti1");
    assert.equal(parsed.metadata[8], 0);

    const container = tomoz.encode(parsed.volume, { profile: "turbo", metadata: parsed.metadata });
    assert.equal(tomoz.info(container).metadataBytes, parsed.metadata.byteLength);
    assert.deepEqual(tomoz.decode(container).data, voxels);

    // Big-endian uint16 NIfTI
    const beBytes = new Uint8Array(4 * 2);
    const dv = new DataView(beBytes.buffer);
    [10, 500, 1024, 65000].forEach((v, i) => dv.setUint16(i * 2, v, false));
    const beNii = makeNifti({ dims: [2, 2], datatype: 512, bitpix: 16, bigEndian: true, voxelBytes: beBytes });
    const parsedBe = await parseNifti(beNii);
    assert.deepEqual(Array.from(parsedBe.volume.data), [10, 500, 1024, 65000]);
    assert.equal(parsedBe.metadata[8], 1);

    // RGB24 NIfTI
    const rgbBytes = Uint8Array.from([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
    const rgbNii = makeNifti({ dims: [2, 2], datatype: 128, bitpix: 24, voxelBytes: rgbBytes });
    const parsedRgb = await parseNifti(rgbNii);
    assert.equal(parsedRgb.volume.channels, 3);
    assert.deepEqual(Array.from(parsedRgb.volume.data), Array.from(rgbBytes));

    // Reject float32 cleanly
    const f32Nii = makeNifti({ dims: [2, 2], datatype: 16, bitpix: 32, voxelBytes: new Uint8Array(16) });
    await assert.rejects(() => parseNifti(f32Nii), /float32/);
  });

  test("parseNpy supports 4-D RGB arrays", () => {
    const hdr = "{'descr': '|u1', 'fortran_order': False, 'shape': (1, 2, 2, 3), }";
    const padLen = 16 - ((10 + hdr.length + 1) % 16);
    const fullHdr = hdr + " ".repeat(padLen % 16) + "\n";
    const body = Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    const buf = new Uint8Array(10 + fullHdr.length + body.length);
    buf.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, fullHdr.length & 0xff, fullHdr.length >> 8], 0);
    buf.set(new TextEncoder().encode(fullHdr), 10);
    buf.set(body, 10 + fullHdr.length);
    const parsed = parseNpy(buf);
    assert.equal(parsed.volume.channels, 3);
    assert.deepEqual(Array.from(parsed.volume.data), Array.from(body));
  });
});
