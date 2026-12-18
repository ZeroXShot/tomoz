// Tomoz for JavaScript: decode and encode Tomoz containers in browsers and
// Node.js. The codec runs as WebAssembly (crates/tomoz-wasm) and computes
// exactly the same integers as the native library, so a volume decodes to the
// same samples, and encodes to the same bytes, on every platform.

const DEFAULT_MODULE = new URL("./tomoz_wasm.wasm", import.meta.url);
const HEADER_BYTES_EX = 24;

/** An error reported by the codec (corrupt data, invalid volume, ...). */
export class TomozError extends Error {
  constructor(message) {
    super(message);
    this.name = "TomozError";
  }
}

async function readModule(source) {
  if (source instanceof WebAssembly.Module) return source;
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) return WebAssembly.compile(source);
  if (typeof Response !== "undefined" && source instanceof Response) {
    if (typeof WebAssembly.compileStreaming === "function" && source.headers.get("content-type") === "application/wasm") {
      return WebAssembly.compileStreaming(source);
    }
    return WebAssembly.compile(await source.arrayBuffer());
  }
  const url = source instanceof URL ? source : new URL(String(source), import.meta.url);
  if (url.protocol === "file:") {
    const { readFile } = await import("node:fs/promises");
    return WebAssembly.compile(await readFile(url));
  }
  const response = await fetch(url);
  if (!response.ok) throw new TomozError(`cannot load ${url}: HTTP ${response.status}`);
  return readModule(response);
}

/**
 * Loads the codec.
 *
 * @param {URL | string | Response | BufferSource | WebAssembly.Module} [source]
 *   The WebAssembly module; by default `tomoz_wasm.wasm` next to this file.
 * @returns {Promise<Tomoz>}
 */
export async function load(source = DEFAULT_MODULE) {
  if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) {
    throw new TomozError("big-endian platforms are not supported");
  }
  const module = await readModule(source);
  const instance = await WebAssembly.instantiate(module, {});
  return new Tomoz(instance);
}

function asBytes(data) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  throw new TypeError("expected an ArrayBuffer or a typed array");
}

function sampleBytes(data, signed) {
  if ((signed && data instanceof Int16Array) || (!signed && data instanceof Uint16Array)) return asBytes(data);
  const out = new Uint16Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data[i] & 0xffff;
  return asBytes(out);
}

const PROFILE_CODES = {
  balanced: 0,
  default: 0,
  fast: 1,
  max: 2,
  best: 2,
  turbo: 3,
};

/** A loaded instance of the codec. Not safe to share between threads. */
export class Tomoz {
  #exports;
  #broken = null;

  /** @param {WebAssembly.Instance} instance */
  constructor(instance) {
    this.#exports = instance.exports;
  }

  #error() {
    const ex = this.#exports;
    const ptr = ex.tomoz_error() >>> 0;
    const len = ex.tomoz_error_len() >>> 0;
    return new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ptr, len));
  }

  // Copies `input` into the module, calls `name(ptr, len, ...args)` and
  // returns a copy of the result buffer.
  #call(name, input, ...args) {
    if (this.#broken) throw new TomozError(`the codec stopped after an internal error (${this.#broken}); load it again`);
    const ex = this.#exports;
    const len = input.byteLength;
    let ptr = 0;
    try {
      ptr = ex.tomoz_alloc(len) >>> 0;
      new Uint8Array(ex.memory.buffer, ptr, len).set(input);
      const out = ex[name](ptr, len, ...args) >>> 0;
      if (out === 0) throw new TomozError(this.#error());
      const outLen = ex.tomoz_result_len() >>> 0;
      const copy = new Uint8Array(ex.memory.buffer, out, outLen).slice();
      ex.tomoz_free(out, outLen);
      return copy;
    } catch (e) {
      // A trap (a bug in the codec) leaves the module in an unknown state.
      if (e instanceof WebAssembly.RuntimeError) this.#broken = e.message;
      throw e;
    } finally {
      if (!this.#broken && ptr !== 0) ex.tomoz_free(ptr, len);
    }
  }

  /**
   * The header of a container: version, shape, channels, sample format,
   * predictor, color transform, tiling, models and the SHA-256 of the samples.
   *
   * @param {BufferSource} container
   */
  info(container) {
    return JSON.parse(new TextDecoder().decode(this.#call("tomoz_info", asBytes(container))));
  }

  /**
   * Decodes a container, or only slices `[start, end)` of it (decoding just
   * the tiles that hold them). A full decode verifies the SHA-256 of the
   * samples; every decode verifies the checksums of the tiles it reads.
   *
   * @param {BufferSource} container
   * @param {{ slices?: [number, number] }} [options]
   * @returns {{ depth: number, height: number, width: number, bits: number,
   *   signed: boolean, channels: number, data: Int16Array | Uint16Array }}
   */
  decode(container, { slices } = {}) {
    let z0 = 0;
    let z1 = 0;
    if (slices !== undefined) {
      [z0, z1] = slices;
      if (!Number.isInteger(z0) || !Number.isInteger(z1) || z0 < 0 || z1 <= z0 || z1 > 0xffffffff) {
        throw new RangeError("slices must be [start, end) with 0 <= start < end");
      }
    }
    const out = this.#call("tomoz_decode_ex", asBytes(container), z0, z1);
    const header = new DataView(out.buffer, 0, HEADER_BYTES_EX);
    const [depth, height, width, bits, signed, channels] = [0, 4, 8, 12, 16, 20].map((o) => header.getUint32(o, true));
    const n = (out.byteLength - HEADER_BYTES_EX) / 2;
    const data = signed ? new Int16Array(out.buffer, HEADER_BYTES_EX, n) : new Uint16Array(out.buffer, HEADER_BYTES_EX, n);
    return { depth, height, width, bits, signed: signed !== 0, channels, data };
  }

  /**
   * Encodes a grayscale (`channels = 1`) or RGB (`channels = 3`, unsigned)
   * volume. `data` holds `depth × height × width × channels` samples, slice
   * after slice, row after row; values must fit in `bits` bits (two's
   * complement when `signed`).
   *
   * @param {{ depth: number, height: number, width: number, bits: number,
   *   signed?: boolean, channels?: 1 | 3, data: ArrayLike<number> }} volume
   * @param {{ slab?: number, stripe?: number, packing?: boolean,
   *   profile?: "turbo" | "fast" | "balanced" | "max", version?: 1 | 2,
   *   metadata?: BufferSource }} [options]
   * @returns {Uint8Array}
   */
  encode(volume, { slab = 0, stripe = 0, packing = true, profile = "balanced", version = 0, metadata } = {}) {
    const { depth, height, width, bits, signed = false, channels = 1, data } = volume;
    for (const [k, v] of Object.entries({ depth, height, width, bits, slab, stripe, channels })) {
      if (!Number.isInteger(v) || v < 0 || v > 0xffffffff) throw new RangeError(`${k} must be a non-negative integer`);
    }
    if (channels !== 1 && channels !== 3) {
      throw new RangeError(`channels must be 1 or 3, got ${channels}`);
    }
    if (version !== 0 && version !== 1 && version !== 2) {
      throw new RangeError(`version must be 1 or 2, got ${version}`);
    }
    const profileCode = PROFILE_CODES[String(profile).toLowerCase()];
    if (profileCode === undefined) {
      throw new RangeError(`unknown profile ${JSON.stringify(profile)} (expected "turbo", "fast", "balanced" or "max")`);
    }
    const expected = depth * height * width * channels;
    if (data.length !== expected) {
      throw new TomozError(
        channels === 3
          ? `${data.length} samples for ${depth}×${height}×${width}×3`
          : `${data.length} samples for ${depth}×${height}×${width}`,
      );
    }
    const bytes = sampleBytes(data, signed);
    const metaBytes = metadata ? asBytes(metadata) : null;
    if (this.#broken) throw new TomozError(`the codec stopped after an internal error (${this.#broken}); load it again`);
    const ex = this.#exports;
    let ptr = 0;
    let metaPtr = 0;
    const len = bytes.byteLength;
    const metaLen = metaBytes ? metaBytes.byteLength : 0;
    try {
      ptr = ex.tomoz_alloc(len) >>> 0;
      if (metaLen > 0) metaPtr = ex.tomoz_alloc(metaLen) >>> 0;
      new Uint8Array(ex.memory.buffer, ptr, len).set(bytes);
      if (metaLen > 0) new Uint8Array(ex.memory.buffer, metaPtr, metaLen).set(metaBytes);
      const out =
        ex.tomoz_encode_ex(
          ptr,
          len,
          depth,
          height,
          width,
          bits,
          signed ? 1 : 0,
          channels,
          slab,
          stripe,
          packing ? 1 : 0,
          profileCode,
          version,
          metaPtr,
          metaLen,
        ) >>> 0;
      if (out === 0) throw new TomozError(this.#error());
      const outLen = ex.tomoz_result_len() >>> 0;
      const copy = new Uint8Array(ex.memory.buffer, out, outLen).slice();
      ex.tomoz_free(out, outLen);
      return copy;
    } catch (e) {
      if (e instanceof WebAssembly.RuntimeError) this.#broken = e.message;
      throw e;
    } finally {
      if (!this.#broken && metaPtr !== 0) ex.tomoz_free(metaPtr, metaLen);
      if (!this.#broken && ptr !== 0) ex.tomoz_free(ptr, len);
    }
  }

  /**
   * Parses a native (uncompressed) DICOM Part 10 file (grayscale or RGB,
   * single- or multi-frame) and returns its attributes and extracted 16-bit
   * samples (pixel-interleaved `R, G, B` when `samplesPerPixel === 3`).
   *
   * @param {BufferSource} dicomBytes
   */
  parseDicom(dicomBytes) {
    const out = this.#call("tomoz_parse_dicom", asBytes(dicomBytes));
    const jsonLen = new DataView(out.buffer, 0, 4).getUint32(0, true);
    const meta = JSON.parse(new TextDecoder().decode(out.subarray(4, 4 + jsonLen)));
    const raw = out.slice(4 + jsonLen);
    const data = meta.signed ? new Int16Array(raw.buffer) : new Uint16Array(raw.buffer);
    return { ...meta, data };
  }
}
