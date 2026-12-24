/** An error reported by the codec (corrupt data, invalid volume, ...). */
export class TomozError extends Error {}

/** The header of a container, as returned by {@link Tomoz.info}. */
export interface Info {
  /** Container format version (`1` = TMZ1, `2` = TMZ2, `3` = TMZ3). */
  version: 1 | 2 | 3;
  depth: number;
  height: number;
  width: number;
  bits: number;
  signed: boolean;
  /** Channels per voxel (`1` grayscale, `3` lossless RGB). */
  channels: 1 | 3;
  /** Pixel predictor (`"neural"` or `"turbo"`). */
  predictor: "neural" | "turbo";
  /** Reversible colour transform (`"none"` or `"ycocgr"`). */
  colorTransform: "none" | "ycocgr";
  /** Slices per tile. */
  slab: number;
  /** Rows per tile. */
  stripe: number;
  tiles: number;
  /** Whether the samples are coded through a histogram of the values used. */
  packed: boolean;
  /** Length in bytes of opaque container metadata (e.g. NIfTI-1 header). */
  metadataBytes: number;
  /** SHA-256 of the samples as 16-bit little-endian integers (hex). */
  sha256: string;
  /** Identifiers of the models the container was coded with. */
  model2d: string;
  model3d: string;
}

/** A volume of samples, slice after slice, row after row. */
export interface Volume {
  depth: number;
  height: number;
  width: number;
  /** Significant bits per sample (1 to 16). */
  bits: number;
  signed: boolean;
  /** Channels per voxel (`1` grayscale, `3` RGB pixel-interleaved). */
  channels: 1 | 3;
  data: Int16Array | Uint16Array;
}

/** Parsed native DICOM Part 10 instance returned by {@link Tomoz.parseDicom}. */
export interface ParsedDicom {
  rows: number;
  columns: number;
  frames: number;
  bitsStored: number;
  bitsAllocated: number;
  signed: boolean;
  samplesPerPixel: 1 | 3;
  planarConfiguration: 0 | 1;
  photometric: string | null;
  modality: string | null;
  seriesUid: string | null;
  instanceNumber: number | null;
  slicePosition: number | null;
  rescaleSlope: number | null;
  rescaleIntercept: number | null;
  pixelSpacing: [number, number] | null;
  sliceThickness: number | null;
  transferSyntax: string | null;
  data: Int16Array | Uint16Array;
}

/** Built-in predictor profile trading speed against compression ratio. */
export type Profile = "turbo" | "fast" | "balanced" | "max";

export interface EncodeOptions {
  /** Slices per tile (default 32). */
  slab?: number;
  /** Rows per tile (default 512). */
  stripe?: number;
  /** Code sparse value sets through a histogram (default true). */
  packing?: boolean;
  /** Built-in predictor profile (default `"balanced"`). */
  profile?: Profile;
  /**
   * Container format version. By default the newest of the profile: `3`
   * (TMZ3), or `2` (TMZ2) for `"turbo"`. The other profiles also write `2`
   * and, for grayscale volumes, `1` (TMZ1), for older readers.
   */
  version?: 1 | 2 | 3;
  /** Optional opaque metadata bytes (e.g. `b"nifti1\0\0"` header envelope). */
  metadata?: BufferSource;
}

export interface DecodeOptions {
  /** Decode only slices `[start, end)`. */
  slices?: [number, number];
}

/**
 * A container pinned inside WebAssembly memory for zero-copy repeated slice/slab
 * decodes. Call {@link close} when finished.
 */
export class Container {
  private constructor();
  readonly byteLength: number;
  readonly closed: boolean;
  info(): Info;
  decode(options?: DecodeOptions): Volume;
  bytes(): Uint8Array;
  close(): void;
}

/** A loaded instance of the codec. Not safe to share between threads. */
export class Tomoz {
  private constructor(instance: WebAssembly.Instance);
  open(container: BufferSource): Container;
  info(container: BufferSource): Info;
  decode(container: BufferSource, options?: DecodeOptions): Volume;
  encode(
    volume: Omit<Volume, "data" | "signed" | "channels"> & {
      signed?: boolean;
      channels?: 1 | 3;
      data: ArrayLike<number>;
    },
    options?: EncodeOptions,
  ): Uint8Array;
  parseDicom(dicomBytes: BufferSource): ParsedDicom;
}

/**
 * Loads the codec; by default the `tomoz_wasm.wasm` file next to the module.
 */
export function load(source?: URL | string | Response | BufferSource | WebAssembly.Module): Promise<Tomoz>;
