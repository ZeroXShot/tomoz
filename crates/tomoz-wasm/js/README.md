# @zeroxshot/tomoz (JavaScript / WebAssembly)

Decode and encode [Tomoz](https://github.com/ZeroXShot/tomoz) containers in
browsers and Node.js. The codec is the Rust implementation compiled to
WebAssembly (with batched 128-bit SIMD); it computes exactly the same integers
as the native library, so a container decodes to the same samples — and a
volume encodes to the same bytes — everywhere. No dependencies, no network
access.

```sh
npm install @zeroxshot/tomoz
```

```js
import { load } from "@zeroxshot/tomoz";

const tomoz = await load(); // fetches tomoz_wasm.wasm next to the module

const info = tomoz.info(bytes); // { version, depth, height, width, bits, signed, channels, predictor, … }

// Whole volume (checks every tile checksum and the SHA-256 of the samples):
const { depth, height, width, data } = tomoz.decode(bytes); // data: Int16Array | Uint16Array

// Zero-copy pinned handle for repeated interactive slab decoding:
const handle = tomoz.open(bytes);
const part = handle.decode({ slices: [40, 42] }); // decodes only the tiles holding slices 40..42
handle.close();

// Encoding (TMZ3 by default, TMZ2 for "turbo"; profile: "turbo" | "fast" | "balanced" | "max"):
const container = tomoz.encode(
  { depth, height, width, bits: 12, signed: true, data },
  { slab: 16, profile: "balanced" },
);
```

`load()` also accepts a URL, a `Response`, bytes or a compiled
`WebAssembly.Module`, for bundlers and Content-Security-Policy setups.
Errors from the codec are thrown as `TomozError`. One instance is not
thread-safe; use one per worker (the demo viewer runs encoding, interactive
decoding and adjacent-slab prefetching in separate Web Workers).

## Build and test

```sh
npm run build   # cargo build --release --target wasm32-unknown-unknown -p tomoz-wasm
npm test        # conformance: native TMZ1, TMZ2 and TMZ3 container bytes, bit for bit
npm run demo    # the viewer on http://127.0.0.1:8765/demo/
```

The demo opens `.tmz` containers, single or multi-file DICOM (`.dcm` / folders),
NIfTI-1 (`.nii` / `.nii.gz`) and `.npy` arrays (grayscale & lossless RGB),
shows slices with window/level, decodes and prefetches slabs on demand and
verifies the decoded samples against the container's SHA-256 with WebCrypto.

## C ABI

The module exports a small C ABI (`tomoz_alloc`, `tomoz_free`,
`tomoz_decode`, `tomoz_decode_ex`, `tomoz_encode`, `tomoz_encode_with_profile`,
`tomoz_encode_ex`, `tomoz_info`, `tomoz_parse_dicom`, `tomoz_result_len`,
`tomoz_error`, `tomoz_error_len`), documented in [`src/lib.rs`](../src/lib.rs),
for hosts other than JavaScript.
