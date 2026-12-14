# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's "Report a
vulnerability" button (Security → Advisories) on this repository, not in
public issues. Include the affected component, version or commit, and a
reproducer if you have one (a crashing input from the fuzzers is ideal). You
should get an acknowledgement within a week.

## What counts

Tomoz reads untrusted input in several places, and each of them is expected to
fail cleanly — an error, never a crash, a hang or an unbounded allocation:

| Input | Component | Guard |
|---|---|---|
| Tomoz containers (`.tmz`) | `tomoz-codec` | Header CRC, per-tile stream and sample CRCs, SHA-256 of the volume, `DecodeOptions::max_samples`, fallible allocation |
| DICOM archives (`.tmzd`) | `tomoz-archive` | Header and table CRCs, zstd sizes bounded by the frame (no trust in declared sizes), SHA-256 per restored file, `Archive::with_max_samples` per stack, `Archive::restore_each` holding one stack at a time |
| DICOM files | `tomoz-dicom` | Bounds-checked parser that never allocates from declared lengths |
| Model files (`.tzm`) | `tomoz-codec` | Layer shapes validated; the loader proves that no integer accumulator can overflow |
| S3 requests | `tomoz-gateway` | AWS Signature V4 (header and per-chunk), clock-skew window, body size limit, memory budget shared by all request bodies, connection limit, payload hashes and checksums (unknown algorithms refused) |

Each of these has a fuzz target in `fuzz/`, run weekly in CI.

### Decoding limits

A few bytes of container can describe a large constant volume, so every
decoder bounds the samples it accepts and reports a larger volume with a
distinct error (`Error::LimitExceeded`, "exceeds the decoder limit"), not as
corruption:

| Where | Default limit | Change it with |
|---|---|---|
| Library (`DecodeOptions::with_registry`), Python `decode` | 2³⁰ samples (2 GiB of 16-bit samples) | `DecodeOptions::max_samples`, `max_samples=` |
| `tomoz` command line | 2³⁴ samples (32 GiB), the default of Tomoz 0.1 and 0.2: files named on a command line are trusted | `--max-samples` |
| Gateway (its own archives) | 2³⁴ samples | `limits.max_samples` |
| WebAssembly | 2²⁷ samples (256 MiB) | — |

Lower the command-line limit when reading untrusted files. `tomoz dicom
unpack` and `verify` hold one decoded stack and a batch of restored files
(64 MiB, or one larger file) at a time, so an archive cannot make them hold
more than one stack's worth of samples.

## Deployment notes

- The gateway listens on `127.0.0.1` by default. Expose it only behind TLS
  termination (a reverse proxy or a service mesh); it speaks plain HTTP.
- Authentication is on by default (`auth.mode = "sigv4"`) and the gateway
  refuses to start without a credentials file. Keep that file readable only by
  the service user; never bake it into an image.
- `auth.mode = "none"` exists for local experiments only.
- Health and metrics (`/_tomoz/health`, `/_tomoz/metrics`) are not
  authenticated and reveal object counts and sizes, not object contents or
  keys. Restrict them at the proxy if that matters to you.
- Every access key can read, write and delete every bucket: run one gateway
  per tenant.
- Request bodies are buffered in memory within `limits.max_request_buffer_bytes`
  (8 GiB by default, shared by all connections); size it, and
  `limits.max_object_bytes`, to the machine.
- If `index.sqlite` is lost, the gateway refuses to start rather than treat
  every stored file as a leftover; restore the index with the files.
- Medical images are personal data. Tomoz compresses them losslessly and does
  not de-identify them: apply your institution's de-identification and access
  policies before and after storage.
