//! Conformance: fixed volumes must compress to exactly the same bytes on every
//! platform and build (x86-64, AArch64, WebAssembly; scalar or SIMD kernels;
//! one thread or many).
//!
//! The volumes are synthetic phantoms generated from a seed, so the cases fit
//! in `tests/conformance/cases.json`, which pins the SHA-256 of the samples
//! and of the container produced with the built-in models of each predictor
//! profile (`balanced` when a case names none). The JavaScript
//! test of the WebAssembly build (`crates/tomoz-wasm/js/test`) runs the same
//! cases. When the format or the built-in models change on purpose, refresh
//! the hashes with `TOMOZ_BLESS=1 cargo test -p tomoz-codec --test conformance`.

#![allow(clippy::unwrap_used)] // Helpers of tests panic on unexpected errors.

use sha2::{Digest, Sha256};
use tomoz_codec::{
    DecodeOptions, EncodeOptions, FormatVersion, ModelSet, Profile, Volume, decode, decode_slices, encode, value_range,
};

const CASES: &str = "tests/conformance/cases.json";

/// A disc phantom: flat background, a bright rim (sharp edges), and tissue
/// with a gradient and uniform noise, quantised to multiples of `step`.
/// `crates/tomoz-wasm/js/test/phantom.mjs` implements the same algorithm.
#[allow(clippy::too_many_arguments)]
fn phantom(
    depth: usize,
    height: usize,
    width: usize,
    bits: u8,
    signed: bool,
    seed: u32,
    noise: i64,
    step: i64,
) -> Volume {
    let (lo, hi) = value_range(bits, signed);
    let range = i64::from(hi) - i64::from(lo) + 1;
    let mut state = seed;
    let mut rand = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        i64::from(state >> 16)
    };
    let (cy, cx) = ((height / 2) as i64, (width / 2) as i64);
    let r = (height.min(width) * 2 / 5) as i64;
    let mut samples = Vec::with_capacity(depth * height * width);
    for z in 0..depth as i64 {
        let rz = r - z % 4;
        for y in 0..height as i64 {
            for x in 0..width as i64 {
                let d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                let v = if d2 > rz * rz {
                    0
                } else if d2 > (rz - 2) * (rz - 2) {
                    range * 3 / 4
                } else {
                    range / 4 + (x * 7 + y * 3 + z * 11) % (range / 8 + 1) + rand() % (noise + 1)
                };
                samples.push((i64::from(lo) + v.min(range - 1) / step * step) as i32);
            }
        }
    }
    Volume::new(depth, height, width, bits, signed, samples).unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sample_bytes(v: &Volume) -> Vec<u8> {
    if let Some(s) = v.as_i16() {
        s.iter().flat_map(|&x| x.to_le_bytes()).collect()
    } else {
        v.as_u16().unwrap().iter().flat_map(|&x| x.to_le_bytes()).collect()
    }
}

#[test]
fn containers_are_identical_everywhere() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CASES);
    let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let bless = std::env::var_os("TOMOZ_BLESS").is_some();
    let registry = ModelSet::builtin_registry();
    let profiles = Profile::ALL;
    let ids = |set: &ModelSet| [set.two_d.id().to_string(), set.three_d.id().to_string()];
    let mut failures = Vec::new();
    for case in doc["cases"].as_array_mut().unwrap() {
        let n = |k: &str| case[k].as_u64().unwrap_or_else(|| panic!("{k}"));
        let name = case["name"].as_str().unwrap().to_owned();
        let profile: Profile = case["profile"].as_str().unwrap_or("balanced").parse().unwrap();
        let version = match case["version"].as_u64().unwrap_or(1) {
            1 => FormatVersion::V1,
            2 => FormatVersion::V2,
            3 => FormatVersion::V3,
            v => panic!("{name}: unsupported conformance version {v}"),
        };
        let models = ModelSet::for_version(profile, version);
        let volume = phantom(
            n("depth") as usize,
            n("height") as usize,
            n("width") as usize,
            n("bits") as u8,
            case["signed"].as_bool().unwrap(),
            n("seed") as u32,
            n("noise") as i64,
            n("step") as i64,
        );
        let base = if profile.is_turbo() {
            EncodeOptions::with_profile(Profile::Turbo)
        } else {
            EncodeOptions { version, ..EncodeOptions::with_models(models.clone()) }
        };
        let options = EncodeOptions {
            slab: n("slab") as u16,
            stripe: n("stripe") as u16,
            packing: case["packing"].as_bool().unwrap(),
            ..base
        };
        let samples_sha = hex(&Sha256::digest(sample_bytes(&volume)));
        assert_eq!(samples_sha, hex(&volume.sha256()), "{name}: Volume::sha256 is the SHA-256 of 16-bit LE samples");
        // Every thread count produces the same container.
        let bytes = encode(&volume, &options).unwrap();
        for threads in [Some(1), Some(3)] {
            assert_eq!(
                encode(&volume, &EncodeOptions { threads, ..options.clone() }).unwrap(),
                bytes,
                "{name}: {threads:?} threads"
            );
        }
        let decode_options = DecodeOptions::with_registry(&registry);
        assert_eq!(decode(&bytes, &decode_options).unwrap(), volume, "{name}: round trip");
        let depth = volume.depth();
        let part = decode_slices(&bytes, &decode_options, depth / 2..depth).unwrap();
        assert_eq!(part, volume.slice_range(depth / 2..depth).unwrap(), "{name}: slices");

        let container_sha = hex(&Sha256::digest(&bytes));
        if bless {
            case["samples_sha256"] = samples_sha.into();
            case["container_sha256"] = container_sha.into();
            case["container_bytes"] = bytes.len().into();
            continue;
        }
        if case["samples_sha256"].as_str() != Some(samples_sha.as_str()) {
            failures.push(format!("{name}: phantom samples {samples_sha} (generator changed?)"));
        }
        if case["container_sha256"].as_str() != Some(container_sha.as_str()) {
            failures.push(format!("{name}: container {container_sha} ({} bytes)", bytes.len()));
        }
    }
    // The models of TMZ1 and TMZ2, and those of TMZ3.
    let generations = [("profiles", FormatVersion::V2), ("profiles_v3", FormatVersion::V3)];
    if bless {
        let balanced = ids(&ModelSet::for_version(Profile::Balanced, FormatVersion::V2));
        doc["model_2d"] = balanced[0].clone().into();
        doc["model_3d"] = balanced[1].clone().into();
        for (key, version) in generations {
            for profile in profiles {
                let [two_d, three_d] = ids(&ModelSet::for_version(profile, version));
                doc[key][profile.as_str()] = serde_json::json!({ "model_2d": two_d, "model_3d": three_d });
            }
        }
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
        return;
    }
    for (profile, (key, version)) in profiles.iter().flat_map(|&p| generations.map(|g| (p, g))) {
        let pinned = &doc[key][profile.as_str()];
        let pinned = [pinned["model_2d"].as_str().unwrap_or(""), pinned["model_3d"].as_str().unwrap_or("")];
        let builtin = ids(&ModelSet::for_version(profile, version));
        if pinned != [builtin[0].as_str(), builtin[1].as_str()] {
            failures.push(format!("{key} {profile}: pinned models {pinned:?}, built-in models are {builtin:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "conformance hashes differ:\n  {}\n(if the change is intended, run with TOMOZ_BLESS=1)",
        failures.join("\n  ")
    );
}
