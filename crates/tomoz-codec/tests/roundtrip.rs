//! Lossless round trips and robustness of the decoder.

#![allow(clippy::unwrap_used)] // Helpers of tests panic on unexpected errors.

use proptest::prelude::*;
use tomoz_codec::{
    ColorTransform, DecodeOptions, EncodeOptions, Error, FormatVersion, Model, ModelSet, Predictor, Profile, Volume,
    decode, decode_slices, encode, inspect, value_range,
};

fn models() -> &'static ModelSet {
    static MODELS: std::sync::OnceLock<ModelSet> = std::sync::OnceLock::new();
    MODELS.get_or_init(ModelSet::untrained)
}

/// The built-in models and the untrained ones.
fn registry() -> &'static Vec<Model> {
    static REGISTRY: std::sync::OnceLock<Vec<Model>> = std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut all = ModelSet::builtin_registry();
        all.extend([models().two_d.clone(), models().three_d.clone()]);
        all
    })
}

/// Settings that reach every tile coder.
fn every_coder(slab: u16, stripe: u16) -> Vec<EncodeOptions> {
    let of = |version| EncodeOptions { version, ..EncodeOptions::with_profile(Profile::Fast) };
    let all = vec![
        EncodeOptions::with_models(models().clone()),
        of(FormatVersion::V1),
        of(FormatVersion::V2),
        of(FormatVersion::V3),
        EncodeOptions::with_profile(Profile::Turbo),
    ];
    all.into_iter().map(|options| EncodeOptions { slab, stripe, ..options }).collect()
}

/// Checks the round trip with every coder; returns the container of the
/// first one.
fn roundtrip(volume: &Volume, slab: u16, stripe: u16) -> Vec<u8> {
    let mut first = None;
    for options in every_coder(slab, stripe) {
        let bytes = encode(volume, &options).unwrap();
        let back = decode(&bytes, &DecodeOptions::with_registry(registry())).unwrap();
        assert_eq!(&back, volume, "{:?} {:?}", options.version, options.predictor);
        first.get_or_insert(bytes);
    }
    first.unwrap()
}

/// Values with structure (gradients, flat regions, edges) and noise.
fn structured(depth: usize, height: usize, width: usize, bits: u8, signed: bool, seed: u64) -> Volume {
    let (lo, hi) = value_range(bits, signed);
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let span = i64::from(hi) - i64::from(lo);
    let mut samples = Vec::with_capacity(depth * height * width);
    for z in 0..depth {
        for y in 0..height {
            for xx in 0..width {
                let base =
                    (span / 2 + (y as i64 * 37 + xx as i64 * 11 + z as i64 * 5) % (span / 4 + 1)) + i64::from(lo);
                let v = match next() % 10 {
                    0..=2 if xx > width / 2 => i64::from(lo),
                    3 => i64::from(lo) + (next() as i64).rem_euclid(span + 1),
                    _ => base + (next() % 7) as i64 - 3,
                };
                samples.push(v.clamp(i64::from(lo), i64::from(hi)) as i32);
            }
        }
    }
    Volume::new(depth, height, width, bits, signed, samples).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn lossless(
        depth in 1usize..7,
        height in 1usize..40,
        width in 1usize..40,
        bits in 1u8..=16,
        signed in any::<bool>(),
        slab in 1u16..5,
        stripe in 1u16..50,
        seed in any::<u64>(),
    ) {
        let v = structured(depth, height, width, bits, signed, seed);
        roundtrip(&v, slab, stripe);
    }
}

#[test]
fn slice_ranges_decode_alone() {
    let v = structured(11, 13, 9, 12, true, 21);
    let bytes = roundtrip(&v, 3, 5);
    let options = DecodeOptions::with_registry(models());
    for (a, b) in [(0, 1), (0, 11), (2, 3), (3, 6), (5, 11), (10, 11)] {
        let part = decode_slices(&bytes, &options, a..b).unwrap();
        assert_eq!(part.depth(), b - a);
        assert_eq!(part, v.slice_range(a..b).unwrap(), "slices {a}..{b}");
    }
    assert!(decode_slices(&bytes, &options, 3..3).is_err());
    assert!(decode_slices(&bytes, &options, 5..12).is_err());
}

#[test]
fn constant_and_extreme_volumes() {
    for (bits, signed, value) in
        [(16, true, -32768), (16, true, 32767), (16, false, 65535), (1, false, 1), (8, false, 0)]
    {
        let v = Volume::new(3, 17, 9, bits, signed, vec![value; 3 * 17 * 9]).unwrap();
        roundtrip(&v, 2, 5);
    }
    // Full-range noise in every bit depth.
    for bits in [1u8, 7, 12, 16] {
        roundtrip(&structured(2, 20, 33, bits, true, 99), 32, 512);
    }
}

#[test]
fn sparse_values_are_packed() {
    let samples: Vec<i32> = (0..4 * 30 * 30).map(|i| ((i * 31) % 400) * 4 - 800).collect();
    let v = Volume::new(4, 30, 30, 12, true, samples).unwrap();
    let bytes = roundtrip(&v, 32, 512);
    assert!(inspect(&bytes).unwrap().packed());
}

#[test]
fn header_reports_geometry() {
    let v = structured(5, 21, 13, 12, false, 3);
    let bytes = roundtrip(&v, 2, 8);
    let h = inspect(&bytes).unwrap();
    assert_eq!((h.depth, h.height, h.width, h.bits, h.signed), (5, 21, 13, 12, false));
    assert_eq!((h.slabs(), h.stripes(), h.tile_count()), (3, 3, 9));
    assert_eq!(h.sha256, v.sha256());
}

#[test]
fn corruption_is_detected() {
    let v = structured(3, 24, 24, 12, true, 5);
    let options = DecodeOptions::with_registry(registry());
    for coder in every_coder(2, 12) {
        let bytes = encode(&v, &coder).unwrap();
        let header_len = inspect(&bytes).unwrap().header_len;
        // Flipping any byte must give an error, never a wrong volume or a panic.
        for i in (0..bytes.len()).step_by(7) {
            let mut b = bytes.clone();
            b[i] ^= 0x5a;
            match decode(&b, &options) {
                Ok(back) => panic!("corruption at {i} (header {header_len}) decoded to a volume equal: {}", back == v),
                Err(
                    Error::NotTomoz
                    | Error::Corrupt(_)
                    | Error::LimitExceeded { .. }
                    | Error::Checksum(_)
                    | Error::Truncated
                    | Error::Unsupported(_)
                    | Error::UnknownModel(_),
                ) => {}
                Err(e) => panic!("unexpected error kind at {i}: {e}"),
            }
        }
        for cut in [0, 3, 50, header_len, bytes.len() - 1] {
            assert!(decode(&bytes[..cut], &options).is_err(), "cut at {cut}");
        }
    }
}

/// Corrupt tiles whose checksums are right, as an attacker would make them,
/// give an error or a volume, never a panic.
#[test]
fn forged_tiles_never_panic() {
    let v = structured(3, 24, 24, 12, true, 5);
    let options = DecodeOptions { verify_sha256: false, ..DecodeOptions::with_registry(registry()) };
    for coder in every_coder(3, 24) {
        let bytes = encode(&v, &coder).unwrap();
        let header_len = inspect(&bytes).unwrap().header_len;
        for i in (header_len..bytes.len()).step_by(3) {
            for flip in [0x01, 0x5a, 0xff] {
                let mut b = bytes.clone();
                b[i] ^= flip;
                // The only entry of the tile table and the header checksum.
                let stream_crc = crc32c::crc32c(&b[header_len..]);
                b[header_len - 12..header_len - 8].copy_from_slice(&stream_crc.to_le_bytes());
                let header_crc = crc32c::crc32c(&b[..header_len - 4]);
                b[header_len - 4..header_len].copy_from_slice(&header_crc.to_le_bytes());
                match decode(&b, &options) {
                    Ok(back) => assert_eq!(back, v, "wrong samples with the right checksum"),
                    Err(Error::Corrupt(_) | Error::Checksum(_)) => {}
                    Err(e) => panic!("unexpected error kind at {i}: {e}"),
                }
            }
        }
    }
}

#[test]
fn huge_dimensions_are_rejected() {
    // Found by fuzzing: depth × height × width overflowed a u64 and slipped
    // under the sample limit.
    let volume = structured(2, 8, 8, 12, false, 1);
    let mut bytes = roundtrip(&volume, 32, 512);
    bytes[8..20].fill(0xFF);
    assert!(matches!(inspect(&bytes), Err(Error::Corrupt("volume dimensions"))));
    assert!(matches!(decode(&bytes, &DecodeOptions::with_registry(models())), Err(Error::Corrupt(_))));
}

#[test]
fn builtin_models_are_the_released_ones() {
    // Changing a model file changes every container: it must be deliberate.
    let tz1 = |profile| ModelSet::for_version(profile, FormatVersion::V2);
    let m = tz1(Profile::Balanced);
    assert_eq!(m.two_d.id().to_string(), "78f954e342dbbd3eef09fc52ab780e42");
    assert_eq!(m.three_d.id().to_string(), "fe411d9822c41fac88240c959e0e48ea");
    assert_eq!((m.two_d.name(), m.three_d.name()), ("tz1-2d-h48x48", "tz1-3d-h48x48"));

    let fast = tz1(Profile::Fast);
    assert_eq!(fast.two_d.id().to_string(), "5699566c1a2a843a532bd57c8c553f3d");
    assert_eq!(fast.three_d.id().to_string(), "5beca8a24830dff2455dbd14d24f98db");
    assert_eq!((fast.two_d.name(), fast.three_d.name()), ("tz1-fast-2d-h16", "tz1-fast-3d-h16"));

    let max = tz1(Profile::Max);
    assert_eq!(max.two_d.id().to_string(), "7f0c4d92168e4efa611a18fd7a19e31e");
    assert_eq!(max.three_d.id().to_string(), "73ddd2d46b7276035bfe3d8261f9e75a");
    assert_eq!((max.two_d.name(), max.three_d.name()), ("tz1-max-2d-h96x96", "tz1-max-3d-h96x96"));
}

#[test]
fn builtin_tz2_models_are_the_released_ones() {
    let expected = [
        (Profile::Fast, "b64510cdb575d165aae6e65898b3098f", "c3ea6d786bb5a24e3a7ae457e5123693"),
        (Profile::Balanced, "4594ef98a339a290352afd2391f4cb89", "b3027f47098888aa9aabcf1fda56ba4b"),
        (Profile::Max, "1816cb12bf9058ceddc0a72ec6b465a8", "f2460def0a5014e1d879140a7fea39df"),
    ];
    for (profile, two_d, three_d) in expected {
        let m = ModelSet::for_version(profile, FormatVersion::V3);
        assert_eq!([m.two_d.id().to_string(), m.three_d.id().to_string()], [two_d, three_d], "{profile}");
    }
}

#[test]
fn builtin_profiles_roundtrip_with_shared_registry() {
    let v = structured(4, 24, 24, 12, true, 17);
    let registry = ModelSet::builtin_registry();
    // Two models per profile and generation.
    assert_eq!(registry.len(), Profile::ALL.len() * 4);
    let mut ids = std::collections::HashSet::new();
    for profile in Profile::ALL {
        let parsed: Profile = profile.as_str().parse().unwrap();
        assert_eq!(parsed, profile);
        for version in [FormatVersion::V1, FormatVersion::V2, FormatVersion::V3] {
            let bytes = encode(&v, &EncodeOptions { version, ..EncodeOptions::with_profile(profile) }).unwrap();
            let h = inspect(&bytes).unwrap();
            assert_eq!(h.version, version.as_u16());
            ids.insert((h.model_2d, h.model_3d));
            let back = decode(&bytes, &DecodeOptions::with_registry(&registry)).unwrap();
            assert_eq!(back, v, "profile {profile} {version:?}");
        }
    }
    assert_eq!(ids.len(), Profile::ALL.len() * 2);
    assert!("invalid".parse::<Profile>().is_err());
}

#[test]
fn unknown_models_are_reported() {
    let v = structured(2, 8, 8, 8, false, 1);
    let bytes = roundtrip(&v, 32, 512);
    let empty: Vec<Model> = Vec::new();
    let err = decode(&bytes, &DecodeOptions::with_registry(&empty)).unwrap_err();
    assert!(matches!(err, Error::UnknownModel(_)));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn garbage_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..300)) {
        let mut b = vec![0x89, b'T', b'M', b'Z', 1, 0];
        b.extend_from_slice(&bytes);
        let _ = decode(&b, &DecodeOptions::with_registry(models()));
        for version in [2, 3] {
            b[4] = version;
            let _ = decode(&b, &DecodeOptions::with_registry(models()));
        }
    }
}

#[test]
fn tmz2_turbo_and_neural_roundtrip_and_random_access() {
    let registry = ModelSet::builtin_registry();
    let empty: Vec<Model> = Vec::new();
    // Cover narrow (< 16, 1-lane) and wide (>= 16, 4-lane, non-multiple of 4) volumes.
    for (d, h, w, bits, signed) in
        [(5, 19, 11, 12, true), (6, 33, 67, 12, true), (4, 24, 64, 16, false), (1, 32, 48, 8, false)]
    {
        let v = structured(d, h, w, bits, signed, (d * 100 + w) as u64);
        // Turbo (no neural models needed for decode).
        let turbo_opts = EncodeOptions { slab: 2, stripe: 17, ..EncodeOptions::with_profile(Profile::Turbo) };
        let turbo_bytes = encode(&v, &turbo_opts).unwrap();
        let h_t = inspect(&turbo_bytes).unwrap();
        assert_eq!(h_t.version, 2);
        assert_eq!(h_t.predictor, Predictor::Turbo);
        assert_eq!(h_t.channels, 1);
        assert_eq!(decode(&turbo_bytes, &DecodeOptions::with_registry(&empty)).unwrap(), v);
        // Thread invariance.
        let t1 = encode(&v, &EncodeOptions { threads: Some(1), ..turbo_opts.clone() }).unwrap();
        let t4 = encode(&v, &EncodeOptions { threads: Some(4), ..turbo_opts }).unwrap();
        assert_eq!(t1, t4);
        if d > 2 {
            let part = decode_slices(&turbo_bytes, &DecodeOptions::with_registry(&empty), 1..d - 1).unwrap();
            assert_eq!(part, v.slice_range(1..d - 1).unwrap());
        }
        // TMZ2 Neural (`fast` profile).
        let nn_opts = EncodeOptions {
            slab: 2,
            stripe: 17,
            version: FormatVersion::V2,
            ..EncodeOptions::with_profile(Profile::Fast)
        };
        let nn_bytes = encode(&v, &nn_opts).unwrap();
        let h_n = inspect(&nn_bytes).unwrap();
        assert_eq!(h_n.version, 2);
        assert_eq!(h_n.predictor, Predictor::Neural);
        assert_eq!(decode(&nn_bytes, &DecodeOptions::with_registry(&registry)).unwrap(), v);
        if d > 2 {
            let part = decode_slices(&nn_bytes, &DecodeOptions::with_registry(&registry), 1..d - 1).unwrap();
            assert_eq!(part, v.slice_range(1..d - 1).unwrap());
        }
    }
}

#[test]
fn tmz2_rgb_ycocgr_and_16bit_roundtrip() {
    let registry = ModelSet::builtin_registry();
    let empty: Vec<Model> = Vec::new();
    for (bits, expect_ct) in [
        (8u8, ColorTransform::YCoCgR),
        (12, ColorTransform::YCoCgR),
        (15, ColorTransform::YCoCgR),
        (16, ColorTransform::None),
    ] {
        let (d, h, w) = (5, 29, 53);
        let max_v = (1u32 << bits) - 1;
        let mut samples = Vec::with_capacity(d * h * w * 3);
        let mut x = 0x5EED_1234u64 ^ u64::from(bits);
        for z in 0..d {
            for y in 0..h {
                for xx in 0..w {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let base = ((z * 17 + y * 9 + xx * 5) as u32) % (max_v / 2 + 1);
                    let r = (base + (x as u32 & 7)).min(max_v) as u16;
                    let g = (base + ((x >> 8) as u32 & 7)).min(max_v) as u16;
                    let b = (base + ((x >> 16) as u32 & 7)).min(max_v) as u16;
                    samples.extend_from_slice(&[r, g, b]);
                }
            }
        }
        let v = Volume::from_u16_rgb(d, h, w, bits, samples).unwrap();
        assert!(v.is_rgb());
        assert_eq!(v.channels(), 3);

        // Turbo RGB
        let turbo_opts = EncodeOptions { slab: 2, stripe: 16, ..EncodeOptions::with_profile(Profile::Turbo) };
        let tb = encode(&v, &turbo_opts).unwrap();
        let ht = inspect(&tb).unwrap();
        assert_eq!((ht.version, ht.channels, ht.predictor, ht.color_transform), (2, 3, Predictor::Turbo, expect_ct));
        assert_eq!(decode(&tb, &DecodeOptions::with_registry(&empty)).unwrap(), v);
        let part = decode_slices(&tb, &DecodeOptions::with_registry(&empty), 1..4).unwrap();
        assert_eq!(part, v.slice_range(1..4).unwrap());

        // Neural RGB (`fast`); TMZ1 has no color, so TMZ2 is written instead.
        for (version, written) in [(FormatVersion::V1, 2), (FormatVersion::V2, 2), (FormatVersion::V3, 3)] {
            let nn_opts = EncodeOptions { slab: 2, stripe: 16, version, ..EncodeOptions::with_profile(Profile::Fast) };
            let nb = encode(&v, &nn_opts).unwrap();
            let hn = inspect(&nb).unwrap();
            assert_eq!((hn.version, hn.channels, hn.predictor), (written, 3, Predictor::Neural));
            assert_eq!(hn.color_transform, expect_ct);
            assert_eq!(decode(&nb, &DecodeOptions::with_registry(&registry)).unwrap(), v);
            let part_n = decode_slices(&nb, &DecodeOptions::with_registry(&registry), 2..5).unwrap();
            assert_eq!(part_n, v.slice_range(2..5).unwrap());
        }
    }
}

/// Built-in models of the other generation are replaced by those of the same
/// profile; models of one's own are not.
#[test]
fn models_follow_the_version() {
    let v = structured(2, 16, 20, 12, false, 8);
    let old = ModelSet::for_version(Profile::Max, FormatVersion::V2);
    let new = ModelSet::for_profile(Profile::Max);
    assert_eq!(EncodeOptions::with_models(old.clone()).version, FormatVersion::V2);
    assert_eq!(EncodeOptions::with_models(new.clone()).version, FormatVersion::V3);
    for (given, version, used) in [(&old, FormatVersion::V3, &new), (&new, FormatVersion::V1, &old)] {
        let options = EncodeOptions { version, ..EncodeOptions::with_models(given.clone()) };
        let h = inspect(&encode(&v, &options).unwrap()).unwrap();
        assert_eq!((h.version, h.model_2d, h.model_3d), (version.as_u16(), used.two_d.id(), used.three_d.id()));
    }
    let own = EncodeOptions { version: FormatVersion::V2, ..EncodeOptions::with_models(models().clone()) };
    assert!(matches!(encode(&v, &own), Err(Error::Model(_))));
    let mixed = ModelSet { two_d: old.two_d, three_d: new.three_d };
    assert!(matches!(encode(&v, &EncodeOptions::with_models(mixed)), Err(Error::Model(_))));
}

#[test]
fn tmz2_corruption_is_detected() {
    let v = structured(3, 24, 32, 12, true, 42);
    let empty: Vec<Model> = Vec::new();
    let bytes =
        encode(&v, &EncodeOptions { slab: 2, stripe: 16, ..EncodeOptions::with_profile(Profile::Turbo) }).unwrap();
    let opts = DecodeOptions::with_registry(&empty);
    for i in (0..bytes.len()).step_by(11) {
        let mut b = bytes.clone();
        b[i] ^= 0x3C;
        assert!(decode(&b, &opts).is_err(), "TMZ2 corruption at {i} not detected");
    }
}
