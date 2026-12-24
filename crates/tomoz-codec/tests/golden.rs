//! The codec reproduces the predictions of the Python reference
//! (`golden.py` and `tz2/golden.py` in `lab/src/tomoz_lab`) exactly.

#![allow(clippy::unwrap_used)] // Helpers of tests panic on unexpected errors.

use serde_json::Value;
use tomoz_codec::{
    DecodeOptions, EncodeOptions, FormatVersion, Model, ModelSet, Profile, Volume, decode, encode, trace_predictions,
    trace_tmz3,
};

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn numbers<T: TryFrom<i64, Error: std::fmt::Debug>>(list: &Value) -> Vec<T> {
    list.as_array().unwrap().iter().map(|v| T::try_from(v.as_i64().unwrap()).unwrap()).collect()
}

fn volume_of(case: &Value) -> Volume {
    let shape: Vec<usize> = numbers(&case["shape"]);
    let bits = case["bits"].as_u64().unwrap() as u8;
    Volume::new(shape[0], shape[1], shape[2], bits, false, numbers(&case["samples"])).unwrap()
}

/// Random networks embedded in the case, or the models of a built-in profile.
fn models_of(case: &Value, version: FormatVersion) -> ModelSet {
    match case["profile"].as_str() {
        Some(profile) => ModelSet::for_version(profile.parse::<Profile>().unwrap(), version),
        None => ModelSet {
            two_d: Model::from_bytes(&hex(case["model_2d"].as_str().unwrap())).unwrap(),
            three_d: Model::from_bytes(&hex(case["model_3d"].as_str().unwrap())).unwrap(),
        },
    }
}

fn check_profiles(doc: &Value) {
    let profiles: Vec<&str> = doc["cases"].as_array().unwrap().iter().filter_map(|c| c["profile"].as_str()).collect();
    assert_eq!(profiles, ["fast", "balanced", "max"], "golden vectors cover every built-in profile");
}

#[test]
fn tmz3_predictions_match_the_reference() {
    let doc: Value = serde_json::from_str(include_str!("golden/tz2.json")).unwrap();
    for (n, case) in doc["cases"].as_array().unwrap().iter().enumerate() {
        let volume = volume_of(case);
        let models = models_of(case, FormatVersion::V3);
        let points: Vec<Vec<i8>> = case["points"].as_array().unwrap().iter().map(numbers).collect();
        let got = trace_tmz3(&volume, &models, [&points[0], &points[1]]).unwrap();
        let want: Vec<Vec<i32>> = case["traces"].as_array().unwrap().iter().map(numbers).collect();
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            let (y, x) = (i / volume.width(), i % volume.width());
            let (z, y) = (y / volume.height(), y % volume.height());
            assert_eq!(got[..], want[..], "case {n}, sample (z, y, x) = ({z}, {y}, {x})");
        }
        let bytes = encode(&volume, &EncodeOptions::with_models(models.clone())).unwrap();
        assert_eq!(decode(&bytes, &DecodeOptions::with_registry(&models)).unwrap(), volume);
    }
    check_profiles(&doc);
}

#[test]
fn predictions_match_the_reference() {
    let doc: Value = serde_json::from_str(include_str!("golden/predictions.json")).unwrap();
    for (n, case) in doc["cases"].as_array().unwrap().iter().enumerate() {
        let volume = volume_of(case);
        let models = models_of(case, FormatVersion::V2);
        let options =
            EncodeOptions { slab: 255, stripe: 4096, packing: false, ..EncodeOptions::with_models(models.clone()) };
        let got = trace_predictions(&volume, &options);
        let want = case["predictions"].as_array().unwrap();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            let w: Vec<i64> = w.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let expected = if w[3] == 1 { None } else { Some((w[4], w[5])) };
            assert_eq!(*g, expected, "case {n}, sample (z, y, x) = ({}, {}, {})", w[0], w[1], w[2]);
        }
        // And the volume survives a round trip with these models.
        let bytes = encode(&volume, &options).unwrap();
        assert_eq!(decode(&bytes, &DecodeOptions::with_registry(&models)).unwrap(), volume);
    }
    check_profiles(&doc);
}
