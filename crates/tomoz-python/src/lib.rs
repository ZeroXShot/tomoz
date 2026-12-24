//! Python bindings: `tomoz._tomoz`.
//!
//! Coding releases the GIL, so several threads can encode or decode at once.

#![allow(unsafe_code)] // PyO3's generated module glue.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use tomoz_codec::{DecodeOptions, EncodeOptions, FormatVersion, Model, ModelKind, ModelSet, Profile, Volume};

/// A pair of predictor models (2-D and 3-D).
#[pyclass(name = "Models", module = "tomoz", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PyModels {
    set: ModelSet,
}

#[pymethods]
impl PyModels {
    /// Loads models from model files (`TZM1` or `TZM2`) given as bytes.
    #[new]
    fn new(model_2d: &[u8], model_3d: &[u8]) -> PyResult<Self> {
        let two_d = Model::from_bytes(model_2d).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let three_d = Model::from_bytes(model_3d).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if two_d.kind() != ModelKind::TwoD {
            return Err(PyValueError::new_err("first argument must be a 2-D model"));
        }
        if three_d.kind() != ModelKind::ThreeD {
            return Err(PyValueError::new_err("second argument must be a 3-D model"));
        }
        Ok(Self { set: ModelSet { two_d, three_d } })
    }

    /// Identifiers of the 2-D and 3-D models.
    #[getter]
    fn ids(&self) -> (String, String) {
        (self.set.two_d.id().to_string(), self.set.three_d.id().to_string())
    }

    fn __repr__(&self) -> String {
        format!("Models(2d={}, 3d={})", self.set.two_d.name(), self.set.three_d.name())
    }
}

fn parse_profile(profile: &str) -> PyResult<Profile> {
    profile.parse().map_err(codec_err)
}

fn encode_options(
    profile: &str,
    m: Option<&PyModels>,
    slab: u16,
    stripe: u16,
    packing: bool,
    threads: Option<usize>,
    version: Option<u16>,
) -> PyResult<EncodeOptions> {
    let mut opts = if let Some(m) = m {
        EncodeOptions::with_models(m.set.clone())
    } else {
        EncodeOptions::with_profile(parse_profile(profile)?)
    };
    opts.slab = slab;
    opts.stripe = stripe;
    opts.packing = packing;
    opts.threads = threads;
    if let Some(v) = version {
        opts.version = match v {
            1 => FormatVersion::V1,
            2 => FormatVersion::V2,
            3 => FormatVersion::V3,
            _ => return Err(PyValueError::new_err(format!("unsupported container version {v} (expected 1, 2 or 3)"))),
        };
    }
    Ok(opts)
}

fn registry(m: Option<&PyModels>) -> Vec<Model> {
    let mut out = ModelSet::builtin_registry();
    if let Some(m) = m {
        out.push(m.set.two_d.clone());
        out.push(m.set.three_d.clone());
    }
    out
}

#[allow(clippy::needless_pass_by_value)] // Used with `map_err`.
fn codec_err(e: tomoz_codec::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Converts a 2-D/3-D grayscale or 3-D/4-D RGB integer array directly to 16-bit [`Volume`] storage.
fn to_volume(array: &Bound<'_, PyAny>, bits: Option<u8>, rgb: bool) -> PyResult<Volume> {
    let shape = |a: &[usize]| -> PyResult<(usize, usize, usize, bool)> {
        match *a {
            [h, w] if !rgb => Ok((1, h, w, false)),
            [h, w, 3] if rgb => Ok((1, h, w, true)),
            [z, h, w] if !rgb => Ok((z, h, w, false)),
            [z, h, w, 3] => Ok((z, h, w, true)),
            _ if rgb => Err(PyValueError::new_err(
                "expected an RGB array of shape (rows, columns, 3) or (slices, rows, columns, 3)",
            )),
            _ => Err(PyValueError::new_err(
                "expected a 2-D (rows, columns), 3-D (slices, rows, columns) or 4-D RGB (slices, rows, columns, 3) array",
            )),
        }
    };
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, u8>>() {
        let (d, h, w, is_rgb) = shape(a.shape())?;
        let samples: Vec<u16> = a.as_array().iter().map(|&v| u16::from(v)).collect();
        return if is_rgb {
            Volume::from_u16_rgb(d, h, w, bits.unwrap_or(8), samples)
        } else {
            Volume::from_u16_vec(d, h, w, bits.unwrap_or(8), samples)
        }
        .map_err(codec_err);
    }
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, i8>>() {
        let (d, h, w, is_rgb) = shape(a.shape())?;
        if is_rgb {
            return Err(PyTypeError::new_err("RGB volumes must be unsigned (uint8 or uint16)"));
        }
        let samples: Vec<i16> = a.as_array().iter().map(|&v| i16::from(v)).collect();
        return Volume::from_i16_vec(d, h, w, bits.unwrap_or(8), samples).map_err(codec_err);
    }
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, u16>>() {
        let (d, h, w, is_rgb) = shape(a.shape())?;
        let samples: Vec<u16> = a.as_array().iter().copied().collect();
        return if is_rgb {
            Volume::from_u16_rgb(d, h, w, bits.unwrap_or(16), samples)
        } else {
            Volume::from_u16_vec(d, h, w, bits.unwrap_or(16), samples)
        }
        .map_err(codec_err);
    }
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, i16>>() {
        let (d, h, w, is_rgb) = shape(a.shape())?;
        if is_rgb {
            return Err(PyTypeError::new_err("RGB volumes must be unsigned (uint8 or uint16)"));
        }
        let samples: Vec<i16> = a.as_array().iter().copied().collect();
        return Volume::from_i16_vec(d, h, w, bits.unwrap_or(16), samples).map_err(codec_err);
    }
    Err(PyTypeError::new_err("expected a NumPy array of uint8, int8, uint16 or int16"))
}

fn to_array<'py>(py: Python<'py>, v: Volume) -> PyResult<Bound<'py, PyAny>> {
    if v.is_rgb() {
        let shape = [v.depth(), v.height(), v.width(), 3];
        return if v.bits() <= 8 {
            let data: Vec<u8> = v.as_u16().expect("unsigned").iter().map(|&s| s as u8).collect();
            Ok(PyArray1::<u8>::from_vec(py, data).reshape(shape)?.into_any())
        } else {
            let data = v.into_u16().expect("unsigned");
            Ok(PyArray1::<u16>::from_vec(py, data).reshape(shape)?.into_any())
        };
    }
    let shape = [v.depth(), v.height(), v.width()];
    match (v.bits() <= 8, v.signed()) {
        (true, false) => {
            let data: Vec<u8> = v.as_u16().expect("unsigned").iter().map(|&s| s as u8).collect();
            Ok(PyArray1::<u8>::from_vec(py, data).reshape(shape)?.into_any())
        }
        (true, true) => {
            let data: Vec<i8> = v.as_i16().expect("signed").iter().map(|&s| s as i8).collect();
            Ok(PyArray1::<i8>::from_vec(py, data).reshape(shape)?.into_any())
        }
        // Zero-copy move of decoded 16-bit buffers directly into NumPy.
        (false, false) => {
            let data = v.into_u16().expect("unsigned");
            Ok(PyArray1::<u16>::from_vec(py, data).reshape(shape)?.into_any())
        }
        (false, true) => {
            let data = v.into_i16().expect("signed");
            Ok(PyArray1::<i16>::from_vec(py, data).reshape(shape)?.into_any())
        }
    }
}

/// Compresses a volume (2-D/3-D grayscale or 4-D RGB `(Z, H, W, 3)` array,
/// or `(H, W, 3)` with `rgb=True`).
///
/// `bits` declares the significant bits (default: the width of the dtype);
/// `metadata` is stored verbatim in the container; `profile` selects a
/// built-in predictor (`"turbo"`, `"fast"`, `"balanced"` or `"max"`);
/// `version` selects an older container than the default (`3`, `TMZ3`): `2`
/// (`TMZ2`, what `"turbo"` always writes) or `1` (`TMZ1`, only for grayscale
/// volumes and not for `"turbo"`).
#[pyfunction]
#[pyo3(signature = (array, *, bits=None, slab=32, stripe=512, packing=true, metadata=None, profile="balanced", models=None, threads=None, version=None, rgb=false))]
#[allow(clippy::too_many_arguments)]
fn encode<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    bits: Option<u8>,
    slab: u16,
    stripe: u16,
    packing: bool,
    metadata: Option<&[u8]>,
    profile: &str,
    models: Option<&PyModels>,
    threads: Option<usize>,
    version: Option<u16>,
    rgb: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let volume = to_volume(array, bits, rgb)?;
    let options = encode_options(profile, models, slab, stripe, packing, threads, version)?;
    let metadata = metadata.unwrap_or_default().to_vec();
    let bytes = py.detach(|| tomoz_codec::encode_with_metadata(&volume, &metadata, &options)).map_err(codec_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Decompresses a volume; returns a (slices, rows, columns) array.
#[pyfunction]
#[pyo3(signature = (data, *, models=None, verify=true, max_samples=None, threads=None))]
fn decode<'py>(
    py: Python<'py>,
    data: &[u8],
    models: Option<&PyModels>,
    verify: bool,
    max_samples: Option<u64>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let reg = registry(models);
    let volume = py
        .detach(|| {
            let mut options = DecodeOptions::with_registry(&reg);
            options.verify_sha256 = verify;
            if let Some(max) = max_samples {
                options.max_samples = max;
            }
            options.threads = threads;
            tomoz_codec::decode(data, &options)
        })
        .map_err(codec_err)?;
    to_array(py, volume)
}

/// Decompresses slices `start..end` of a volume, decoding only the tiles that
/// hold them; returns a (end - start, rows, columns) array.
#[pyfunction]
#[pyo3(signature = (data, start, end, *, models=None, max_samples=None, threads=None))]
fn decode_slices<'py>(
    py: Python<'py>,
    data: &[u8],
    start: usize,
    end: usize,
    models: Option<&PyModels>,
    max_samples: Option<u64>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let reg = registry(models);
    let volume = py
        .detach(|| {
            let mut options = DecodeOptions::with_registry(&reg);
            if let Some(max) = max_samples {
                options.max_samples = max;
            }
            options.threads = threads;
            tomoz_codec::decode_slices(data, &options, start..end)
        })
        .map_err(codec_err)?;
    to_array(py, volume)
}

/// The header of a container as a dict.
#[pyfunction]
fn info<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let h = tomoz_codec::inspect(data).map_err(codec_err)?;
    let d = PyDict::new(py);
    d.set_item("version", h.version)?;
    if h.channels == 1 {
        d.set_item("shape", (h.depth, h.height, h.width))?;
    } else {
        d.set_item("shape", (h.depth, h.height, h.width, h.channels))?;
    }
    d.set_item("channels", h.channels)?;
    d.set_item("predictor", h.predictor.as_str())?;
    d.set_item("color_transform", h.color_transform.as_str())?;
    d.set_item("bits", h.bits)?;
    d.set_item("signed", h.signed)?;
    d.set_item("histogram_packing", h.packed())?;
    d.set_item("slab", h.slab)?;
    d.set_item("stripe", h.stripe)?;
    d.set_item("tiles", h.tile_count())?;
    d.set_item("model_2d", h.model_2d.to_string())?;
    d.set_item("model_3d", h.model_3d.to_string())?;
    d.set_item("sha256", h.sha256.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
    d.set_item("metadata", PyBytes::new(py, &h.metadata))?;
    let samples = u64::from(h.depth) * u64::from(h.height) * u64::from(h.width) * u64::from(h.channels);
    d.set_item("bits_per_sample", data.len() as f64 * 8.0 / samples as f64)?;
    Ok(d)
}

/// Packs DICOM files, given as (name, bytes) pairs, into a byte-exact
/// archive. Returns (archive bytes, report dict).
#[pyfunction]
#[pyo3(signature = (files, *, zstd_level=19, profile="balanced", models=None))]
#[allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
fn pack_dicom<'py>(
    py: Python<'py>,
    files: Vec<(String, Vec<u8>)>,
    zstd_level: i32,
    profile: &str,
    models: Option<&PyModels>,
) -> PyResult<Bound<'py, PyTuple>> {
    let codec = encode_options(profile, models, 32, 512, true, None, None)?;
    let options = tomoz_archive::PackOptions { zstd_level, ..tomoz_archive::PackOptions::new(codec) };
    let (bytes, report) = py
        .detach(|| {
            let refs: Vec<(String, &[u8])> = files.iter().map(|(n, b)| (n.clone(), b.as_slice())).collect();
            tomoz_archive::pack(&refs, &options)
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let r = PyDict::new(py);
    r.set_item("instances", report.instances)?;
    r.set_item("coded", report.coded)?;
    r.set_item("stacks", report.stacks)?;
    r.set_item("input_bytes", report.input_bytes)?;
    r.set_item("output_bytes", report.output_bytes)?;
    r.set_item("stack_bytes", report.stack_bytes)?;
    r.set_item("metadata_bytes", report.metadata_bytes)?;
    r.set_item("stored_bytes", report.stored_bytes)?;
    let stored = PyDict::new(py);
    for (reason, n) in &report.stored {
        stored.set_item(format!("{reason:?}"), n)?;
    }
    r.set_item("stored", stored)?;
    PyTuple::new(py, [PyBytes::new(py, &bytes).into_any(), r.into_any()])
}

/// Restores every file of an archive; returns a list of (name, bytes).
#[pyfunction]
#[pyo3(signature = (data, *, models=None, max_samples=None))]
fn unpack_dicom<'py>(
    py: Python<'py>,
    data: &[u8],
    models: Option<&PyModels>,
    max_samples: Option<u64>,
) -> PyResult<Bound<'py, PyList>> {
    let reg = registry(models);
    let (names, files) = py
        .detach(|| -> Result<_, tomoz_archive::Error> {
            let mut a = tomoz_archive::Archive::open(data)?;
            if let Some(max) = max_samples {
                a = a.with_max_samples(max);
            }
            let names: Vec<String> = a.instances().iter().map(|e| e.name.clone()).collect();
            Ok((names, a.restore_all(&reg)?))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let out = PyList::empty(py);
    for (n, f) in names.into_iter().zip(files) {
        out.append((n, PyBytes::new(py, &f)))?;
    }
    Ok(out)
}

/// Identifiers and names of the built-in models for `profile` (`"fast"`,
/// `"balanced"` or `"max"`).
#[pyfunction]
#[pyo3(signature = (profile="balanced"))]
fn builtin_models<'py>(py: Python<'py>, profile: &str) -> PyResult<Bound<'py, PyDict>> {
    let m = ModelSet::for_profile(parse_profile(profile)?);
    let d = PyDict::new(py);
    d.set_item("2d", (m.two_d.name(), m.two_d.id().to_string()))?;
    d.set_item("3d", (m.three_d.name(), m.three_d.id().to_string()))?;
    Ok(d)
}

#[pymodule]
fn _tomoz(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModels>()?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_slices, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(pack_dicom, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_dicom, m)?)?;
    m.add_function(wrap_pyfunction!(builtin_models, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
