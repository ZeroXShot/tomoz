//! Tomoz for WebAssembly hosts, through a small C ABI.
//!
//! No bindings generator is needed: the host allocates input buffers with
//! [`tomoz_alloc`], calls a function, reads the result buffer (whose length
//! [`tomoz_result_len`] returns) and frees it with [`tomoz_free`]. On error
//! a function returns null and [`tomoz_error`] gives the message.
//!
//! `js/tomoz.mjs` wraps this ABI for browsers and Node.js. The decoder runs
//! the same integer arithmetic as on every other platform (with the
//! WebAssembly SIMD kernel when the module is built with `+simd128`), so a
//! volume decodes to the same samples everywhere.

#![allow(unsafe_code)] // The C ABI exchanges raw pointers with the host.

use std::cell::RefCell;
use std::fmt::Write as _;

use tomoz_codec::{
    ColorTransform, DecodeOptions, EncodeOptions, FormatVersion, Model, ModelSet, Predictor, Profile, Volume,
};
use tomoz_dicom::{DatasetEncoding, PixelLayout};

thread_local! {
    static RESULT_LEN: RefCell<usize> = const { RefCell::new(0) };
    static ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static REGISTRY: Vec<Model> = ModelSet::builtin_registry();
}

/// Largest volume decoded in WebAssembly: 128 million samples (256 MiB as
/// 16-bit samples), keeping allocations well inside a 32-bit WebAssembly
/// address space.
const MAX_WASM_SAMPLES: u64 = 1 << 27;

/// Hands a byte buffer to the host; it must be released with [`tomoz_free`].
fn give(v: Vec<u8>) -> *mut u8 {
    let boxed: Box<[u8]> = v.into_boxed_slice();
    RESULT_LEN.with(|l| *l.borrow_mut() = boxed.len());
    Box::into_raw(boxed).cast::<u8>()
}

fn fail(message: impl std::fmt::Display) -> *mut u8 {
    ERROR.with(|e| *e.borrow_mut() = message.to_string().into_bytes());
    RESULT_LEN.with(|l| *l.borrow_mut() = 0);
    std::ptr::null_mut()
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(v: Option<&str>) -> String {
    match v {
        Some(s) => json_string(s),
        None => "null".to_owned(),
    }
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x}"),
        _ => "null".to_owned(),
    }
}

/// Allocates `len` bytes for the host to fill.
#[unsafe(no_mangle)]
pub extern "C" fn tomoz_alloc(len: usize) -> *mut u8 {
    let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
    Box::into_raw(boxed).cast::<u8>()
}

/// Frees a buffer from [`tomoz_alloc`] or a result.
///
/// # Safety
///
/// `ptr` must come from [`tomoz_alloc`] (with the same `len`) or be a result
/// whose length was `len`, and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomoz_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        // SAFETY: guaranteed by the caller; `tomoz_alloc` and `give` both hand
        // out a `Box<[u8]>` whose exact allocation length is `len`.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) });
    }
}

/// Length of the last result.
#[unsafe(no_mangle)]
pub extern "C" fn tomoz_result_len() -> usize {
    RESULT_LEN.with(|l| *l.borrow())
}

/// The last error message (UTF-8), valid until the next call; its length is
/// returned by [`tomoz_error_len`].
#[unsafe(no_mangle)]
pub extern "C" fn tomoz_error() -> *const u8 {
    ERROR.with(|e| e.borrow().as_ptr())
}

/// Length of the last error message.
#[unsafe(no_mangle)]
pub extern "C" fn tomoz_error_len() -> usize {
    ERROR.with(|e| e.borrow().len())
}

/// # Safety
///
/// `ptr` must point to `len` readable bytes (or `len` must be zero).
unsafe fn input<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn append_samples(out: &mut Vec<u8>, v: &Volume) {
    if let Some(s) = v.as_i16() {
        for &x in s {
            out.extend_from_slice(&x.to_le_bytes());
        }
    } else if let Some(s) = v.as_u16() {
        for &x in s {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
}

/// Serialises a decoded grayscale volume: depth, height, width, bits, signed
/// (u32 LE each, 20 bytes), then the samples as 16-bit little-endian integers.
pub fn volume_bytes(v: &Volume) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + v.raw_bytes());
    for x in [v.depth() as u32, v.height() as u32, v.width() as u32, u32::from(v.bits()), u32::from(v.signed())] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    append_samples(&mut out, v);
    out
}

/// Serialises a decoded grayscale or RGB volume: depth, height, width, bits,
/// signed, channels (u32 LE each, 24 bytes), then the samples as 16-bit
/// little-endian integers (`depth × height × width × channels`).
pub fn volume_bytes_ex(v: &Volume) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + v.raw_bytes());
    for x in [
        v.depth() as u32,
        v.height() as u32,
        v.width() as u32,
        u32::from(v.bits()),
        u32::from(v.signed()),
        v.channels() as u32,
    ] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    append_samples(&mut out, v);
    out
}

fn decode_internal(data: &[u8], z0: u32, z1: u32) -> Result<Volume, tomoz_codec::Error> {
    REGISTRY.with(|registry| {
        let mut options = DecodeOptions::with_registry(registry);
        options.max_samples = MAX_WASM_SAMPLES;
        if z1 == 0 {
            tomoz_codec::decode(data, &options)
        } else {
            tomoz_codec::decode_slices(data, &options, z0 as usize..z1 as usize)
        }
    })
}

/// Decodes slices `z0..z1` of a grayscale container (all slices when `z1 == 0`).
/// The result is laid out as described by [`volume_bytes`].
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomoz_decode(ptr: *const u8, len: usize, z0: u32, z1: u32) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    let data = unsafe { input(ptr, len) };
    match decode_internal(data, z0, z1) {
        Ok(v) if v.is_rgb() => fail("RGB container requires tomoz_decode_ex"),
        Ok(v) => give(volume_bytes(&v)),
        Err(e) => fail(e),
    }
}

/// Decodes slices `z0..z1` of a grayscale or RGB container (all slices when
/// `z1 == 0`). The result is laid out as described by [`volume_bytes_ex`].
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomoz_decode_ex(ptr: *const u8, len: usize, z0: u32, z1: u32) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    let data = unsafe { input(ptr, len) };
    match decode_internal(data, z0, z1) {
        Ok(v) => give(volume_bytes_ex(&v)),
        Err(e) => fail(e),
    }
}

/// The header of a container as JSON.
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomoz_info(ptr: *const u8, len: usize) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    let data = unsafe { input(ptr, len) };
    match tomoz_codec::inspect(data) {
        Ok(h) => {
            let sha: String = h.sha256.iter().map(|b| format!("{b:02x}")).collect();
            let predictor = match h.predictor {
                Predictor::Neural => "neural",
                Predictor::Turbo => "turbo",
            };
            let color = match h.color_transform {
                ColorTransform::None => "none",
                ColorTransform::YCoCgR => "ycocgr",
            };
            give(
                format!(
                    "{{\"version\":{},\"depth\":{},\"height\":{},\"width\":{},\"bits\":{},\"signed\":{},\"channels\":{},\"predictor\":\"{}\",\"colorTransform\":\"{}\",\"slab\":{},\"stripe\":{},\"tiles\":{},\"packed\":{},\"metadataBytes\":{},\"sha256\":\"{sha}\",\"model2d\":{},\"model3d\":{}}}",
                    h.version,
                    h.depth,
                    h.height,
                    h.width,
                    h.bits,
                    h.signed,
                    h.channels,
                    predictor,
                    color,
                    h.slab,
                    h.stripe,
                    h.tile_count(),
                    h.packed(),
                    h.metadata.len(),
                    json_string(&h.model_2d.to_string()),
                    json_string(&h.model_3d.to_string()),
                )
                .into_bytes(),
            )
        }
        Err(e) => fail(e),
    }
}

/// Encodes a volume of 16-bit little-endian samples (`depth × height ×
/// width` of them, two's complement when `signed`) with the default balanced
/// profile into tiles of `slab` slices × `stripe` rows (0: the defaults,
/// 32 × 512); `packing` (0 or 1) allows histogram packing.
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tomoz_encode(
    ptr: *const u8,
    len: usize,
    depth: u32,
    height: u32,
    width: u32,
    bits: u32,
    signed: u32,
    slab: u32,
    stripe: u32,
    packing: u32,
) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    unsafe { tomoz_encode_with_profile(ptr, len, depth, height, width, bits, signed, slab, stripe, packing, 0) }
}

/// Like [`tomoz_encode`], selecting a built-in predictor profile
/// (`0` = balanced, `1` = fast, `2` = max, `3` = turbo).
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tomoz_encode_with_profile(
    ptr: *const u8,
    len: usize,
    depth: u32,
    height: u32,
    width: u32,
    bits: u32,
    signed: u32,
    slab: u32,
    stripe: u32,
    packing: u32,
    profile: u32,
) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        tomoz_encode_ex(
            ptr,
            len,
            depth,
            height,
            width,
            bits,
            signed,
            1,
            slab,
            stripe,
            packing,
            profile,
            0,
            std::ptr::null(),
            0,
        )
    }
}

/// Full encoder ABI supporting grayscale (`channels = 1`) and lossless RGB
/// (`channels = 3`, unsigned, `YCoCg-R` for `1..=15` bits), profiles
/// (`0` = balanced, `1` = fast, `2` = max, `3` = turbo), container version
/// (`0` = default `TMZ2`, `1` = legacy `TMZ1`, `2` = `TMZ2`), and optional
/// opaque `metadata`.
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes, and `meta_ptr` must point to
/// `meta_len` readable bytes (or `meta_len == 0`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tomoz_encode_ex(
    ptr: *const u8,
    len: usize,
    depth: u32,
    height: u32,
    width: u32,
    bits: u32,
    signed: u32,
    channels: u32,
    slab: u32,
    stripe: u32,
    packing: u32,
    profile: u32,
    version: u32,
    meta_ptr: *const u8,
    meta_len: usize,
) -> *mut u8 {
    let profile = match profile {
        0 => Profile::Balanced,
        1 => Profile::Fast,
        2 => Profile::Max,
        3 => Profile::Turbo,
        _ => return fail(format!("unknown profile code {profile} (expected 0=balanced, 1=fast, 2=max, 3=turbo)")),
    };
    let version = match version {
        0 => None,
        1 => Some(FormatVersion::V1),
        2 => Some(FormatVersion::V2),
        _ => return fail(format!("unknown container version {version} (expected 0=auto, 1=TMZ1, 2=TMZ2)")),
    };
    if channels != 1 && channels != 3 {
        return fail(format!("unsupported channel count {channels} (expected 1 or 3)"));
    }
    if channels == 3 && signed != 0 {
        return fail("RGB volumes must be unsigned");
    }
    // SAFETY: guaranteed by the caller.
    let data = unsafe { input(ptr, len) };
    // SAFETY: guaranteed by the caller.
    let metadata = unsafe { input(meta_ptr, meta_len) };
    if data.len() % 2 != 0 {
        return fail("odd number of bytes for 16-bit samples");
    }
    let bits = bits.min(255) as u8;
    let volume = if channels == 3 {
        let samples: Vec<u16> = data.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
        match Volume::from_u16_rgb(depth as usize, height as usize, width as usize, bits, samples) {
            Ok(v) => v,
            Err(e) => return fail(e),
        }
    } else if signed != 0 {
        let samples: Vec<i16> = data.as_chunks::<2>().0.iter().map(|&c| i16::from_le_bytes(c)).collect();
        match Volume::from_i16_vec(depth as usize, height as usize, width as usize, bits, samples) {
            Ok(v) => v,
            Err(e) => return fail(e),
        }
    } else {
        let samples: Vec<u16> = data.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
        match Volume::from_u16_vec(depth as usize, height as usize, width as usize, bits, samples) {
            Ok(v) => v,
            Err(e) => return fail(e),
        }
    };
    let (Ok(slab), Ok(stripe)) = (u16::try_from(slab), u16::try_from(stripe)) else {
        return fail("slab and stripe must be below 65536");
    };
    let defaults = EncodeOptions::with_profile(profile);
    let resolved_version = version.unwrap_or(if channels == 3 { FormatVersion::V2 } else { defaults.version });
    let options = EncodeOptions {
        slab: if slab == 0 { defaults.slab } else { slab },
        stripe: if stripe == 0 { defaults.stripe } else { stripe },
        packing: packing != 0,
        version: resolved_version,
        ..defaults
    };
    match tomoz_codec::encode_with_metadata(&volume, metadata, &options) {
        Ok(b) => give(b),
        Err(e) => fail(e),
    }
}

fn slice_position(a: &tomoz_dicom::Attributes) -> Option<f64> {
    let p = a.image_position?;
    if let Some(o) = a.image_orientation {
        let nx = o[1] * o[5] - o[2] * o[4];
        let ny = o[2] * o[3] - o[0] * o[5];
        let nz = o[0] * o[4] - o[1] * o[3];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-6 {
            return Some((p[0] * nx + p[1] * ny + p[2] * nz) / len);
        }
    }
    Some(p[2])
}

/// Parses a single DICOM Part 10 file (uncompressed native grayscale or RGB)
/// and returns `[json_len: u32 LE][json_meta][16-bit LE samples]`.
///
/// For RGB images (`PlanarConfiguration` 0 or 1), samples are returned in
/// pixel-interleaved `[R, G, B, ...]` order.
///
/// # Safety
///
/// `ptr` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tomoz_parse_dicom(ptr: *const u8, len: usize) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    let data = unsafe { input(ptr, len) };
    let parsed = match tomoz_dicom::parse(data) {
        Ok(p) => p,
        Err(e) => return fail(format!("DICOM parse error: {e}")),
    };
    if parsed.encoding == DatasetEncoding::Deflated {
        return fail("deflated DICOM transfer syntax is not supported in the browser viewer");
    }
    let span = match parsed.pixel {
        Some(s) if !s.encapsulated => s,
        Some(_) => {
            let ts = parsed.attributes.transfer_syntax_uid.as_deref().unwrap_or("unknown");
            return fail(format!(
                "compressed/encapsulated DICOM pixel data (transfer syntax {ts}) is not supported directly in the browser; decompress to native DICOM first or archive with the Tomoz CLI"
            ));
        }
        None => return fail("DICOM file contains no Pixel Data element"),
    };
    let layout = match PixelLayout::from_attributes(&parsed.attributes, parsed.encoding) {
        Ok(l) => l,
        Err(e) => return fail(format!("unsupported DICOM pixel layout: {e}")),
    };
    if layout.samples() as u64 > MAX_WASM_SAMPLES {
        return fail("DICOM image exceeds WebAssembly sample limit");
    }
    let samples = match layout.extract(&data[span.value_start..span.value_end]) {
        Ok(s) => s,
        Err(e) => return fail(format!("DICOM pixel extraction failed: {e}")),
    };
    let a = &parsed.attributes;
    let spacing = match a.pixel_spacing {
        Some([r, c]) if r.is_finite() && c.is_finite() => format!("[{r},{c}]"),
        _ => "null".to_owned(),
    };
    let instance_num = match a.instance_number {
        Some(n) => format!("{n}"),
        None => "null".to_owned(),
    };
    let meta_json = format!(
        "{{\"rows\":{},\"columns\":{},\"frames\":{},\"bitsStored\":{},\"bitsAllocated\":{},\"signed\":{},\"samplesPerPixel\":{},\"planarConfiguration\":{},\"photometric\":{},\"modality\":{},\"seriesUid\":{},\"instanceNumber\":{},\"slicePosition\":{},\"rescaleSlope\":{},\"rescaleIntercept\":{},\"pixelSpacing\":{},\"sliceThickness\":{},\"transferSyntax\":{}}}",
        layout.rows,
        layout.columns,
        layout.frames,
        layout.bits_stored,
        layout.bits_allocated,
        layout.signed,
        layout.samples_per_pixel,
        layout.planar_configuration,
        json_opt_str(a.photometric_interpretation.as_deref()),
        json_opt_str(a.modality.as_deref()),
        json_opt_str(a.series_instance_uid.as_deref()),
        instance_num,
        json_opt_f64(slice_position(a)),
        json_opt_f64(a.rescale_slope),
        json_opt_f64(a.rescale_intercept),
        spacing,
        json_opt_f64(a.slice_thickness),
        json_opt_str(a.transfer_syntax_uid.as_deref()),
    );
    let json_bytes = meta_json.as_bytes();
    let mut out = Vec::with_capacity(4 + json_bytes.len() + samples.values.len() * 2);
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(json_bytes);
    if layout.signed {
        for &v in &samples.values {
            out.extend_from_slice(&(v as i16).to_le_bytes());
        }
    } else {
        for &v in &samples.values {
            out.extend_from_slice(&(v as u16).to_le_bytes());
        }
    }
    give(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dicom(rows: u16, cols: u16, spp: u16, planar: u16, pixels: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 128];
        out.extend_from_slice(b"DICM");
        let push_el = |buf: &mut Vec<u8>, group: u16, elem: u16, vr: &[u8; 2], val: &[u8]| {
            buf.extend_from_slice(&group.to_le_bytes());
            buf.extend_from_slice(&elem.to_le_bytes());
            buf.extend_from_slice(vr);
            let pad = val.len() % 2;
            let len = val.len() + pad;
            if matches!(vr, b"OB" | b"OW" | b"SQ" | b"UN" | b"UC" | b"UR" | b"UT") {
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&(len as u32).to_le_bytes());
            } else {
                buf.extend_from_slice(&(len as u16).to_le_bytes());
            }
            buf.extend_from_slice(val);
            if pad == 1 {
                buf.push(if matches!(vr, b"UI" | b"OB" | b"OW") { 0 } else { b' ' });
            }
        };
        let mut meta = Vec::new();
        push_el(&mut meta, 0x0002, 0x0010, b"UI", b"1.2.840.10008.1.2.1");
        push_el(&mut out, 0x0002, 0x0000, b"UL", &(meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta);

        push_el(&mut out, 0x0008, 0x0060, b"CS", if spp == 3 { b"SC" } else { b"CT" });
        push_el(&mut out, 0x0020, 0x000E, b"UI", b"1.2.3.4.5");
        push_el(&mut out, 0x0020, 0x0013, b"IS", b"7");
        push_el(&mut out, 0x0020, 0x0032, b"DS", b"0\\0\\12.5");
        push_el(&mut out, 0x0028, 0x0002, b"US", &spp.to_le_bytes());
        push_el(&mut out, 0x0028, 0x0004, b"CS", if spp == 3 { b"RGB" } else { b"MONOCHROME2" });
        if spp == 3 {
            push_el(&mut out, 0x0028, 0x0006, b"US", &planar.to_le_bytes());
        }
        push_el(&mut out, 0x0028, 0x0010, b"US", &rows.to_le_bytes());
        push_el(&mut out, 0x0028, 0x0011, b"US", &cols.to_le_bytes());
        let bits: u16 = if spp == 3 { 8 } else { 16 };
        push_el(&mut out, 0x0028, 0x0100, b"US", &bits.to_le_bytes());
        push_el(&mut out, 0x0028, 0x0101, b"US", &bits.to_le_bytes());
        push_el(&mut out, 0x0028, 0x0102, b"US", &(bits - 1).to_le_bytes());
        push_el(&mut out, 0x0028, 0x0103, b"US", &0u16.to_le_bytes());
        push_el(&mut out, 0x7FE0, 0x0010, if bits == 8 { b"OB" } else { b"OW" }, pixels);
        out
    }

    #[test]
    fn abi_roundtrip() {
        let samples: Vec<u8> =
            (0..2 * 8 * 8).flat_map(|i: i32| ((i * 37) % 1000 - 500).to_le_bytes()[..2].to_vec()).collect();
        // SAFETY: valid buffers throughout.
        unsafe {
            let enc = tomoz_encode(samples.as_ptr(), samples.len(), 2, 8, 8, 16, 1, 0, 0, 1);
            assert!(!enc.is_null());
            let enc_len = tomoz_result_len();
            let dec = tomoz_decode(enc, enc_len, 0, 0);
            assert!(!dec.is_null());
            let dec_len = tomoz_result_len();
            let out = std::slice::from_raw_parts(dec, dec_len);
            assert_eq!(&out[20..], &samples[..]);
            assert_eq!(&out[..4], &2u32.to_le_bytes());
            let one = tomoz_decode(enc, enc_len, 1, 2);
            let one_len = tomoz_result_len();
            assert_eq!(&std::slice::from_raw_parts(one, one_len)[20..], &samples[128..]);
            tomoz_free(one, one_len);
            tomoz_free(dec, dec_len);
            tomoz_free(enc, enc_len);
            for code in [0u32, 1, 2, 3] {
                let p_enc = tomoz_encode_with_profile(samples.as_ptr(), samples.len(), 2, 8, 8, 16, 1, 0, 0, 1, code);
                assert!(!p_enc.is_null());
                let p_enc_len = tomoz_result_len();
                let p_dec = tomoz_decode_ex(p_enc, p_enc_len, 0, 0);
                assert!(!p_dec.is_null());
                let p_dec_len = tomoz_result_len();
                let slice = std::slice::from_raw_parts(p_dec, p_dec_len);
                assert_eq!(u32::from_le_bytes(slice[20..24].try_into().unwrap()), 1);
                assert_eq!(&slice[24..], &samples[..]);
                tomoz_free(p_dec, p_dec_len);
                tomoz_free(p_enc, p_enc_len);
            }
            let error = || {
                std::str::from_utf8(std::slice::from_raw_parts(tomoz_error(), tomoz_error_len())).unwrap().to_owned()
            };
            assert!(tomoz_encode_with_profile(samples.as_ptr(), samples.len(), 2, 8, 8, 16, 1, 0, 0, 1, 99).is_null());
            assert!(error().contains("unknown profile"), "{}", error());
            assert!(tomoz_decode(b"nope".as_ptr(), 4, 0, 0).is_null());
            assert!(error().contains("not a Tomoz"), "{}", error());
            assert!(tomoz_encode(samples.as_ptr(), 3, 1, 1, 1, 16, 0, 0, 0, 1).is_null());
            assert!(error().contains("odd number"), "{}", error());
        }
    }

    #[test]
    fn rgb_metadata_and_dicom_abi() {
        let rgb: Vec<u8> = (0..2 * 4 * 4 * 3).flat_map(|i| (((i * 23 + 5) % 256) as u16).to_le_bytes()).collect();
        let meta = b"nifti1\0\0dummy";
        // SAFETY: valid buffers throughout.
        unsafe {
            let enc =
                tomoz_encode_ex(rgb.as_ptr(), rgb.len(), 2, 4, 4, 8, 0, 3, 0, 0, 1, 3, 2, meta.as_ptr(), meta.len());
            assert!(!enc.is_null());
            let enc_len = tomoz_result_len();
            let info_ptr = tomoz_info(enc, enc_len);
            assert!(!info_ptr.is_null());
            let info_len = tomoz_result_len();
            let info_str = std::str::from_utf8(std::slice::from_raw_parts(info_ptr, info_len)).unwrap().to_owned();
            assert!(info_str.contains("\"version\":2"), "{info_str}");
            assert!(info_str.contains("\"channels\":3"), "{info_str}");
            assert!(info_str.contains("\"colorTransform\":\"ycocgr\""), "{info_str}");
            assert!(info_str.contains("\"predictor\":\"turbo\""), "{info_str}");
            assert!(info_str.contains("\"metadataBytes\":13"), "{info_str}");
            tomoz_free(info_ptr, info_len);

            assert!(tomoz_decode(enc, enc_len, 0, 0).is_null());
            let dec = tomoz_decode_ex(enc, enc_len, 0, 0);
            assert!(!dec.is_null());
            let dec_len = tomoz_result_len();
            let out = std::slice::from_raw_parts(dec, dec_len);
            assert_eq!(u32::from_le_bytes(out[20..24].try_into().unwrap()), 3);
            assert_eq!(&out[24..], &rgb[..]);
            tomoz_free(dec, dec_len);
            tomoz_free(enc, enc_len);

            // DICOM RGB planar parsing
            let px: Vec<u8> = (0..4 * 4 * 3).map(|i| ((i * 19 + 3) % 256) as u8).collect();
            let dcm = synthetic_dicom(4, 4, 3, 1, &px);
            let parsed = tomoz_parse_dicom(dcm.as_ptr(), dcm.len());
            assert!(!parsed.is_null());
            let parsed_len = tomoz_result_len();
            let buf = std::slice::from_raw_parts(parsed, parsed_len);
            let jlen = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
            let meta_s = std::str::from_utf8(&buf[4..4 + jlen]).unwrap();
            assert!(meta_s.contains("\"samplesPerPixel\":3"), "{meta_s}");
            assert!(meta_s.contains("\"slicePosition\":12.5"), "{meta_s}");
            assert_eq!(buf.len() - 4 - jlen, 4 * 4 * 3 * 2);
            tomoz_free(parsed, parsed_len);
        }
    }
}
