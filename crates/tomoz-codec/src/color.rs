//! Reversible color transforms for lossless RGB medical imaging.
//!
//! Uses integer `YCoCg-R` lifting (Malvar & Sullivan 2003) for 1- to 15-bit
//! unsigned RGB volumes so that luminance (`Y`, unsigned `bits`-bit) and
//! chrominance (`Co`, `Cg`, signed `(bits + 1)`-bit) decorrelate cleanly while
//! fitting inside Tomoz's native 16-bit sample representation. Full 16-bit RGB
//! (`bits == 16`) uses direct planar `R/G/B` coding (`ColorTransform::None`) so
//! signed chrominance never overflows `i16`.

use crate::Error;

/// Color transform applied to 3-channel RGB containers (`TMZ2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorTransform {
    /// No inter-channel transform (grayscale, or direct 16-bit RGB planes).
    #[default]
    None,
    /// Exact reversible integer `YCoCg-R` lifting (1- to 15-bit unsigned RGB).
    YCoCgR,
}

impl ColorTransform {
    /// Wire code stored in `TMZ2` header byte 23 (bits 1..2).
    #[must_use]
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::YCoCgR => 1,
        }
    }

    /// Parses the wire code from `TMZ2` header byte 23.
    pub(crate) const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::YCoCgR),
            _ => None,
        }
    }

    /// Canonical lowercase name (`"none"`, `"ycocg-r"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::YCoCgR => "ycocg-r",
        }
    }
}

/// Forward reversible `YCoCg-R` on one RGB triplet (`0..=(1<<bits)-1`, `bits <= 15`).
#[inline(always)]
pub(crate) fn rgb_to_ycocgr_pixel(r: u16, g: u16, b: u16) -> (u16, i16, i16) {
    let r = i32::from(r);
    let g = i32::from(g);
    let b = i32::from(b);
    let co = r - b;
    let t = b + (co >> 1);
    let cg = g - t;
    let y = t + (cg >> 1);
    (y as u16, co as i16, cg as i16)
}

/// Inverse reversible `YCoCg-R` on one `(Y, Co, Cg)` triplet.
#[inline(always)]
pub(crate) fn ycocgr_to_rgb_pixel(y: u16, co: i16, cg: i16) -> (i32, i32, i32) {
    let y = i32::from(y);
    let co = i32::from(co);
    let cg = i32::from(cg);
    let t = y - (cg >> 1);
    let g = cg + t;
    let b = t - (co >> 1);
    let r = b + co;
    (r, g, b)
}

/// `(Y: u16, Co: i16, Cg: i16)` planes produced by [`rgb_to_ycocgr_planes`].
pub(crate) type YCoCgRPlanes = (Vec<u16>, Vec<i16>, Vec<i16>);

/// Splits interleaved RGB samples (`3 * n`) into `(Y: u16, Co: i16, Cg: i16)` planes.
pub(crate) fn rgb_to_ycocgr_planes(rgb: &[u16]) -> Result<YCoCgRPlanes, Error> {
    let n = rgb.len() / 3;
    let mut y_plane = Vec::new();
    let mut co_plane = Vec::new();
    let mut cg_plane = Vec::new();
    y_plane.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
    co_plane.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
    cg_plane.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
    for px in rgb.as_chunks::<3>().0 {
        let (y, co, cg) = rgb_to_ycocgr_pixel(px[0], px[1], px[2]);
        y_plane.push(y);
        co_plane.push(co);
        cg_plane.push(cg);
    }
    Ok((y_plane, co_plane, cg_plane))
}

/// Recombines `(Y, Co, Cg)` planes into interleaved RGB (`3 * n`), validating
/// every restored component fits in `0..=(1 << bits) - 1`.
pub(crate) fn ycocgr_planes_to_rgb(y: &[u16], co: &[i16], cg: &[i16], bits: u8) -> Result<Vec<u16>, Error> {
    let n = y.len();
    let total = n.checked_mul(3).ok_or(Error::TooLarge(usize::MAX))?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(total).map_err(|_| Error::TooLarge(total))?;
    let hi = (1i32 << u32::from(bits)) - 1;
    let mut in_range = true;
    for ((&yv, &cov), &cgv) in y.iter().zip(co).zip(cg) {
        let (r, g, b) = ycocgr_to_rgb_pixel(yv, cov, cgv);
        in_range &= (0..=hi).contains(&r) && (0..=hi).contains(&g) && (0..=hi).contains(&b);
        rgb.push(r as u16);
        rgb.push(g as u16);
        rgb.push(b as u16);
    }
    if !in_range {
        return Err(Error::Corrupt("YCoCg-R inverse produced channel outside the declared bit depth"));
    }
    Ok(rgb)
}

/// Splits interleaved RGB samples (`3 * n`) into three direct `u16` planes `(R, G, B)`.
pub(crate) fn rgb_to_direct_planes(rgb: &[u16]) -> Result<[Vec<u16>; 3], Error> {
    let n = rgb.len() / 3;
    let mut r = Vec::new();
    let mut g = Vec::new();
    let mut b = Vec::new();
    r.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
    g.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
    b.try_reserve_exact(n).map_err(|_| Error::TooLarge(n))?;
    for px in rgb.as_chunks::<3>().0 {
        r.push(px[0]);
        g.push(px[1]);
        b.push(px[2]);
    }
    Ok([r, g, b])
}

/// Interleaves three direct `u16` planes `(R, G, B)` back into RGB (`3 * n`).
pub(crate) fn direct_planes_to_rgb(r: &[u16], g: &[u16], b: &[u16]) -> Result<Vec<u16>, Error> {
    let n = r.len();
    let total = n.checked_mul(3).ok_or(Error::TooLarge(usize::MAX))?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(total).map_err(|_| Error::TooLarge(total))?;
    for ((&rv, &gv), &bv) in r.iter().zip(g).zip(b) {
        rgb.push(rv);
        rgb.push(gv);
        rgb.push(bv);
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycocgr_is_bit_exact_on_8bit_grid_and_15bit_extremes() {
        for r in (0..=255u16).step_by(7) {
            for g in (0..=255u16).step_by(7) {
                for b in (0..=255u16).step_by(7) {
                    let (y, co, cg) = rgb_to_ycocgr_pixel(r, g, b);
                    assert!(y <= 255);
                    assert!((-255..=255).contains(&co));
                    assert!((-255..=255).contains(&cg));
                    assert_eq!(ycocgr_to_rgb_pixel(y, co, cg), (i32::from(r), i32::from(g), i32::from(b)));
                }
            }
        }
        // 15-bit extremes (maximum range fitting signed i16 chroma).
        let max15 = (1u16 << 15) - 1;
        for &r in &[0, 1, 16383, 16384, max15 - 1, max15] {
            for &g in &[0, 1, 16383, 16384, max15 - 1, max15] {
                for &b in &[0, 1, 16383, 16384, max15 - 1, max15] {
                    let (y, co, cg) = rgb_to_ycocgr_pixel(r, g, b);
                    assert!(y <= max15);
                    assert_eq!(ycocgr_to_rgb_pixel(y, co, cg), (i32::from(r), i32::from(g), i32::from(b)));
                }
            }
        }
    }

    #[test]
    fn planes_roundtrip_and_reject_out_of_range() {
        let rgb = vec![0u16, 128, 255, 255, 0, 127, 42, 42, 42];
        let (y, co, cg) = rgb_to_ycocgr_planes(&rgb).unwrap();
        assert_eq!(ycocgr_planes_to_rgb(&y, &co, &cg, 8).unwrap(), rgb);
        // Out-of-range chroma restores R > 255 and is rejected cleanly.
        assert!(ycocgr_planes_to_rgb(&[255], &[255], &[0], 8).is_err());
    }
}
