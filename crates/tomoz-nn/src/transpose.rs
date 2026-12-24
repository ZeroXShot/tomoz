//! SIMD 16×16 byte matrix transpose for packing feature columns into
//! row-major [`crate::Network::forward`] input buffers.
#![allow(unsafe_code)]

/// Transposes a 16×16 byte block `src` and writes its 16 output rows into
/// `dst`, spaced by `dst_stride` bytes (`dst_stride >= 16`,
/// `dst.len() >= 15 * dst_stride + 16`).
///
/// # Panics
///
/// Panics if `dst_stride < 16` or `dst` is too short for 16 strided rows.
#[inline]
pub fn transpose_16x16_into(src: &[[i8; 16]; 16], dst: &mut [i8], dst_stride: usize) {
    assert!(dst_stride >= 16 && dst.len() >= 15 * dst_stride + 16, "transpose destination too short");
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::vld1q_s8;
        // SAFETY: Advanced SIMD is part of the AArch64 baseline; every row of
        // `src` has 16 bytes; bounds asserted above.
        unsafe { transpose_neon(&src.each_ref().map(|r| vld1q_s8(r.as_ptr())), dst.as_mut_ptr(), dst_stride) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is part of the x86-64 baseline; bounds asserted above.
        unsafe { transpose_sse2(src, dst.as_mut_ptr(), dst_stride) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::v128_load;
        // SAFETY: every row of `src` has 16 bytes; bounds asserted above.
        unsafe { transpose_wasm(&src.each_ref().map(|r| v128_load(r.as_ptr().cast())), dst.as_mut_ptr(), dst_stride) };
        return;
    }
    #[allow(unreachable_code)]
    transpose_scalar(src, dst, dst_stride);
}

#[allow(dead_code)]
fn transpose_scalar(src: &[[i8; 16]; 16], dst: &mut [i8], dst_stride: usize) {
    for i in 0..16 {
        let row = &mut dst[i * dst_stride..i * dst_stride + 16];
        for k in 0..16 {
            row[k] = src[k][i];
        }
    }
}

/// # Safety
///
/// `dst` must be valid for 16 rows of 16 bytes at stride `dst_stride`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn transpose_neon(r: &[core::arch::aarch64::int8x16_t; 16], dst: *mut i8, dst_stride: usize) {
    use core::arch::aarch64::*;
    // SAFETY: guaranteed by the caller.
    unsafe {
        // Pass 1: 2×2 byte transpose.
        let mut a = [r[0]; 16];
        for p in 0..8 {
            a[2 * p] = vtrn1q_s8(r[2 * p], r[2 * p + 1]);
            a[2 * p + 1] = vtrn2q_s8(r[2 * p], r[2 * p + 1]);
        }
        // Pass 2: 4×4 (16-bit lane) transpose.
        let mut b = [vreinterpretq_s16_s8(a[0]); 16];
        for q in 0..4 {
            for j in 0..2 {
                let x = vreinterpretq_s16_s8(a[4 * q + j]);
                let y = vreinterpretq_s16_s8(a[4 * q + j + 2]);
                b[4 * q + j] = vtrn1q_s16(x, y);
                b[4 * q + j + 2] = vtrn2q_s16(x, y);
            }
        }
        // Pass 3: 8×8 (32-bit lane) transpose.
        let mut c = [vreinterpretq_s32_s16(b[0]); 16];
        for h in 0..2 {
            for j in 0..4 {
                let x = vreinterpretq_s32_s16(b[8 * h + j]);
                let y = vreinterpretq_s32_s16(b[8 * h + j + 4]);
                c[8 * h + j] = vtrn1q_s32(x, y);
                c[8 * h + j + 4] = vtrn2q_s32(x, y);
            }
        }
        // Pass 4: 16×16 (64-bit lane) transpose and direct strided store.
        for j in 0..8 {
            let x = vreinterpretq_s64_s32(c[j]);
            let y = vreinterpretq_s64_s32(c[j + 8]);
            vst1q_s8(dst.add(j * dst_stride), vreinterpretq_s8_s64(vtrn1q_s64(x, y)));
            vst1q_s8(dst.add((j + 8) * dst_stride), vreinterpretq_s8_s64(vtrn2q_s64(x, y)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn transpose_sse2(src: &[[i8; 16]; 16], dst: *mut i8, dst_stride: usize) {
    use core::arch::x86_64::*;
    // SAFETY: `src` is 16×16 readable bytes; `dst` has 16 rows of 16 writable
    // bytes at stride `dst_stride`.
    unsafe {
        let r: [__m128i; 16] = core::array::from_fn(|i| _mm_loadu_si128(src[i].as_ptr().cast()));
        let mut a = [r[0]; 16];
        for p in 0..8 {
            a[2 * p] = _mm_unpacklo_epi8(r[2 * p], r[2 * p + 1]);
            a[2 * p + 1] = _mm_unpackhi_epi8(r[2 * p], r[2 * p + 1]);
        }
        let mut b = [a[0]; 16];
        for q in 0..4 {
            for j in 0..2 {
                b[4 * q + j] = _mm_unpacklo_epi16(a[4 * q + j], a[4 * q + j + 2]);
                b[4 * q + j + 2] = _mm_unpackhi_epi16(a[4 * q + j], a[4 * q + j + 2]);
            }
        }
        let mut c = [b[0]; 16];
        for h in 0..2 {
            for j in 0..4 {
                c[8 * h + j] = _mm_unpacklo_epi32(b[8 * h + j], b[8 * h + j + 4]);
                c[8 * h + j + 4] = _mm_unpackhi_epi32(b[8 * h + j], b[8 * h + j + 4]);
            }
        }
        // Unpack order places row pairs in 3-bit-reversed order.
        const ORDER: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
        for (pair_idx, &j) in ORDER.iter().enumerate() {
            let lo = _mm_unpacklo_epi64(c[j], c[j + 8]);
            let hi = _mm_unpackhi_epi64(c[j], c[j + 8]);
            _mm_storeu_si128(dst.add((2 * pair_idx) * dst_stride).cast(), lo);
            _mm_storeu_si128(dst.add((2 * pair_idx + 1) * dst_stride).cast(), hi);
        }
    }
}

/// # Safety
///
/// `dst` must be valid for 16 rows of 16 bytes at stride `dst_stride`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub(crate) unsafe fn transpose_wasm(r: &[core::arch::wasm32::v128; 16], dst: *mut i8, dst_stride: usize) {
    use core::arch::wasm32::*;
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut a = [r[0]; 16];
        for p in 0..8 {
            a[2 * p] =
                i8x16_shuffle::<0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30>(r[2 * p], r[2 * p + 1]);
            a[2 * p + 1] =
                i8x16_shuffle::<1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31>(r[2 * p], r[2 * p + 1]);
        }
        let mut b = [a[0]; 16];
        for q in 0..4 {
            for j in 0..2 {
                b[4 * q + j] = i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(a[4 * q + j], a[4 * q + j + 2]);
                b[4 * q + j + 2] = i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(a[4 * q + j], a[4 * q + j + 2]);
            }
        }
        let mut c = [b[0]; 16];
        for h in 0..2 {
            for j in 0..4 {
                c[8 * h + j] = i32x4_shuffle::<0, 4, 2, 6>(b[8 * h + j], b[8 * h + j + 4]);
                c[8 * h + j + 4] = i32x4_shuffle::<1, 5, 3, 7>(b[8 * h + j], b[8 * h + j + 4]);
            }
        }
        for j in 0..8 {
            v128_store(dst.add(j * dst_stride).cast(), i64x2_shuffle::<0, 2>(c[j], c[j + 8]));
            v128_store(dst.add((j + 8) * dst_stride).cast(), i64x2_shuffle::<1, 3>(c[j], c[j + 8]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_matches_scalar() {
        let mut src = [[0i8; 16]; 16];
        for (r, row) in src.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = ((r * 16 + c) as u8).wrapping_sub(128) as i8;
            }
        }
        for stride in [16usize, 32] {
            let mut got = vec![0i8; 16 * stride];
            let mut want = vec![0i8; 16 * stride];
            transpose_16x16_into(&src, &mut got, stride);
            transpose_scalar(&src, &mut want, stride);
            assert_eq!(got, want, "stride = {stride}");
        }
    }
}
