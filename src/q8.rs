// ============================================================================
// q8.rs — Pure-Rust AVX2 + FMA + F16C Q8_0 & Q4_0 Kernels, Batched Prefill,
//         and Lock-Free Physical-Core ThreadPool
//
// Matches shared/matmul.asm (INT8_1ROW_4BLK, Q4_GROUP, matmul_q8_0_batch_range)
// and shared/threads.asm. Zero external crate dependencies.
// ============================================================================

use std::fs;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle, Thread};

/// Software IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let fbits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(fbits)
}

/// One quantized weight matrix:
/// - `q4 == false` (Q8_0): rows of `[K int8][K/32 scales]` (fp16 or fp32 scales)
/// - `q4 == true`  (Q4_0): rows of `[K/2 packed nibbles][K/32 fp16 scales]`
///   where group `g` (32 bytes) holds weights `64g..64g+31` in low nibbles and
///   `64g+32..64g+63` in high nibbles, decoded as `(code - 8) * scale`.
#[derive(Clone, Copy, Debug)]
pub struct Q8Mat<'a> {
    data: &'a [u8],
    rows: usize,
    k: usize,
    row_stride: usize,
    fp16: bool,
    q4: bool,
}

impl<'a> Q8Mat<'a> {
    pub fn new(data: &'a [u8], rows: usize, k: usize, fp16: bool) -> Self {
        Self::new_with_q4(data, rows, k, fp16, false)
    }

    pub fn new_with_q4(data: &'a [u8], rows: usize, k: usize, fp16: bool, q4: bool) -> Self {
        let row_stride = if q4 {
            assert!(k % 64 == 0, "K must be a multiple of 64 for Q4_0");
            assert!(fp16, "Q4_0 requires fp16 scales");
            (k / 2) + (k / 32) * 2
        } else {
            assert!(k % 32 == 0, "K must be a multiple of 32 for Q8_0");
            let scale_bytes = if fp16 { 2 } else { 4 };
            k + (k / 32) * scale_bytes
        };
        let need = rows * row_stride;
        assert!(
            data.len() >= need,
            "Q8Mat data too short: {} < {}",
            data.len(),
            need
        );
        Self {
            data: &data[..need],
            rows,
            k,
            row_stride,
            fp16,
            q4,
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[inline]
    #[allow(dead_code)]
    pub fn k(&self) -> usize {
        self.k
    }
    #[inline]
    pub fn bytes(&self) -> usize {
        self.rows * self.row_stride
    }

    #[inline]
    fn row_raw(&self, r: usize) -> (&'a [u8], &'a [u8]) {
        let base = r * self.row_stride;
        let q_bytes = if self.q4 { self.k / 2 } else { self.k };
        (
            &self.data[base..base + q_bytes],
            &self.data[base + q_bytes..base + self.row_stride],
        )
    }

    #[inline]
    fn scale_at(&self, s: &[u8], b: usize) -> f32 {
        if self.fp16 {
            f16_to_f32(u16::from_le_bytes([s[b * 2], s[b * 2 + 1]]))
        } else {
            f32::from_le_bytes([s[b * 4], s[b * 4 + 1], s[b * 4 + 2], s[b * 4 + 3]])
        }
    }
}

pub fn dequant_row(w: &Q8Mat, row: usize, out: &mut [f32]) {
    let (qw, sw) = w.row_raw(row);
    assert!(out.len() >= w.k);
    if w.q4 {
        let groups = w.k / 64;
        for g in 0..groups {
            let s0 = w.scale_at(sw, g * 2);
            let s1 = w.scale_at(sw, g * 2 + 1);
            let p_base = g * 32;
            let o_base0 = g * 64;
            let o_base1 = o_base0 + 32;
            for j in 0..32 {
                let byte = qw[p_base + j];
                let c0 = ((byte & 0x0F) as i32) - 8;
                let c1 = ((byte >> 4) as i32) - 8;
                out[o_base0 + j] = (c0 as f32) * s0;
                out[o_base1 + j] = (c1 as f32) * s1;
            }
        }
    } else {
        let nb = w.k / 32;
        for b in 0..nb {
            let scale = w.scale_at(sw, b);
            let base = b * 32;
            for i in 0..32 {
                out[base + i] = (qw[base + i] as i8) as f32 * scale;
            }
        }
    }
}

#[inline]
fn round_ties_even(x: f32) -> f32 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        let f = x.floor();
        if (f as i64) & 1 == 0 {
            f
        } else {
            f + 1.0
        }
    } else {
        r
    }
}

const INV_127: f32 = 1.0 / 127.0;

/// Q8_0-quantize one activation vector, matching `quantize_x_q8_0` in `shared/matmul.asm`.
pub fn quantize_into(x: &[f32], q: &mut [i8], s: &mut [f32]) {
    assert_eq!(x.len() % 32, 0);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                quantize_into_avx2(x, q, s);
            }
            return;
        }
    }
    quantize_into_scalar(x, q, s);
}

fn quantize_into_scalar(x: &[f32], q: &mut [i8], s: &mut [f32]) {
    let nb = x.len() / 32;
    q[..x.len()].fill(0);
    for b in 0..nb {
        let block = &x[b * 32..b * 32 + 32];
        let amax = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 {
            s[b] = 0.0;
            continue;
        }
        let scale = amax * INV_127;
        let inv = 127.0 / amax;
        for i in 0..32 {
            let v = round_ties_even(block[i] * inv).clamp(-127.0, 127.0);
            q[b * 32 + i] = v as i8;
        }
        s[b] = scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_into_avx2(x: &[f32], q: &mut [i8], s: &mut [f32]) {
    use core::arch::x86_64::*;
    let nb = x.len() / 32;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let pack_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let min_i8 = _mm256_set1_epi8(-127);

    let x_ptr = x.as_ptr();
    let q_ptr = q.as_mut_ptr();
    let s_ptr = s.as_mut_ptr();

    for b in 0..nb {
        let xb = x_ptr.add(b * 32);
        let y0 = _mm256_loadu_ps(xb);
        let y1 = _mm256_loadu_ps(xb.add(8));
        let y2 = _mm256_loadu_ps(xb.add(16));
        let y3 = _mm256_loadu_ps(xb.add(24));

        let a0 = _mm256_and_ps(y0, abs_mask);
        let a1 = _mm256_and_ps(y1, abs_mask);
        let a2 = _mm256_and_ps(y2, abs_mask);
        let a3 = _mm256_and_ps(y3, abs_mask);
        let m01 = _mm256_max_ps(a0, a1);
        let m23 = _mm256_max_ps(a2, a3);
        let m = _mm256_max_ps(m01, m23);

        let hi = _mm256_extractf128_ps(m, 1);
        let lo = _mm256_castps256_ps128(m);
        let mut m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_permute_ps(m4, 0x0E));
        m4 = _mm_max_ss(m4, _mm_permute_ps(m4, 0x01));
        let max_abs = _mm_cvtss_f32(m4);

        let scale_x = max_abs * INV_127;
        *s_ptr.add(b) = scale_x;

        let inv_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        let v_inv = _mm256_set1_ps(inv_scale);

        let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(y0, v_inv));
        let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(y1, v_inv));
        let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(y2, v_inv));
        let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(y3, v_inv));

        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let mut p = _mm256_packs_epi16(p01, p23);
        p = _mm256_permutevar8x32_epi32(p, pack_perm);
        p = _mm256_max_epi8(p, min_i8);

        _mm256_storeu_si256(q_ptr.add(b * 32) as *mut __m256i, p);
    }
}

/// Exact AVX2 + FMA + F16C implementation of `ROWDOT_F16` / `ROWDOT_F32` (Q8_0).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_q8_avx2(w: &Q8Mat, r: usize, xq: &[i8], xs: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let base = r * w.row_stride;
    let w_ptr = w.data.as_ptr().add(base);
    let s_ptr = w_ptr.add(w.k);
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let k = w.k;
    let k_128 = k & !127;

    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut b_q = 0usize;
    let mut b_idx = 0usize;

    while b_q < k_128 {
        _mm_prefetch(s_ptr.add(b_q) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s_ptr.add(b_q + 64) as *const i8, _MM_HINT_T0);

        let scale_w4 = if w.fp16 {
            let raw64 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const i64);
            let h4 = _mm_cvtsi64_si128(raw64);
            _mm_cvtph_ps(h4)
        } else {
            _mm_loadu_ps(s_ptr.add(b_idx * 4) as *const f32)
        };
        let scale_x4 = _mm_loadu_ps(xs_ptr.add(b_idx));
        let sc4 = _mm_mul_ps(scale_w4, scale_x4);
        let ymm12 = _mm256_set_m128(sc4, sc4);

        let x0 = _mm256_loadu_si256(xq_ptr.add(b_q) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq_ptr.add(b_q + 32) as *const __m256i);
        let ax0 = _mm256_abs_epi8(x0);
        let ax1 = _mm256_abs_epi8(x1);
        let w0 = _mm256_loadu_si256(w_ptr.add(b_q) as *const __m256i);
        let w1 = _mm256_loadu_si256(w_ptr.add(b_q + 32) as *const __m256i);
        let sw0 = _mm256_sign_epi8(w0, x0);
        let sw1 = _mm256_sign_epi8(w1, x1);
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sw0), ones16);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sw1), ones16);
        let f0 = _mm256_cvtepi32_ps(p0);
        let f1 = _mm256_cvtepi32_ps(p1);
        let s0 = _mm256_permute_ps(ymm12, 0x00);
        let s1 = _mm256_permute_ps(ymm12, 0x55);
        acc0 = _mm256_fmadd_ps(f0, s0, acc0);
        acc1 = _mm256_fmadd_ps(f1, s1, acc1);

        let x2 = _mm256_loadu_si256(xq_ptr.add(b_q + 64) as *const __m256i);
        let x3 = _mm256_loadu_si256(xq_ptr.add(b_q + 96) as *const __m256i);
        let ax2 = _mm256_abs_epi8(x2);
        let ax3 = _mm256_abs_epi8(x3);
        let w2 = _mm256_loadu_si256(w_ptr.add(b_q + 64) as *const __m256i);
        let w3 = _mm256_loadu_si256(w_ptr.add(b_q + 96) as *const __m256i);
        let sw2 = _mm256_sign_epi8(w2, x2);
        let sw3 = _mm256_sign_epi8(w3, x3);
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, sw2), ones16);
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax3, sw3), ones16);
        let f2 = _mm256_cvtepi32_ps(p2);
        let f3 = _mm256_cvtepi32_ps(p3);
        let s2 = _mm256_permute_ps(ymm12, 0xAA);
        let s3 = _mm256_permute_ps(ymm12, 0xFF);
        acc2 = _mm256_fmadd_ps(f2, s2, acc2);
        acc3 = _mm256_fmadd_ps(f3, s3, acc3);

        b_q += 128;
        b_idx += 4;
    }

    while b_q < k {
        let x0 = _mm256_loadu_si256(xq_ptr.add(b_q) as *const __m256i);
        let ax0 = _mm256_abs_epi8(x0);
        let w0 = _mm256_loadu_si256(w_ptr.add(b_q) as *const __m256i);
        let sw0 = _mm256_sign_epi8(w0, x0);
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sw0), ones16);
        let f0 = _mm256_cvtepi32_ps(p0);
        let sw = if w.fp16 {
            let raw16 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const u16) as i32;
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(raw16)))
        } else {
            *(s_ptr.add(b_idx * 4) as *const f32)
        };
        let sc = _mm256_set1_ps(sw * *xs_ptr.add(b_idx));
        acc0 = _mm256_fmadd_ps(f0, sc, acc0);
        b_q += 32;
        b_idx += 1;
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let mut sum = _mm256_add_ps(sum01, sum23);
    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_hadd_ps(sum, sum);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    _mm_cvtss_f32(_mm_add_ss(lo, hi))
}

/// Exact AVX2 + FMA + F16C implementation of `Q4_GROUP` / `matmul_q4_0_range` from `shared/matmul.asm`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_q4_0_avx2(w: &Q8Mat, r: usize, xq: &[i8], xs: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let base = r * w.row_stride;
    let w_ptr = w.data.as_ptr().add(base);
    let s_ptr = w_ptr.add(w.k / 2);
    let xq_ptr = xq.as_ptr();
    let xs_ptr = xs.as_ptr();
    let k = w.k;
    let k_128 = k & !127;

    let mask0f = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut b_x = 0usize; // activation offset: 0, 128, ...
    let mut b_p = 0usize; // packed weight offset: 0, 64, ...
    let mut b_idx = 0usize; // block scale index: 0, 4, ...

    while b_x < k_128 {
        _mm_prefetch(s_ptr.add(b_p) as *const i8, _MM_HINT_T0);

        let raw64 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const i64);
        let scale_w4 = _mm_cvtph_ps(_mm_cvtsi64_si128(raw64));
        let scale_x4 = _mm_loadu_ps(xs_ptr.add(b_idx));
        let sc4 = _mm_mul_ps(scale_w4, scale_x4);
        let ymm12 = _mm256_set_m128(sc4, sc4);

        // Group 0 (32 packed bytes -> 64 weights: blocks 0 & 1)
        let pk0 = _mm256_loadu_si256(w_ptr.add(b_p) as *const __m256i);
        let w0 = _mm256_sub_epi8(_mm256_and_si256(pk0, mask0f), eight);
        let w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0f), eight);
        let x0 = _mm256_loadu_si256(xq_ptr.add(b_x) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq_ptr.add(b_x + 32) as *const __m256i);
        let ax0 = _mm256_abs_epi8(x0);
        let ax1 = _mm256_abs_epi8(x1);
        let sw0 = _mm256_sign_epi8(w0, x0);
        let sw1 = _mm256_sign_epi8(w1, x1);
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sw0), ones16);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sw1), ones16);
        let f0 = _mm256_cvtepi32_ps(p0);
        let f1 = _mm256_cvtepi32_ps(p1);
        let s0 = _mm256_permute_ps(ymm12, 0x00);
        let s1 = _mm256_permute_ps(ymm12, 0x55);
        acc0 = _mm256_fmadd_ps(f0, s0, acc0);
        acc1 = _mm256_fmadd_ps(f1, s1, acc1);

        // Group 1 (32 packed bytes -> 64 weights: blocks 2 & 3)
        let pk1 = _mm256_loadu_si256(w_ptr.add(b_p + 32) as *const __m256i);
        let w2 = _mm256_sub_epi8(_mm256_and_si256(pk1, mask0f), eight);
        let w3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0f), eight);
        let x2 = _mm256_loadu_si256(xq_ptr.add(b_x + 64) as *const __m256i);
        let x3 = _mm256_loadu_si256(xq_ptr.add(b_x + 96) as *const __m256i);
        let ax2 = _mm256_abs_epi8(x2);
        let ax3 = _mm256_abs_epi8(x3);
        let sw2 = _mm256_sign_epi8(w2, x2);
        let sw3 = _mm256_sign_epi8(w3, x3);
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax2, sw2), ones16);
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax3, sw3), ones16);
        let f2 = _mm256_cvtepi32_ps(p2);
        let f3 = _mm256_cvtepi32_ps(p3);
        let s2 = _mm256_permute_ps(ymm12, 0xAA);
        let s3 = _mm256_permute_ps(ymm12, 0xFF);
        acc2 = _mm256_fmadd_ps(f2, s2, acc2);
        acc3 = _mm256_fmadd_ps(f3, s3, acc3);

        b_x += 128;
        b_p += 64;
        b_idx += 4;
    }

    // Optional tail of 1 group (64 weights) if K % 128 == 64
    if b_x < k {
        let raw32 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const i32);
        let scale_w2 = _mm_cvtph_ps(_mm_cvtsi32_si128(raw32));
        let scale_x2 = _mm_loadu_ps(xs_ptr.add(b_idx));
        let sc2 = _mm_mul_ps(scale_w2, scale_x2);
        let ymm12 = _mm256_set_m128(sc2, sc2);

        let pk0 = _mm256_loadu_si256(w_ptr.add(b_p) as *const __m256i);
        let w0 = _mm256_sub_epi8(_mm256_and_si256(pk0, mask0f), eight);
        let w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0f), eight);
        let x0 = _mm256_loadu_si256(xq_ptr.add(b_x) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq_ptr.add(b_x + 32) as *const __m256i);
        let ax0 = _mm256_abs_epi8(x0);
        let ax1 = _mm256_abs_epi8(x1);
        let sw0 = _mm256_sign_epi8(w0, x0);
        let sw1 = _mm256_sign_epi8(w1, x1);
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, sw0), ones16);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, sw1), ones16);
        let f0 = _mm256_cvtepi32_ps(p0);
        let f1 = _mm256_cvtepi32_ps(p1);
        let s0 = _mm256_permute_ps(ymm12, 0x00);
        let s1 = _mm256_permute_ps(ymm12, 0x55);
        acc0 = _mm256_fmadd_ps(f0, s0, acc0);
        acc1 = _mm256_fmadd_ps(f1, s1, acc1);
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let mut sum = _mm256_add_ps(sum01, sum23);
    sum = _mm256_hadd_ps(sum, sum);
    sum = _mm256_hadd_ps(sum, sum);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    _mm_cvtss_f32(_mm_add_ss(lo, hi))
}

#[inline]
pub fn dot_row_scalar(w: &Q8Mat, r: usize, xq: &[i8], xs: &[f32]) -> f32 {
    let (qw, sw) = w.row_raw(r);
    let k = w.k;
    if w.q4 {
        let mut acc = 0.0f32;
        for g in 0..k / 64 {
            let s0 = w.scale_at(sw, g * 2) * xs[g * 2];
            let s1 = w.scale_at(sw, g * 2 + 1) * xs[g * 2 + 1];
            let p_base = g * 32;
            let x_base0 = g * 64;
            let x_base1 = x_base0 + 32;
            let mut d0 = 0i32;
            let mut d1 = 0i32;
            for j in 0..32 {
                let byte = qw[p_base + j];
                let c0 = ((byte & 0x0F) as i32) - 8;
                let c1 = ((byte >> 4) as i32) - 8;
                d0 += c0 * (xq[x_base0 + j] as i32);
                d1 += c1 * (xq[x_base1 + j] as i32);
            }
            acc = (d0 as f32).mul_add(s0, acc);
            acc = (d1 as f32).mul_add(s1, acc);
        }
        return acc;
    }

    if k % 128 != 0 {
        let mut acc = 0.0f32;
        for b in 0..k / 32 {
            let base = b * 32;
            let mut dot = 0i32;
            for i in 0..32 {
                dot += ((qw[base + i] as i8) as i32) * (xq[base + i] as i32);
            }
            let s = w.scale_at(sw, b) * xs[b];
            acc = (dot as f32).mul_add(s, acc);
        }
        return acc;
    }

    let mut acc = [[0.0f32; 8]; 4];
    let groups = k / 128;
    for g in 0..groups {
        for j in 0..4 {
            let b = g * 4 + j;
            let s = w.scale_at(sw, b) * xs[b];
            let base = b * 32;
            for lane in 0..8 {
                let o = base + lane * 4;
                let p = ((qw[o] as i8) as i32) * (xq[o] as i32)
                    + ((qw[o + 1] as i8) as i32) * (xq[o + 1] as i32)
                    + ((qw[o + 2] as i8) as i32) * (xq[o + 2] as i32)
                    + ((qw[o + 3] as i8) as i32) * (xq[o + 3] as i32);
                acc[j][lane] = (p as f32).mul_add(s, acc[j][lane]);
            }
        }
    }
    for lane in 0..8 {
        acc[0][lane] += acc[1][lane];
        acc[2][lane] += acc[3][lane];
        acc[0][lane] += acc[2][lane];
    }
    let lo = (acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3]);
    let hi = (acc[0][4] + acc[0][5]) + (acc[0][6] + acc[0][7]);
    lo + hi
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
    let sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_q8_batch4_avx2(
    w: &Q8Mat,
    r: usize,
    xq_ptrs: [*const i8; 4],
    xs_ptrs: [*const f32; 4],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    let base = r * w.row_stride;
    let w_ptr = w.data.as_ptr().add(base);
    let s_ptr = w_ptr.add(w.k);
    let k = w.k;
    let k_128 = k & !127;

    let ones16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut b_q = 0usize;
    let mut b_idx = 0usize;

    while b_q < k_128 {
        _mm_prefetch(s_ptr.add(b_q) as *const i8, _MM_HINT_T0);
        _mm_prefetch(s_ptr.add(b_q + 64) as *const i8, _MM_HINT_T0);

        let scale_w4 = if w.fp16 {
            let raw64 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const i64);
            _mm_cvtph_ps(_mm_cvtsi64_si128(raw64))
        } else {
            _mm_loadu_ps(s_ptr.add(b_idx * 4) as *const f32)
        };

        let sc0 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[0].add(b_idx)));
        let sc1 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[1].add(b_idx)));
        let sc2 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[2].add(b_idx)));
        let sc3 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[3].add(b_idx)));

        let w0 = _mm256_loadu_si256(w_ptr.add(b_q) as *const __m256i);
        let w1 = _mm256_loadu_si256(w_ptr.add(b_q + 32) as *const __m256i);

        macro_rules! step2_q8 {
            ($xq_p:expr, $sc:expr, $acc:ident, $off:expr, $p_lo:expr, $p_hi:expr, $wa:expr, $wb:expr) => {{
                let x_a = _mm256_loadu_si256($xq_p.add($off) as *const __m256i);
                let x_b = _mm256_loadu_si256($xq_p.add($off + 32) as *const __m256i);
                let pa = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(x_a), _mm256_sign_epi8($wa, x_a)),
                    ones16,
                );
                let pb = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(x_b), _mm256_sign_epi8($wb, x_b)),
                    ones16,
                );
                let svec = _mm256_set_m128($sc, $sc);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pa), _mm256_permute_ps(svec, $p_lo), $acc);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pb), _mm256_permute_ps(svec, $p_hi), $acc);
            }};
        }

        step2_q8!(xq_ptrs[0], sc0, acc0, b_q, 0x00, 0x55, w0, w1);
        step2_q8!(xq_ptrs[1], sc1, acc1, b_q, 0x00, 0x55, w0, w1);
        step2_q8!(xq_ptrs[2], sc2, acc2, b_q, 0x00, 0x55, w0, w1);
        step2_q8!(xq_ptrs[3], sc3, acc3, b_q, 0x00, 0x55, w0, w1);

        let w2 = _mm256_loadu_si256(w_ptr.add(b_q + 64) as *const __m256i);
        let w3 = _mm256_loadu_si256(w_ptr.add(b_q + 96) as *const __m256i);

        step2_q8!(xq_ptrs[0], sc0, acc0, b_q + 64, 0xAA, 0xFF, w2, w3);
        step2_q8!(xq_ptrs[1], sc1, acc1, b_q + 64, 0xAA, 0xFF, w2, w3);
        step2_q8!(xq_ptrs[2], sc2, acc2, b_q + 64, 0xAA, 0xFF, w2, w3);
        step2_q8!(xq_ptrs[3], sc3, acc3, b_q + 64, 0xAA, 0xFF, w2, w3);

        b_q += 128;
        b_idx += 4;
    }

    while b_q < k {
        let w0 = _mm256_loadu_si256(w_ptr.add(b_q) as *const __m256i);
        let sw = if w.fp16 {
            let raw16 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const u16) as i32;
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(raw16)))
        } else {
            *(s_ptr.add(b_idx * 4) as *const f32)
        };
        for (t, acc) in [&mut acc0, &mut acc1, &mut acc2, &mut acc3].into_iter().enumerate() {
            let x0 = _mm256_loadu_si256(xq_ptrs[t].add(b_q) as *const __m256i);
            let p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(w0, x0)),
                ones16,
            );
            let sc = _mm256_set1_ps(sw * *xs_ptrs[t].add(b_idx));
            *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), sc, *acc);
        }
        b_q += 32;
        b_idx += 1;
    }

    [
        hsum_m256_ps(acc0),
        hsum_m256_ps(acc1),
        hsum_m256_ps(acc2),
        hsum_m256_ps(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_q4_0_batch4_avx2(
    w: &Q8Mat,
    r: usize,
    xq_ptrs: [*const i8; 4],
    xs_ptrs: [*const f32; 4],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    let base = r * w.row_stride;
    let w_ptr = w.data.as_ptr().add(base);
    let s_ptr = w_ptr.add(w.k / 2);
    let k = w.k;
    let k_128 = k & !127;

    let mask0f = _mm256_set1_epi8(0x0F);
    let eight = _mm256_set1_epi8(8);
    let ones16 = _mm256_set1_epi16(1);

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut b_x = 0usize;
    let mut b_p = 0usize;
    let mut b_idx = 0usize;

    while b_x < k_128 {
        _mm_prefetch(s_ptr.add(b_p) as *const i8, _MM_HINT_T0);

        let raw64 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const i64);
        let scale_w4 = _mm_cvtph_ps(_mm_cvtsi64_si128(raw64));

        let sc0 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[0].add(b_idx)));
        let sc1 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[1].add(b_idx)));
        let sc2 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[2].add(b_idx)));
        let sc3 = _mm_mul_ps(scale_w4, _mm_loadu_ps(xs_ptrs[3].add(b_idx)));

        macro_rules! step2_q4 {
            ($xq_p:expr, $sc:expr, $acc:ident, $off:expr, $p_lo:expr, $p_hi:expr, $wa:expr, $wb:expr) => {{
                let x_a = _mm256_loadu_si256($xq_p.add($off) as *const __m256i);
                let x_b = _mm256_loadu_si256($xq_p.add($off + 32) as *const __m256i);
                let pa = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(x_a), _mm256_sign_epi8($wa, x_a)),
                    ones16,
                );
                let pb = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(x_b), _mm256_sign_epi8($wb, x_b)),
                    ones16,
                );
                let svec = _mm256_set_m128($sc, $sc);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pa), _mm256_permute_ps(svec, $p_lo), $acc);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pb), _mm256_permute_ps(svec, $p_hi), $acc);
            }};
        }

        let pk0 = _mm256_loadu_si256(w_ptr.add(b_p) as *const __m256i);
        let w0 = _mm256_sub_epi8(_mm256_and_si256(pk0, mask0f), eight);
        let w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0f), eight);

        step2_q4!(xq_ptrs[0], sc0, acc0, b_x, 0x00, 0x55, w0, w1);
        step2_q4!(xq_ptrs[1], sc1, acc1, b_x, 0x00, 0x55, w0, w1);
        step2_q4!(xq_ptrs[2], sc2, acc2, b_x, 0x00, 0x55, w0, w1);
        step2_q4!(xq_ptrs[3], sc3, acc3, b_x, 0x00, 0x55, w0, w1);

        let pk1 = _mm256_loadu_si256(w_ptr.add(b_p + 32) as *const __m256i);
        let w2 = _mm256_sub_epi8(_mm256_and_si256(pk1, mask0f), eight);
        let w3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0f), eight);

        step2_q4!(xq_ptrs[0], sc0, acc0, b_x + 64, 0xAA, 0xFF, w2, w3);
        step2_q4!(xq_ptrs[1], sc1, acc1, b_x + 64, 0xAA, 0xFF, w2, w3);
        step2_q4!(xq_ptrs[2], sc2, acc2, b_x + 64, 0xAA, 0xFF, w2, w3);
        step2_q4!(xq_ptrs[3], sc3, acc3, b_x + 64, 0xAA, 0xFF, w2, w3);

        b_x += 128;
        b_p += 64;
        b_idx += 4;
    }

    if b_x < k {
        let raw32 = core::ptr::read_unaligned(s_ptr.add(b_idx * 2) as *const i32);
        let scale_w2 = _mm_cvtph_ps(_mm_cvtsi32_si128(raw32));
        let pk0 = _mm256_loadu_si256(w_ptr.add(b_p) as *const __m256i);
        let w0 = _mm256_sub_epi8(_mm256_and_si256(pk0, mask0f), eight);
        let w1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0f), eight);

        for (t, acc) in [&mut acc0, &mut acc1, &mut acc2, &mut acc3].into_iter().enumerate() {
            let raw_xs = core::ptr::read_unaligned(xs_ptrs[t].add(b_idx) as *const i64);
            let scale_x2 = _mm_castsi128_ps(_mm_cvtsi64_si128(raw_xs));
            let sc2 = _mm_mul_ps(scale_w2, scale_x2);
            let svec = _mm256_set_m128(sc2, sc2);
            let xq_t = xq_ptrs[t].add(b_x);
            let x0 = _mm256_loadu_si256(xq_t as *const __m256i);
            let x1 = _mm256_loadu_si256(xq_t.add(32) as *const __m256i);
            let p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(w0, x0)),
                ones16,
            );
            let p1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(x1), _mm256_sign_epi8(w1, x1)),
                ones16,
            );
            *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_permute_ps(svec, 0x00), *acc);
            *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_permute_ps(svec, 0x55), *acc);
        }
    }

    [
        hsum_m256_ps(acc0),
        hsum_m256_ps(acc1),
        hsum_m256_ps(acc2),
        hsum_m256_ps(acc3),
    ]
}

#[inline]
pub fn dot_row_one(w: &Q8Mat, r: usize, xq: &[i8], xs: &[f32], use_avx2: bool) -> f32 {
    if use_avx2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            return if w.q4 {
                dot_row_q4_0_avx2(w, r, xq, xs)
            } else {
                dot_row_q8_avx2(w, r, xq, xs)
            };
        }
    }
    dot_row_scalar(w, r, xq, xs)
}

#[inline]
pub fn compute_rows_range(
    w: &Q8Mat,
    xq: &[i8],
    xs: &[f32],
    out_slice: &mut [f32],
    r0: usize,
    use_avx2: bool,
) {
    if use_avx2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if w.q4 {
                for (idx, dst) in out_slice.iter_mut().enumerate() {
                    *dst = dot_row_q4_0_avx2(w, r0 + idx, xq, xs);
                }
            } else {
                for (idx, dst) in out_slice.iter_mut().enumerate() {
                    *dst = dot_row_q8_avx2(w, r0 + idx, xq, xs);
                }
            }
            return;
        }
    }
    for (idx, dst) in out_slice.iter_mut().enumerate() {
        *dst = dot_row_scalar(w, r0 + idx, xq, xs);
    }
}

/// Computes `out_base[b * w.rows + r]` for `r in r0..r1` and `b in 0..batch_n`,
/// unpacking each weight row once across 4-token sub-batches when AVX2+FMA+F16C is enabled.
#[inline]
unsafe fn compute_rows_batch_range(
    w: &Q8Mat,
    xq_all: &[i8],
    xs_all: &[f32],
    out_base: *mut f32,
    r0: usize,
    r1: usize,
    batch_n: usize,
    use_avx2: bool,
) {
    let k = w.k;
    let nb = k / 32;
    let rows = w.rows;

    #[cfg(target_arch = "x86_64")]
    if use_avx2 && batch_n >= 4 {
        let mut r = r0;
        while r < r1 {
            let mut b = 0usize;
            while b + 4 <= batch_n {
                let xq_ptrs = [
                    xq_all.as_ptr().add(b * k),
                    xq_all.as_ptr().add((b + 1) * k),
                    xq_all.as_ptr().add((b + 2) * k),
                    xq_all.as_ptr().add((b + 3) * k),
                ];
                let xs_ptrs = [
                    xs_all.as_ptr().add(b * nb),
                    xs_all.as_ptr().add((b + 1) * nb),
                    xs_all.as_ptr().add((b + 2) * nb),
                    xs_all.as_ptr().add((b + 3) * nb),
                ];
                let vals = if w.q4 {
                    dot_row_q4_0_batch4_avx2(w, r, xq_ptrs, xs_ptrs)
                } else {
                    dot_row_q8_batch4_avx2(w, r, xq_ptrs, xs_ptrs)
                };
                *out_base.add(b * rows + r) = vals[0];
                *out_base.add((b + 1) * rows + r) = vals[1];
                *out_base.add((b + 2) * rows + r) = vals[2];
                *out_base.add((b + 3) * rows + r) = vals[3];
                b += 4;
            }
            while b < batch_n {
                let xq_b = &xq_all[b * k..(b + 1) * k];
                let xs_b = &xs_all[b * nb..(b + 1) * nb];
                let val = if w.q4 {
                    dot_row_q4_0_avx2(w, r, xq_b, xs_b)
                } else {
                    dot_row_q8_avx2(w, r, xq_b, xs_b)
                };
                *out_base.add(b * rows + r) = val;
                b += 1;
            }
            r += 1;
        }
        return;
    }

    for r in r0..r1 {
        for b in 0..batch_n {
            let xq_b = &xq_all[b * k..(b + 1) * k];
            let xs_b = &xs_all[b * nb..(b + 1) * nb];
            *out_base.add(b * rows + r) = dot_row_one(w, r, xq_b, xs_b, use_avx2);
        }
    }
}

// ============================================================================
// Lock-Free Hybrid Spin-Then-Park ThreadPool with Batched Prefill
// ============================================================================

const MAX_THREADS: usize = 64;
const WORKER_SPIN_ITERS: u32 = 120_000;

/// Detects physical CPU cores on Linux via `/sys/devices/system/cpu/cpu*/topology/core_id`
/// so we don't spawn 2 spinning AVX2 threads on the same physical core (SMT contention).
fn detect_physical_cores() -> usize {
    let mut pairs = Vec::new();
    for cpu in 0..256 {
        let core_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_id");
        let pkg_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id");
        let Ok(core_s) = fs::read_to_string(&core_path) else {
            if cpu > 0 {
                break;
            } else {
                continue;
            }
        };
        let pkg_s = fs::read_to_string(&pkg_path).unwrap_or_else(|_| "0".into());
        if let (Ok(c), Ok(p)) = (core_s.trim().parse::<u32>(), pkg_s.trim().parse::<u32>()) {
            let pair = (p, c);
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    if !pairs.is_empty() {
        return pairs.len().min(32);
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if avail > 1 {
        (avail - 1).min(32)
    } else {
        1
    }
}

#[repr(align(64))]
struct CacheAlignedAtomicU32(AtomicU32);

struct SharedJob {
    w_data: AtomicPtr<u8>,
    w_rows: AtomicUsize,
    w_k: AtomicUsize,
    w_stride: AtomicUsize,
    w_fp16: AtomicBool,
    w_q4: AtomicBool,
    xq_ptr: AtomicPtr<i8>,
    xs_ptr: AtomicPtr<f32>,
    out_ptr: AtomicPtr<f32>,
    batch_n: AtomicUsize,
    use_avx2: AtomicBool,
    n_threads: usize,
    gen: AtomicU32,
    stop: AtomicBool,
    parked_workers: AtomicU32,
    done: [CacheAlignedAtomicU32; MAX_THREADS],
}

impl SharedJob {
    fn new(n_threads: usize, use_avx2: bool) -> Self {
        const INIT_SLOT: CacheAlignedAtomicU32 = CacheAlignedAtomicU32(AtomicU32::new(0));
        Self {
            w_data: AtomicPtr::new(core::ptr::null_mut()),
            w_rows: AtomicUsize::new(0),
            w_k: AtomicUsize::new(0),
            w_stride: AtomicUsize::new(0),
            w_fp16: AtomicBool::new(true),
            w_q4: AtomicBool::new(false),
            xq_ptr: AtomicPtr::new(core::ptr::null_mut()),
            xs_ptr: AtomicPtr::new(core::ptr::null_mut()),
            out_ptr: AtomicPtr::new(core::ptr::null_mut()),
            batch_n: AtomicUsize::new(1),
            use_avx2: AtomicBool::new(use_avx2),
            n_threads,
            gen: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            parked_workers: AtomicU32::new(0),
            done: [INIT_SLOT; MAX_THREADS],
        }
    }

    #[inline]
    fn run_partition(&self, tid: usize) {
        let rows = self.w_rows.load(Ordering::Relaxed);
        let nth = self.n_threads;
        let groups = (rows + 3) / 4;
        let g0 = (tid * groups) / nth;
        let g1 = ((tid + 1) * groups) / nth;
        let r0 = g0 * 4;
        let r1 = (g1 * 4).min(rows);
        if r0 >= r1 {
            return;
        }
        let k = self.w_k.load(Ordering::Relaxed);
        let stride = self.w_stride.load(Ordering::Relaxed);
        let fp16 = self.w_fp16.load(Ordering::Relaxed);
        let q4 = self.w_q4.load(Ordering::Relaxed);
        let batch_n = self.batch_n.load(Ordering::Relaxed);
        let use_avx2 = self.use_avx2.load(Ordering::Relaxed);

        let w_slice = unsafe {
            core::slice::from_raw_parts(self.w_data.load(Ordering::Relaxed), rows * stride)
        };
        let w = Q8Mat {
            data: w_slice,
            rows,
            k,
            row_stride: stride,
            fp16,
            q4,
        };

        if batch_n <= 1 {
            let xq = unsafe { core::slice::from_raw_parts(self.xq_ptr.load(Ordering::Relaxed), k) };
            let xs = unsafe {
                core::slice::from_raw_parts(self.xs_ptr.load(Ordering::Relaxed), k / 32)
            };
            let out_slice = unsafe {
                core::slice::from_raw_parts_mut(
                    self.out_ptr.load(Ordering::Relaxed).add(r0),
                    r1 - r0,
                )
            };
            compute_rows_range(&w, xq, xs, out_slice, r0, use_avx2);
        } else {
            // Batched prefill: stream each weight row r ONCE from DRAM and multiply against
            // all batch_n token activations in L1 cache!
            let nb = k / 32;
            let xq_all = unsafe {
                core::slice::from_raw_parts(self.xq_ptr.load(Ordering::Relaxed), batch_n * k)
            };
            let xs_all = unsafe {
                core::slice::from_raw_parts(self.xs_ptr.load(Ordering::Relaxed), batch_n * nb)
            };
            let out_base = self.out_ptr.load(Ordering::Relaxed);
            unsafe {
                compute_rows_batch_range(&w, xq_all, xs_all, out_base, r0, r1, batch_n, use_avx2);
            }
        }
    }
}

pub struct ThreadPool {
    job: Arc<SharedJob>,
    workers: Vec<JoinHandle<()>>,
    worker_threads: Vec<Thread>,
    cur_gen: u32,
    pub n_threads: usize,
    pub use_avx2: bool,
}

impl ThreadPool {
    pub fn new(requested_threads: usize) -> Self {
        let n_threads = if requested_threads == 0 {
            detect_physical_cores()
        } else {
            requested_threads.clamp(1, MAX_THREADS)
        };

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let job = Arc::new(SharedJob::new(n_threads, use_avx2));
        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        let mut worker_threads = Vec::with_capacity(n_threads.saturating_sub(1));

        for tid in 1..n_threads {
            let job_clone = Arc::clone(&job);
            let handle = thread::spawn(move || {
                let mut local_gen = 0u32;
                loop {
                    let mut spins = 0u32;
                    loop {
                        if job_clone.stop.load(Ordering::Acquire) {
                            return;
                        }
                        let g = job_clone.gen.load(Ordering::Acquire);
                        if g != local_gen {
                            local_gen = g;
                            break;
                        }
                        if spins < WORKER_SPIN_ITERS {
                            spins += 1;
                            core::hint::spin_loop();
                        } else {
                            job_clone.parked_workers.fetch_add(1, Ordering::SeqCst);
                            if job_clone.stop.load(Ordering::Acquire) {
                                job_clone.parked_workers.fetch_sub(1, Ordering::SeqCst);
                                return;
                            }
                            let g2 = job_clone.gen.load(Ordering::Acquire);
                            if g2 != local_gen {
                                job_clone.parked_workers.fetch_sub(1, Ordering::SeqCst);
                                local_gen = g2;
                                break;
                            }
                            thread::park();
                            job_clone.parked_workers.fetch_sub(1, Ordering::SeqCst);
                            spins = 0;
                        }
                    }
                    job_clone.run_partition(tid);
                    job_clone.done[tid].0.store(local_gen, Ordering::Release);
                }
            });
            worker_threads.push(handle.thread().clone());
            workers.push(handle);
        }

        Self {
            job,
            workers,
            worker_threads,
            cur_gen: 0,
            n_threads,
            use_avx2,
        }
    }

    #[inline]
    pub fn matmul_into(&mut self, w: &Q8Mat, xq: &[i8], xs: &[f32], out: &mut [f32]) {
        self.matmul_batch_into(w, xq, xs, out, 1);
    }

    /// Computes `out[b * w.rows + r] = dot(w.row(r), xq[b], xs[b])` for `b in 0..batch_n`.
    /// Each weight row is streamed from DRAM only ONCE per batch!
    #[inline]
    pub fn matmul_batch_into(
        &mut self,
        w: &Q8Mat,
        xq: &[i8],
        xs: &[f32],
        out: &mut [f32],
        batch_n: usize,
    ) {
        if batch_n == 0 {
            return;
        }
        let k = w.k;
        let nb = k / 32;
        assert_eq!(out.len(), batch_n * w.rows);
        assert!(xq.len() >= batch_n * k && xs.len() >= batch_n * nb);

        if self.n_threads <= 1 || w.rows < 32 {
            if batch_n == 1 {
                compute_rows_range(w, xq, xs, out, 0, self.use_avx2);
            } else {
                unsafe {
                    compute_rows_batch_range(
                        w,
                        xq,
                        xs,
                        out.as_mut_ptr(),
                        0,
                        w.rows,
                        batch_n,
                        self.use_avx2,
                    );
                }
            }
            return;
        }

        self.job
            .w_data
            .store(w.data.as_ptr() as *mut u8, Ordering::Relaxed);
        self.job.w_rows.store(w.rows, Ordering::Relaxed);
        self.job.w_k.store(w.k, Ordering::Relaxed);
        self.job.w_stride.store(w.row_stride, Ordering::Relaxed);
        self.job.w_fp16.store(w.fp16, Ordering::Relaxed);
        self.job.w_q4.store(w.q4, Ordering::Relaxed);
        self.job
            .xq_ptr
            .store(xq.as_ptr() as *mut i8, Ordering::Relaxed);
        self.job
            .xs_ptr
            .store(xs.as_ptr() as *mut f32, Ordering::Relaxed);
        self.job.out_ptr.store(out.as_mut_ptr(), Ordering::Relaxed);
        self.job.batch_n.store(batch_n, Ordering::Relaxed);

        self.cur_gen = self.cur_gen.wrapping_add(1);
        let next_gen = self.cur_gen;
        self.job.gen.store(next_gen, Ordering::Release);

        if self.job.parked_workers.load(Ordering::SeqCst) > 0 {
            for t in &self.worker_threads {
                t.unpark();
            }
        }

        self.job.run_partition(0);

        for tid in 1..self.n_threads {
            while self.job.done[tid].0.load(Ordering::Acquire) != next_gen {
                core::hint::spin_loop();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.job.stop.store(true, Ordering::Release);
        for t in &self.worker_threads {
            t.unpark();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03FF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    #[test]
    fn batch4_q4_0_matches_scalar() {
        for &k in &[192usize, 256usize] {
            let rows = 64usize;
            let row_stride = (k / 2) + (k / 32) * 2;
            let mut data = vec![0u8; rows * row_stride];
            for r in 0..rows {
                let base = r * row_stride;
                for i in 0..(k / 2) {
                    data[base + i] = (((r * 17 + i * 31) % 256) as u8) & 0xFF;
                }
                for b in 0..(k / 32) {
                    let s = ((b + r) % 7 + 1) as f32 * 0.03;
                    let h = f32_to_f16_bits(s).to_le_bytes();
                    data[base + k / 2 + b * 2] = h[0];
                    data[base + k / 2 + b * 2 + 1] = h[1];
                }
            }
            let mat = Q8Mat::new_with_q4(&data, rows, k, true, true);
            let batch_n = 7usize;
            let mut xq = vec![0i8; batch_n * k];
            let mut xs = vec![0.0f32; batch_n * (k / 32)];
            for b in 0..batch_n {
                for i in 0..k {
                    xq[b * k + i] = (((b * 29 + i * 13) % 200) as i32 - 100) as i8;
                }
                for blk in 0..(k / 32) {
                    xs[b * (k / 32) + blk] = 0.05 + (blk as f32) * 0.01 + (b as f32) * 0.005;
                }
            }
            let mut out_pool = vec![0.0f32; batch_n * rows];
            let mut pool = ThreadPool::new(2);
            pool.matmul_batch_into(&mat, &xq, &xs, &mut out_pool, batch_n);

            for b in 0..batch_n {
                for r in 0..rows {
                    let expected = dot_row_scalar(
                        &mat,
                        r,
                        &xq[b * k..(b + 1) * k],
                        &xs[b * (k / 32)..(b + 1) * (k / 32)],
                    );
                    let got = out_pool[b * rows + r];
                    assert!(
                        (got - expected).abs() < 1e-3,
                        "k={k} b={b} r={r} got={got} expected={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn batch4_q8_0_matches_scalar() {
        for &k in &[160usize, 256usize] {
            for &fp16 in &[true, false] {
                let rows = 40usize;
                let sbytes = if fp16 { 2 } else { 4 };
                let row_stride = k + (k / 32) * sbytes;
                let mut data = vec![0u8; rows * row_stride];
                for r in 0..rows {
                    let base = r * row_stride;
                    for i in 0..k {
                        data[base + i] = (((r * 11 + i * 23) % 200) as i32 - 100) as i8 as u8;
                    }
                    for b in 0..(k / 32) {
                        let s = ((b + r) % 5 + 1) as f32 * 0.02;
                        if fp16 {
                            let h = f32_to_f16_bits(s).to_le_bytes();
                            data[base + k + b * 2] = h[0];
                            data[base + k + b * 2 + 1] = h[1];
                        } else {
                            let f = s.to_le_bytes();
                            data[base + k + b * 4..base + k + b * 4 + 4].copy_from_slice(&f);
                        }
                    }
                }
                let mat = Q8Mat::new_with_q4(&data, rows, k, fp16, false);
                let batch_n = 5usize;
                let mut xq = vec![0i8; batch_n * k];
                let mut xs = vec![0.0f32; batch_n * (k / 32)];
                for b in 0..batch_n {
                    for i in 0..k {
                        xq[b * k + i] = (((b * 19 + i * 7) % 180) as i32 - 90) as i8;
                    }
                    for blk in 0..(k / 32) {
                        xs[b * (k / 32) + blk] = 0.04 + (blk as f32) * 0.01;
                    }
                }
                let mut out_pool = vec![0.0f32; batch_n * rows];
                let mut pool = ThreadPool::new(2);
                pool.matmul_batch_into(&mat, &xq, &xs, &mut out_pool, batch_n);

                for b in 0..batch_n {
                    for r in 0..rows {
                        let expected = dot_row_scalar(
                            &mat,
                            r,
                            &xq[b * k..(b + 1) * k],
                            &xs[b * (k / 32)..(b + 1) * (k / 32)],
                        );
                        let got = out_pool[b * rows + r];
                        assert!(
                            (got - expected).abs() < 1e-3,
                            "k={k} fp16={fp16} b={b} r={r} got={got} expected={expected}"
                        );
                    }
                }
            }
        }
    }
}
