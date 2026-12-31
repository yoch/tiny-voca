//! B2: 4-lane SoA WebAssembly SIMD128 vocoder for VocaFR (`pulse_vocos` 256/512 + noise cepstral 256, pad=1).
//!
//! Each `v128` (`f32x4`) lane processes one of the 4 subframes (`j = 0, 1, 2, 3`) of an acoustic frame
//! simultaneously with zero horizontal shuffles. Runs chunked inside the caller's fixed WASM scratch arena
//! (~440 KB working set for VocaFR `[8,42]`, up to ~725 KB for full `[1,127]`). Strictly MVP + SIMD128 only.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

#[cfg(target_arch = "wasm32")]
use crate::exp_f32x4;

/// Fixed layout offsets (in f32 / u32 words) inside the 17.5 KB precomputed vocoder table block.
/// Populated once per TinyVoca instance from f64->f32 JS math.
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_TW256_COS: usize = 0;         // 256 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_TW256_SIN: usize = 256;       // 256 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_REV256: usize = 512;          // 256 u32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_TW512_COS: usize = 768;       // 512 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_TW512_SIN: usize = 1280;      // 512 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_REV512: usize = 1792;         // 512 u32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_HANN128: usize = 2304;        // 128 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_HANN256: usize = 2432;        // 256 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_HANN256_SQ: usize = 2688;     // 256 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_HANN256_NORM: usize = 2944;   // 256 f32 (hann256 / 256)
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_TAPER_NORM: usize = 3200;     // 385 f32 (padded to 392)
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_WRAP_IDX: usize = 3592;       // 385 u32 (padded to 392)
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_HERM_W: usize = 3984;         // 129 f32 (padded to 136)
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_LIFTER: usize = 4120;         // 128 f32
#[cfg(target_arch = "wasm32")]
pub const VOC_TBL_VOCOS_MASK: usize = 4248;     // 128 f32
#[allow(dead_code)]
pub const VOC_TBL_TOTAL_WORDS: usize = 4384;    // 4384 * 4 = 17,536 bytes (32-byte aligned)

/// Vectorized ~3-ULP `tanh(x)` for f32x4 across all real x.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn tanh_f32x4(x: v128) -> v128 {
    let sign_mask = i32x4_splat(0x80000000_u32 as i32);
    let sign = v128_and(x, sign_mask);
    let ax = f32x4_min(f32x4_abs(x), f32x4_splat(9.0));

    // Large branch (ax >= 0.5): (1 - exp(-2*ax)) / (1 + exp(-2*ax))
    let e = exp_f32x4(f32x4_mul(f32x4_splat(-2.0), ax));
    let one = f32x4_splat(1.0);
    let t_hi = f32x4_div(f32x4_sub(one, e), f32x4_add(one, e));

    // Small branch (ax < 0.5): odd minimax/Taylor polynomial up to x^13 (< 1 ULP on [0, 0.5])
    let x2 = f32x4_mul(ax, ax);
    let mut p = f32x4_splat(21844.0 / 6081075.0);
    p = f32x4_add(f32x4_mul(p, x2), f32x4_splat(-1382.0 / 155925.0));
    p = f32x4_add(f32x4_mul(p, x2), f32x4_splat(62.0 / 2835.0));
    p = f32x4_add(f32x4_mul(p, x2), f32x4_splat(-17.0 / 315.0));
    p = f32x4_add(f32x4_mul(p, x2), f32x4_splat(2.0 / 15.0));
    p = f32x4_add(f32x4_mul(p, x2), f32x4_splat(-1.0 / 3.0));
    p = f32x4_add(f32x4_mul(p, x2), one);
    let t_lo = f32x4_mul(ax, p);

    let small = f32x4_lt(ax, f32x4_splat(0.5));
    let mag = v128_bitselect(t_lo, t_hi, small);
    v128_or(mag, sign)
}

/// Vectorized ~3-ULP `(sin(x), cos(x))` for f32x4 using 3-part Cody-Waite mod pi/2 + degree-9/8 polynomials.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn sincos_f32x4(x: v128) -> (v128, v128) {
    let inv_pio2 = f32x4_splat(0.6366197723675814_f32);
    let pio2_a = f32x4_splat(1.5703125_f32);
    let pio2_b = f32x4_splat(4.837512969970703e-4_f32);
    let pio2_c = f32x4_splat(7.549789948768648e-8_f32);

    let qf = f32x4_nearest(f32x4_mul(x, inv_pio2));
    let q = i32x4_trunc_sat_f32x4(qf);
    let r = f32x4_sub(
        f32x4_sub(f32x4_sub(x, f32x4_mul(qf, pio2_a)), f32x4_mul(qf, pio2_b)),
        f32x4_mul(qf, pio2_c),
    );
    let r2 = f32x4_mul(r, r);

    // sin(r) on |r| <= pi/4
    let mut s = f32x4_splat(1.0 / 362880.0);
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(-1.0 / 5040.0));
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(1.0 / 120.0));
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(-1.0 / 6.0));
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(1.0));
    s = f32x4_mul(s, r);

    // cos(r) on |r| <= pi/4
    let mut c = f32x4_splat(1.0 / 40320.0);
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(-1.0 / 720.0));
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(1.0 / 24.0));
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(-0.5));
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(1.0));

    let one_i = i32x4_splat(1);
    let two_i = i32x4_splat(2);
    let swap = i32x4_eq(v128_and(q, one_i), one_i);
    let sin_m = v128_bitselect(c, s, swap);
    let cos_m = v128_bitselect(s, c, swap);

    let sin_neg = i32x4_shl(v128_and(q, two_i), 30);
    let cos_neg = i32x4_shl(v128_and(i32x4_add(q, one_i), two_i), 30);
    (v128_xor(sin_m, sin_neg), v128_xor(cos_m, cos_neg))
}

/// 4-lane SoA 256-point pure radix-4 forward FFT (e^{-2pi i k n / 256}).
#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn fft256_x4(re: *mut v128, im: *mut v128, cos_t: *const f32, sin_t: *const f32, rev: *const u32) {
    // Bit-reversal permutation
    let mut i = 1usize;
    while i < 256 {
        let j = *rev.add(i) as usize;
        if i < j {
            let tr = *re.add(i);
            *re.add(i) = *re.add(j);
            *re.add(j) = tr;
            let ti = *im.add(i);
            *im.add(i) = *im.add(j);
            *im.add(j) = ti;
        }
        i += 1;
    }

    // Stage 0: twiddle-free radix-4 (span = 4)
    let mut a = 0usize;
    while a < 256 {
        let r0 = *re.add(a);
        let i0 = *im.add(a);
        let r1 = *re.add(a + 1);
        let i1 = *im.add(a + 1);
        let r2 = *re.add(a + 2);
        let i2 = *im.add(a + 2);
        let r3 = *re.add(a + 3);
        let i3 = *im.add(a + 3);

        let t0r = f32x4_add(r0, r1);
        let t0i = f32x4_add(i0, i1);
        let t1r = f32x4_sub(r0, r1);
        let t1i = f32x4_sub(i0, i1);
        let t2r = f32x4_add(r2, r3);
        let t2i = f32x4_add(i2, i3);
        let t3r = f32x4_sub(r2, r3);
        let t3i = f32x4_sub(i2, i3);

        *re.add(a) = f32x4_add(t0r, t2r);
        *im.add(a) = f32x4_add(t0i, t2i);
        *re.add(a + 2) = f32x4_sub(t0r, t2r);
        *im.add(a + 2) = f32x4_sub(t0i, t2i);
        *re.add(a + 1) = f32x4_add(t1r, t3i);
        *im.add(a + 1) = f32x4_sub(t1i, t3r);
        *re.add(a + 3) = f32x4_sub(t1r, t3i);
        *im.add(a + 3) = f32x4_add(t1i, t3r);
        a += 4;
    }

    // Stages 1, 2, 3: span = 16, 64, 256
    radix4_stages_x4(re, im, 256, 16, cos_t, sin_t);
}

/// 4-lane SoA 512-point mixed radix-2/4 forward FFT (e^{-2pi i k n / 512}).
#[cfg(target_arch = "wasm32")]
#[inline(never)]
unsafe fn fft512_x4(re: *mut v128, im: *mut v128, cos_t: *const f32, sin_t: *const f32, rev: *const u32) {
    let mut i = 1usize;
    while i < 512 {
        let j = *rev.add(i) as usize;
        if i < j {
            let tr = *re.add(i);
            *re.add(i) = *re.add(j);
            *re.add(j) = tr;
            let ti = *im.add(i);
            *im.add(i) = *im.add(j);
            *im.add(j) = ti;
        }
        i += 1;
    }

    // Stage 0: twiddle-free radix-2 (span = 2)
    let mut a = 0usize;
    while a < 512 {
        let r0 = *re.add(a);
        let i0 = *im.add(a);
        let r1 = *re.add(a + 1);
        let i1 = *im.add(a + 1);
        *re.add(a) = f32x4_add(r0, r1);
        *im.add(a) = f32x4_add(i0, i1);
        *re.add(a + 1) = f32x4_sub(r0, r1);
        *im.add(a + 1) = f32x4_sub(i0, i1);
        a += 2;
    }

    // Stages 1..4: span = 8, 32, 128, 512
    radix4_stages_x4(re, im, 512, 8, cos_t, sin_t);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn radix4_stages_x4(
    re: *mut v128,
    im: *mut v128,
    size: usize,
    start_span: usize,
    cos_t: *const f32,
    sin_t: *const f32,
) {
    let mut span = start_span;
    while span <= size {
        let q = span >> 2;
        let q2 = q << 1;
        let q3 = q + q2;
        let step = size / span;
        let mut k = 0usize;
        while k < q {
            let k1 = k * step;
            let k2 = k1 << 1;
            let k3 = k1 + k2;
            let c1 = f32x4_splat(*cos_t.add(k1));
            let s1 = f32x4_splat(*sin_t.add(k1));
            let c2 = f32x4_splat(*cos_t.add(k2));
            let s2 = f32x4_splat(*sin_t.add(k2));
            let c3 = f32x4_splat(*cos_t.add(k3));
            let s3 = f32x4_splat(*sin_t.add(k3));

            let mut a = k;
            while a < size {
                let i1 = a + q;
                let i2 = a + q2;
                let i3 = a + q3;

                let r0 = *re.add(a);
                let im0 = *im.add(a);
                let r1 = *re.add(i1);
                let im1 = *im.add(i1);
                let r2 = *re.add(i2);
                let im2 = *im.add(i2);
                let r3 = *re.add(i3);
                let im3 = *im.add(i3);

                let z1r = f32x4_sub(f32x4_mul(r1, c2), f32x4_mul(im1, s2));
                let z1i = f32x4_add(f32x4_mul(r1, s2), f32x4_mul(im1, c2));
                let z2r = f32x4_sub(f32x4_mul(r2, c1), f32x4_mul(im2, s1));
                let z2i = f32x4_add(f32x4_mul(r2, s1), f32x4_mul(im2, c1));
                let z3r = f32x4_sub(f32x4_mul(r3, c3), f32x4_mul(im3, s3));
                let z3i = f32x4_add(f32x4_mul(r3, s3), f32x4_mul(im3, c3));

                let t0r = f32x4_add(r0, z1r);
                let t0i = f32x4_add(im0, z1i);
                let t1r = f32x4_sub(r0, z1r);
                let t1i = f32x4_sub(im0, z1i);
                let t2r = f32x4_add(z2r, z3r);
                let t2i = f32x4_add(z2i, z3i);
                let t3r = f32x4_sub(z2r, z3r);
                let t3i = f32x4_sub(z2i, z3i);

                *re.add(a) = f32x4_add(t0r, t2r);
                *im.add(a) = f32x4_add(t0i, t2i);
                *re.add(i2) = f32x4_sub(t0r, t2r);
                *im.add(i2) = f32x4_sub(t0i, t2i);
                *re.add(i1) = f32x4_add(t1r, t3i);
                *im.add(i1) = f32x4_sub(t1i, t3r);
                *re.add(i3) = f32x4_sub(t1r, t3i);
                *im.add(i3) = f32x4_add(t1i, t3r);

                a += span;
            }
            k += 1;
        }
        span <<= 2;
    }
}

/// Process a chunk of `chunk_frames` acoustic frames (`4 * chunk_frames` subframes, plus the 1 final
/// odd tail subframe if `include_tail != 0`) for the `pulse_vocos` harmonic branch (D=256, convFft=512, hop=64).
///
/// Memory contract (all pointers 16-byte aligned inside fixed WASM arena):
/// - `tables`: `VOC_TBL_TOTAL_WORDS` precomputed table words.
/// - `h_chunk`: `(chunk_frames + 1) * hw` f32s (row `chunk_frames` holds the next frame for interpolation, or repeats last).
/// - `pulses_chunk`: `chunk_frames * 256 + 128` f32s, centered so `pulses_chunk[64 + s]` == `pulses[f0 * 256 + s]`,
///   zero-padded outside `[0, total_samples)`.
/// - `sum_chunk`: `chunk_frames * 256 + 512` f32s (pre-seeded with carry in `[0..512]` and zeros in `[512..]`).
/// - `work`: `>= 1924` v128s (`30,784 B`; kernel uses 1923 slots: 2*256 + 2*512 + 3*129).
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn vocode_harmonic_chunk(
    tables: *const f32,
    h_chunk: *const f32,
    pulses_chunk: *const f32,
    chunk_frames: usize,
    include_tail: u32,
    lo: usize,
    hi: usize,
    sum_chunk: *mut f32,
    work: *mut v128,
) {
    if chunk_frames == 0 {
        return;
    }

    let tw256_cos = tables.add(VOC_TBL_TW256_COS);
    let tw256_sin = tables.add(VOC_TBL_TW256_SIN);
    let rev256 = tables.add(VOC_TBL_REV256) as *const u32;
    let tw512_cos = tables.add(VOC_TBL_TW512_COS);
    let tw512_sin = tables.add(VOC_TBL_TW512_SIN);
    let rev512 = tables.add(VOC_TBL_REV512) as *const u32;
    let hann128 = tables.add(VOC_TBL_HANN128);
    let taper_norm = tables.add(VOC_TBL_TAPER_NORM);
    let wrap_idx = tables.add(VOC_TBL_WRAP_IDX) as *const u32;
    let herm_w = tables.add(VOC_TBL_HERM_W);
    let vocos_mask = tables.add(VOC_TBL_VOCOS_MASK);

    // Partition `work` (total 1924 v128 = 30.8 KB, fits in L1 cache!)
    let q_re = work;                    // 256 v128
    let q_im = q_re.add(256);           // 256 v128
    let f_re = q_im.add(256);           // 512 v128
    let f_im = f_re.add(512);           // 512 v128
    let m_buf = f_im.add(512);          // 129 v128
    let phi_buf = m_buf.add(129);       // 129 v128
    let raw_mag = phi_buf.add(129);     // 129 v128

    const BINS: usize = 129;
    const L: usize = 385;
    let band_k = hi - lo + 1;
    let p_end = BINS + (BINS - 2); // 256
    let b_end = p_end + 1 + 4;     // 261
    let u_end = b_end + 4 * band_k;
    let hw = u_end + 4 * band_k;

    let alpha = f32x4(0.0, 0.25, 0.5, 0.75);
    let one_m_alpha = f32x4(1.0, 0.75, 0.5, 0.25);
    let ln2_v = f32x4_splat(core::f32::consts::LN_2);
    let half_v = f32x4_splat(0.5);
    let pi_v = f32x4_splat(core::f32::consts::PI);
    let zero_v = f32x4_splat(0.0);
    let min_m = f32x4_splat(-10.0);
    let max_m = f32x4_splat(6.0);
    let min_g = f32x4_splat(-16.0);
    let max_g = f32x4_splat(2.0);
    let eps_v = f32x4_splat(1e-12);
    let inv512 = 1.0_f32 / 512.0_f32;

    let groups = chunk_frames + if include_tail != 0 { 1 } else { 0 };
    let mut g_idx = 0usize;
    while g_idx < groups {
        let is_tail = g_idx == chunk_frames;
        let active_lanes = if is_tail { 1usize } else { 4usize };
        let h_cur = if is_tail {
            h_chunk.add((chunk_frames - 1) * hw)
        } else {
            h_chunk.add(g_idx * hw)
        };
        let h_nxt = if is_tail { h_cur } else { h_chunk.add((g_idx + 1) * hw) };

        let a_v = if is_tail { f32x4_splat(0.75) } else { alpha };
        let oma_v = if is_tail { f32x4_splat(0.25) } else { one_m_alpha };

        // 1. Interpolate log-magnitude m_buf[0..129] across 4 subframes in parallel
        let mut k = 0usize;
        while k < BINS {
            let mh = f32x4_splat(*h_cur.add(k));
            let mn = f32x4_splat(*h_nxt.add(k));
            *m_buf.add(k) = f32x4_add(f32x4_mul(oma_v, mh), f32x4_mul(a_v, mn));
            k += 1;
        }
        // Add subband magnitude delta u[j, bi]
        let u_base = h_cur.add(b_end);
        let mut bi = 0usize;
        while bi < band_k {
            let uv = if is_tail {
                f32x4_splat(*u_base.add(3 * band_k + bi))
            } else {
                f32x4(
                    *u_base.add(bi),
                    *u_base.add(band_k + bi),
                    *u_base.add(2 * band_k + bi),
                    *u_base.add(3 * band_k + bi),
                )
            };
            let mask_v = f32x4_splat(*vocos_mask.add(bi));
            let delta = f32x4_mul(ln2_v, f32x4_mul(mask_v, tanh_f32x4(uv)));
            *m_buf.add(lo + bi) = f32x4_add(*m_buf.add(lo + bi), delta);
            bi += 1;
        }

        // 2. Phase phi_buf[0..129]
        *phi_buf.add(0) = zero_v;
        *phi_buf.add(BINS - 1) = zero_v;
        let v_base = h_cur.add(u_end);
        k = 1;
        while k < BINS - 1 {
            let ph = f32x4_splat(*h_cur.add(BINS + k - 1));
            let pn = f32x4_splat(*h_nxt.add(BINS + k - 1));
            let mut pv = f32x4_add(f32x4_mul(oma_v, ph), f32x4_mul(a_v, pn));
            if k >= lo && k <= hi {
                let b_off = k - lo;
                let vv = if is_tail {
                    f32x4_splat(*v_base.add(3 * band_k + b_off))
                } else {
                    f32x4(
                        *v_base.add(b_off),
                        *v_base.add(band_k + b_off),
                        *v_base.add(2 * band_k + b_off),
                        *v_base.add(3 * band_k + b_off),
                    )
                };
                let mask_v = f32x4_splat(*vocos_mask.add(b_off));
                pv = f32x4_add(pv, f32x4_mul(half_v, f32x4_mul(mask_v, tanh_f32x4(vv))));
            }
            *phi_buf.add(k) = f32x4_mul(pi_v, tanh_f32x4(pv));
            k += 1;
        }

        // 3. Global gain gS & RMS normalization
        let ah = f32x4_splat(*h_cur.add(p_end));
        let an = f32x4_splat(*h_nxt.add(p_end));
        let a_val = f32x4_add(f32x4_mul(oma_v, ah), f32x4_mul(a_v, an));
        let b_val = if is_tail {
            f32x4_splat(*h_cur.add(p_end + 4))
        } else {
            core::ptr::read_unaligned(h_cur.add(p_end + 1) as *const v128)
        };
        let gs_raw = f32x4_add(f32x4_add(f32x4_splat(-3.0), f32x4_mul(f32x4_splat(2.0), a_val)), b_val);
        let gs = f32x4_max(f32x4_min(gs_raw, max_g), min_g);

        let mut rms_sq = zero_v;
        k = 0;
        while k < BINS {
            let r = exp_f32x4(f32x4_max(f32x4_min(*m_buf.add(k), max_m), min_m));
            *raw_mag.add(k) = r;
            let hw_v = f32x4_splat(*herm_w.add(k));
            rms_sq = f32x4_add(rms_sq, f32x4_mul(f32x4_mul(r, r), hw_v));
            k += 1;
        }
        let gain_v = exp_f32x4(gs);
        let unit_scale = f32x4_div(f32x4_splat(1.0), f32x4_sqrt(f32x4_max(rms_sq, eps_v)));

        // 4. Build unit-RMS Hermitian conjugate spectrum into q_re/q_im [256] and run 4-lane 256-pt IFFT.
        // Deferring `gain_v = exp(gS)` to the OLA multiply keeps `f_im` (FIR) O(1), matching `f_re` (pulses)
        // in the packed f32 512-pt FFT so quiet frames (-100 dB) suffer zero cross-channel dynamic-range loss!
        *q_re.add(0) = f32x4_mul(unit_scale, *raw_mag.add(0));
        *q_im.add(0) = zero_v;
        *q_re.add(128) = f32x4_mul(unit_scale, *raw_mag.add(128));
        *q_im.add(128) = zero_v;
        k = 1;
        while k < 128 {
            let mag = f32x4_mul(unit_scale, *raw_mag.add(k));
            let (s_v, c_v) = sincos_f32x4(*phi_buf.add(k));
            let hr = f32x4_mul(mag, c_v);
            let hi_v = f32x4_mul(mag, s_v);
            let neg_hi = f32x4_neg(hi_v);
            *q_re.add(k) = hr;
            *q_im.add(k) = neg_hi;
            *q_re.add(256 - k) = hr;
            *q_im.add(256 - k) = hi_v;
            k += 1;
        }
        fft256_x4(q_re, q_im, tw256_cos, tw256_sin, rev256);

        // 5. Pack 4 windowed pulse chunks (f_re[0..128]) + 4 tapered FIRs (f_im[0..385]) into 512-pt FFT!
        let p_base = g_idx * 256; // pulses_chunk[64 + s] == pulses[f0*256 + s], so first = p_base + j*64 - 64 -> p_base + j*64!
        let mut n = 0usize;
        while n < 128 {
            let wn = f32x4_splat(*hann128.add(n));
            let pv = if is_tail {
                f32x4_splat(*pulses_chunk.add(p_base + n))
            } else {
                f32x4(
                    *pulses_chunk.add(p_base + n),
                    *pulses_chunk.add(p_base + 64 + n),
                    *pulses_chunk.add(p_base + 128 + n),
                    *pulses_chunk.add(p_base + 192 + n),
                )
            };
            *f_re.add(n) = f32x4_mul(pv, wn);
            let idx = *wrap_idx.add(n) as usize;
            *f_im.add(n) = f32x4_mul(*q_re.add(idx), f32x4_splat(*taper_norm.add(n)));
            n += 1;
        }
        while n < L {
            *f_re.add(n) = zero_v;
            let idx = *wrap_idx.add(n) as usize;
            *f_im.add(n) = f32x4_mul(*q_re.add(idx), f32x4_splat(*taper_norm.add(n)));
            n += 1;
        }
        while n < 512 {
            *f_re.add(n) = zero_v;
            *f_im.add(n) = zero_v;
            n += 1;
        }

        // 6. Forward 512-pt packed FFT -> unpack real spectra -> multiply -> conjugate -> inverse 512-pt FFT
        fft512_x4(f_re, f_im, tw512_cos, tw512_sin, rev512);

        *f_re.add(0) = f32x4_mul(*f_re.add(0), *f_im.add(0));
        *f_im.add(0) = zero_v;
        *f_re.add(256) = f32x4_mul(*f_re.add(256), *f_im.add(256));
        *f_im.add(256) = zero_v;
        k = 1;
        while k < 256 {
            let nk = 512 - k;
            let rk = *f_re.add(k);
            let ik = *f_im.add(k);
            let rnk = *f_re.add(nk);
            let ink = *f_im.add(nk);
            let a = f32x4_mul(half_v, f32x4_add(rk, rnk));
            let b = f32x4_mul(half_v, f32x4_sub(ik, ink));
            let c = f32x4_mul(half_v, f32x4_add(ik, ink));
            let d = f32x4_mul(half_v, f32x4_sub(rnk, rk));
            let pr = f32x4_sub(f32x4_mul(a, c), f32x4_mul(b, d));
            let pi_c = f32x4_neg(f32x4_add(f32x4_mul(a, d), f32x4_mul(b, c)));
            *f_re.add(k) = pr;
            *f_im.add(k) = pi_c;
            *f_re.add(nk) = pr;
            *f_im.add(nk) = f32x4_neg(pi_c);
            k += 1;
        }

        fft512_x4(f_re, f_im, tw512_cos, tw512_sin, rev512);

        // 7. Chronological overlap-add into sum_chunk (apply deferred exp(gS) / 512 per lane)
        let s_base = g_idx * 256;
        let g0 = f32x4_extract_lane::<0>(gain_v) * inv512;
        let mut n2 = 0usize;
        if active_lanes == 4 {
            let g1 = f32x4_extract_lane::<1>(gain_v) * inv512;
            let g2 = f32x4_extract_lane::<2>(gain_v) * inv512;
            let g3 = f32x4_extract_lane::<3>(gain_v) * inv512;
            while n2 < 512 {
                let v = *f_re.add(n2);
                *sum_chunk.add(s_base + n2) += f32x4_extract_lane::<0>(v) * g0;
                *sum_chunk.add(s_base + 64 + n2) += f32x4_extract_lane::<1>(v) * g1;
                *sum_chunk.add(s_base + 128 + n2) += f32x4_extract_lane::<2>(v) * g2;
                *sum_chunk.add(s_base + 192 + n2) += f32x4_extract_lane::<3>(v) * g3;
                n2 += 1;
            }
        } else {
            while n2 < 512 {
                let v = *f_re.add(n2);
                *sum_chunk.add(s_base + n2) += f32x4_extract_lane::<0>(v) * g0;
                n2 += 1;
            }
        }

        g_idx += 1;
    }
}

/// Process a chunk of `chunk_frames` acoustic frames (`4 * chunk_frames` subframes, plus the 3 final
/// tail subframes if `include_tail != 0`) for the cepstral noise branch (noise_fft=256, pad=1, noise_hop=64).
///
/// Memory contract:
/// - `g_chunk`: `chunk_frames * (noise_cep + 4)` f32s.
/// - `noise_chunk`: `chunk_frames * 256 + 384` f32s, centered so `noise_chunk[128 + s] == noise[f0 * 256 + s]`,
///   zero-padded outside `[0, total_samples)`.
/// - `sum_chunk`, `wt_chunk`: `chunk_frames * 256 + 512` f32s (carry in `[0..256]`, zeros in `[256..]`).
/// - `work`: `>= 512` v128s (`8 KB`).
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn vocode_noise_chunk(
    tables: *const f32,
    g_chunk: *const f32,
    noise_chunk: *const f32,
    chunk_frames: usize,
    include_tail: u32,
    noise_cep: usize,
    sum_chunk: *mut f32,
    wt_chunk: *mut f32,
    work: *mut v128,
) {
    if chunk_frames == 0 {
        return;
    }

    let tw256_cos = tables.add(VOC_TBL_TW256_COS);
    let tw256_sin = tables.add(VOC_TBL_TW256_SIN);
    let rev256 = tables.add(VOC_TBL_REV256) as *const u32;
    let hann256 = tables.add(VOC_TBL_HANN256);
    let hann256_sq = tables.add(VOC_TBL_HANN256_SQ);
    let hann256_norm = tables.add(VOC_TBL_HANN256_NORM);
    let lifter = tables.add(VOC_TBL_LIFTER);

    let f_re = work;          // 256 v128
    let f_im = f_re.add(256); // 256 v128

    let gw = noise_cep + 4;
    let zero_v = f32x4_splat(0.0);
    let half_v = f32x4_splat(0.5);
    let min_c = f32x4_splat(-14.0);
    let max_c = f32x4_splat(6.0);

    let groups = chunk_frames + if include_tail != 0 { 1 } else { 0 };
    let mut g_idx = 0usize;
    while g_idx < groups {
        let is_tail = g_idx == chunk_frames;
        let g_row = if is_tail {
            g_chunk.add((chunk_frames - 1) * gw)
        } else {
            g_chunk.add(g_idx * gw)
        };

        // 1. Pack windowed noise into f_re[0..256] and liftered cepstrum into f_im[0..256]
        // noise_chunk[128 + s] == noise[f0*256 + s], so first = g_idx*256 + j*64 - 128 -> n_base + j*64!
        let n_base = g_idx * 256;
        let mut n = 0usize;
        while n < 256 {
            let wn = f32x4_splat(*hann256.add(n));
            let nv = if is_tail {
                f32x4(
                    *noise_chunk.add(n_base + n),
                    *noise_chunk.add(n_base + 64 + n),
                    *noise_chunk.add(n_base + 128 + n),
                    0.0,
                )
            } else {
                f32x4(
                    *noise_chunk.add(n_base + n),
                    *noise_chunk.add(n_base + 64 + n),
                    *noise_chunk.add(n_base + 128 + n),
                    *noise_chunk.add(n_base + 192 + n),
                )
            };
            *f_re.add(n) = f32x4_mul(nv, wn);
            *f_im.add(n) = zero_v;
            n += 1;
        }

        let mut i = 0usize;
        while i < noise_cep {
            *f_im.add(i) = f32x4_splat(*g_row.add(i) * *lifter.add(i));
            i += 1;
        }
        let g0_add = if is_tail {
            f32x4_splat(*g_row.add(noise_cep + 3))
        } else {
            core::ptr::read_unaligned(g_row.add(noise_cep) as *const v128)
        };
        *f_im.add(0) = f32x4_add(*f_im.add(0), g0_add);

        // 2. Forward 256-pt packed FFT -> unpack -> exp/sincos -> conjugate -> inverse 256-pt FFT
        fft256_x4(f_re, f_im, tw256_cos, tw256_sin, rev256);

        let g0 = exp_f32x4(f32x4_max(f32x4_min(*f_im.add(0), max_c), min_c));
        *f_re.add(0) = f32x4_mul(*f_re.add(0), g0);
        *f_im.add(0) = zero_v;
        let gh = exp_f32x4(f32x4_max(f32x4_min(*f_im.add(128), max_c), min_c));
        *f_re.add(128) = f32x4_mul(*f_re.add(128), gh);
        *f_im.add(128) = zero_v;

        let mut k = 1usize;
        while k < 128 {
            let nk = 256 - k;
            let rk = *f_re.add(k);
            let ik = *f_im.add(k);
            let rnk = *f_re.add(nk);
            let ink = *f_im.add(nk);
            let a = f32x4_mul(half_v, f32x4_add(rk, rnk));
            let b = f32x4_mul(half_v, f32x4_sub(ik, ink));
            let c_re = f32x4_mul(half_v, f32x4_add(ik, ink));
            let c_im = f32x4_mul(half_v, f32x4_sub(rnk, rk));
            let gain = exp_f32x4(f32x4_max(f32x4_min(c_re, max_c), min_c));
            let (s_v, c_v) = sincos_f32x4(c_im);
            let cos_g = f32x4_mul(gain, c_v);
            let sin_g = f32x4_mul(gain, s_v);
            let pr = f32x4_sub(f32x4_mul(a, cos_g), f32x4_mul(b, sin_g));
            let pi_c = f32x4_neg(f32x4_add(f32x4_mul(a, sin_g), f32x4_mul(b, cos_g)));
            *f_re.add(k) = pr;
            *f_im.add(k) = pi_c;
            *f_re.add(nk) = pr;
            *f_im.add(nk) = f32x4_neg(pi_c);
            k += 1;
        }

        fft256_x4(f_re, f_im, tw256_cos, tw256_sin, rev256);

        // 3. Overlap-add into sum_chunk and wt_chunk (4 lanes normally, 3 lanes on final tail)
        let s_base = g_idx * 256;
        let mut n2 = 0usize;
        if !is_tail {
            while n2 < 256 {
                let v = *f_re.add(n2);
                let wn = *hann256_norm.add(n2);
                let ws = *hann256_sq.add(n2);
                *sum_chunk.add(s_base + n2) += f32x4_extract_lane::<0>(v) * wn;
                *wt_chunk.add(s_base + n2) += ws;
                *sum_chunk.add(s_base + 64 + n2) += f32x4_extract_lane::<1>(v) * wn;
                *wt_chunk.add(s_base + 64 + n2) += ws;
                *sum_chunk.add(s_base + 128 + n2) += f32x4_extract_lane::<2>(v) * wn;
                *wt_chunk.add(s_base + 128 + n2) += ws;
                *sum_chunk.add(s_base + 192 + n2) += f32x4_extract_lane::<3>(v) * wn;
                *wt_chunk.add(s_base + 192 + n2) += ws;
                n2 += 1;
            }
        } else {
            while n2 < 256 {
                let v = *f_re.add(n2);
                let wn = *hann256_norm.add(n2);
                let ws = *hann256_sq.add(n2);
                *sum_chunk.add(s_base + n2) += f32x4_extract_lane::<0>(v) * wn;
                *wt_chunk.add(s_base + n2) += ws;
                *sum_chunk.add(s_base + 64 + n2) += f32x4_extract_lane::<1>(v) * wn;
                *wt_chunk.add(s_base + 64 + n2) += ws;
                *sum_chunk.add(s_base + 128 + n2) += f32x4_extract_lane::<2>(v) * wn;
                *wt_chunk.add(s_base + 128 + n2) += ws;
                n2 += 1;
            }
        }

        g_idx += 1;
    }
}
