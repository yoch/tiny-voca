//! Minimal `#![no_std]` WebAssembly SIMD128 micro-kernels for TinyVoca / VocaFR.
//!
//! Design invariants (Codex & Claude reviewed ABI):
//! - Fixed-width SIMD128 only (`-C target-cpu=mvp -C target-feature=+simd128`). No relaxed SIMD, no threads.
//! - Imports `env.memory` sized once by JS (`initial == maximum`, zero `memory.grow()` during synthesis).
//! - Logical vs physical output strides are explicitly separated in `gemm_f32_4x8`.
//! - Shared `exp_f32x4` powers both `attn_head_f32_simd` (B1b) and the upcoming B2 vocoder.

#![cfg_attr(target_arch = "wasm32", no_std)]

mod vocoder;

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

pub const ABI_VERSION: u32 = 3;

#[cfg(target_arch = "wasm32")]
extern "C" {
    static __heap_base: u8;
}

#[no_mangle]
pub extern "C" fn abi_version() -> u32 {
    ABI_VERSION
}

/// 32-byte aligned byte offset above Rust's stack/data where JS may place arena scratch and weights.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn arena_base() -> usize {
    let base = (&raw const __heap_base) as usize;
    let aligned = (base + 31) & !31;
    if aligned < 64 { 64 } else { aligned }
}

/// Fast, ~3-ULP vectorized exp(x) for f32x4 using Cody-Waite range reduction + degree-6 polynomial.
/// Clamps input to [-87.0, 88.0] to prevent overflow/underflow into NaN/Inf.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub(crate) unsafe fn exp_f32x4(x_in: v128) -> v128 {
    let x = f32x4_max(f32x4_min(x_in, f32x4_splat(88.0)), f32x4_splat(-87.0));
    let inv_ln2 = f32x4_splat(1.4426950408889634_f32);
    let ln2_hi = f32x4_splat(0.693145751953125_f32);
    let ln2_lo = f32x4_splat(1.428606765330187e-6_f32);

    let kf = f32x4_nearest(f32x4_mul(x, inv_ln2));
    let r = f32x4_sub(f32x4_sub(x, f32x4_mul(kf, ln2_hi)), f32x4_mul(kf, ln2_lo));

    // Horner evaluation of 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 + r^6/720 on |r| <= ln(2)/2
    let mut p = f32x4_splat(1.0 / 720.0);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 120.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 24.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 6.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.5));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));

    let ki = i32x4_trunc_sat_f32x4(kf);
    let pow2k = i32x4_shl(i32x4_add(ki, i32x4_splat(127)), 23);
    f32x4_mul(p, pow2k)
}

/// 4-row x 8-output f32 SIMD128 GEMM:
///   y[t * outputs + o] = (bias ? bias[o] : 0) + sum_{k=0..inputs-1} x[t * inputs + k] * W[o, k]
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn gemm_f32_4x8(
    x: *const f32,
    count: usize,
    w_packed: *const f32,
    bias: *const f32,
    outputs: usize,
    inputs: usize,
    y: *mut f32,
) {
    if count == 0 || outputs == 0 {
        return;
    }

    let panels = (outputs + 7) >> 3;
    let panel_stride = inputs << 3;
    let full_rows = count & !3;
    let has_bias = !bias.is_null();

    let mut t = 0usize;
    while t < full_rows {
        let xp0 = x.add(t * inputs);
        let xp1 = xp0.add(inputs);
        let xp2 = xp1.add(inputs);
        let xp3 = xp2.add(inputs);

        let yp0 = y.add(t * outputs);
        let yp1 = yp0.add(outputs);
        let yp2 = yp1.add(outputs);
        let yp3 = yp2.add(outputs);

        let mut p = 0usize;
        while p < panels {
            let o = p << 3;
            let (mut a0l, mut a0h) = if has_bias {
                let bp = bias.add(o);
                (v128_load(bp as *const v128), v128_load(bp.add(4) as *const v128))
            } else {
                let z = f32x4_splat(0.0);
                (z, z)
            };
            let (mut a1l, mut a1h) = (a0l, a0h);
            let (mut a2l, mut a2h) = (a0l, a0h);
            let (mut a3l, mut a3h) = (a0l, a0h);

            let mut wp = w_packed.add(p * panel_stride);
            let mut k = 0usize;
            while k < inputs {
                let w_lo = v128_load(wp as *const v128);
                let w_hi = v128_load(wp.add(4) as *const v128);
                wp = wp.add(8);

                let x0 = f32x4_splat(*xp0.add(k));
                a0l = f32x4_add(a0l, f32x4_mul(x0, w_lo));
                a0h = f32x4_add(a0h, f32x4_mul(x0, w_hi));

                let x1 = f32x4_splat(*xp1.add(k));
                a1l = f32x4_add(a1l, f32x4_mul(x1, w_lo));
                a1h = f32x4_add(a1h, f32x4_mul(x1, w_hi));

                let x2 = f32x4_splat(*xp2.add(k));
                a2l = f32x4_add(a2l, f32x4_mul(x2, w_lo));
                a2h = f32x4_add(a2h, f32x4_mul(x2, w_hi));

                let x3 = f32x4_splat(*xp3.add(k));
                a3l = f32x4_add(a3l, f32x4_mul(x3, w_lo));
                a3h = f32x4_add(a3h, f32x4_mul(x3, w_hi));

                k += 1;
            }

            let rem = outputs - o;
            if rem >= 8 {
                v128_store(yp0.add(o) as *mut v128, a0l);
                v128_store(yp0.add(o + 4) as *mut v128, a0h);
                v128_store(yp1.add(o) as *mut v128, a1l);
                v128_store(yp1.add(o + 4) as *mut v128, a1h);
                v128_store(yp2.add(o) as *mut v128, a2l);
                v128_store(yp2.add(o + 4) as *mut v128, a2h);
                v128_store(yp3.add(o) as *mut v128, a3l);
                v128_store(yp3.add(o + 4) as *mut v128, a3h);
            } else {
                store_partial_8(yp0.add(o), a0l, a0h, rem);
                store_partial_8(yp1.add(o), a1l, a1h, rem);
                store_partial_8(yp2.add(o), a2l, a2h, rem);
                store_partial_8(yp3.add(o), a3l, a3h, rem);
            }
            p += 1;
        }
        t += 4;
    }

    while t < count {
        let xp = x.add(t * inputs);
        let yp = y.add(t * outputs);
        let mut p = 0usize;
        while p < panels {
            let o = p << 3;
            let (mut al, mut ah) = if has_bias {
                let bp = bias.add(o);
                (v128_load(bp as *const v128), v128_load(bp.add(4) as *const v128))
            } else {
                let z = f32x4_splat(0.0);
                (z, z)
            };

            let mut wp = w_packed.add(p * panel_stride);
            let mut k = 0usize;
            while k < inputs {
                let w_lo = v128_load(wp as *const v128);
                let w_hi = v128_load(wp.add(4) as *const v128);
                wp = wp.add(8);

                let xv = f32x4_splat(*xp.add(k));
                al = f32x4_add(al, f32x4_mul(xv, w_lo));
                ah = f32x4_add(ah, f32x4_mul(xv, w_hi));
                k += 1;
            }

            let rem = outputs - o;
            if rem >= 8 {
                v128_store(yp.add(o) as *mut v128, al);
                v128_store(yp.add(o + 4) as *mut v128, ah);
            } else {
                store_partial_8(yp.add(o), al, ah, rem);
            }
            p += 1;
        }
        t += 1;
    }
}

/// Fused 4-row tiled self-attention head in WASM SIMD128:
///   out = softmax((Q * K^T) * scale) * V
/// All of `q`, `k`, `v`, `out` are `[count, width]` row-major `f32` (no JS transpose of `V`!).
/// `k_packed` must hold `((count + 7) & !7) * width` f32s; `scores` must hold `4 * count` f32s.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn attn_head_f32_simd(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    count: usize,
    width: usize,
    scale: f32,
    out: *mut f32,
    k_packed: *mut f32,
    scores: *mut f32,
) {
    if count == 0 || width == 0 {
        return;
    }

    // 1. Pack K [count, width] into 8-key panels so Q_tile * K^T reuses gemm_f32_4x8 directly.
    let panels = (count + 7) >> 3;
    let panel_stride = width << 3;
    let mut p = 0usize;
    while p < panels {
        let j0 = p << 3;
        let p_base = k_packed.add(p * panel_stride);
        let mut d = 0usize;
        while d < width {
            let dst = p_base.add(d << 3);
            let mut lane = 0usize;
            while lane < 8 {
                let j = j0 + lane;
                *dst.add(lane) = if j < count { *k.add(j * width + d) } else { 0.0 };
                lane += 1;
            }
            d += 1;
        }
        p += 1;
    }

    let v_scale = f32x4_splat(scale);
    let full_w8 = width & !7;

    // 2. Process 4 query rows at a time: scores -> SIMD softmax -> P_tile * V.
    let mut t = 0usize;
    while t < count {
        let rows = if t + 4 <= count { 4 } else { count - t };
        gemm_f32_4x8(
            q.add(t * width),
            rows,
            k_packed,
            core::ptr::null(),
            count,
            width,
            scores,
        );

        // Vectorized row-wise softmax in place
        let mut r = 0usize;
        while r < rows {
            let row = scores.add(r * count);
            let mut top = f32::NEG_INFINITY;
            let mut j = 0usize;
            let full_c4 = count & !3;
            if full_c4 > 0 {
                let mut vmax = f32x4_splat(f32::NEG_INFINITY);
                while j < full_c4 {
                    vmax = f32x4_max(vmax, v128_load(row.add(j) as *const v128));
                    j += 4;
                }
                let m0 = f32x4_extract_lane::<0>(vmax);
                let m1 = f32x4_extract_lane::<1>(vmax);
                let m2 = f32x4_extract_lane::<2>(vmax);
                let m3 = f32x4_extract_lane::<3>(vmax);
                top = m0.max(m1).max(m2).max(m3);
            }
            while j < count {
                let val = *row.add(j);
                if val > top {
                    top = val;
                }
                j += 1;
            }

            let vtop = f32x4_splat(top);
            let mut vsum = f32x4_splat(0.0);
            j = 0;
            while j < full_c4 {
                let s = v128_load(row.add(j) as *const v128);
                let e = exp_f32x4(f32x4_mul(f32x4_sub(s, vtop), v_scale));
                v128_store(row.add(j) as *mut v128, e);
                vsum = f32x4_add(vsum, e);
                j += 4;
            }
            let mut total = f32x4_extract_lane::<0>(vsum)
                + f32x4_extract_lane::<1>(vsum)
                + f32x4_extract_lane::<2>(vsum)
                + f32x4_extract_lane::<3>(vsum);
            while j < count {
                // Scalar tail using 1 lane of exp_f32x4 for uniform accuracy without libm
                let ev = exp_f32x4(f32x4_splat((*row.add(j) - top) * scale));
                let e = f32x4_extract_lane::<0>(ev);
                *row.add(j) = e;
                total += e;
                j += 1;
            }

            let inv_total = 1.0_f32 / total;
            let vinv = f32x4_splat(inv_total);
            j = 0;
            while j < full_c4 {
                let s = v128_load(row.add(j) as *const v128);
                v128_store(row.add(j) as *mut v128, f32x4_mul(s, vinv));
                j += 4;
            }
            while j < count {
                *row.add(j) *= inv_total;
                j += 1;
            }
            r += 1;
        }

        // 3. P_tile [rows, count] * V [count, width] -> out [t..t+rows, width]
        // V is contiguous along `width`, so 8 output columns load directly with zero packing!
        if rows == 4 {
            let p0 = scores;
            let p1 = scores.add(count);
            let p2 = scores.add(count * 2);
            let p3 = scores.add(count * 3);
            let yp0 = out.add(t * width);
            let yp1 = yp0.add(width);
            let yp2 = yp1.add(width);
            let yp3 = yp2.add(width);

            let mut o = 0usize;
            while o < full_w8 {
                let mut a0l = f32x4_splat(0.0);
                let mut a0h = a0l;
                let mut a1l = a0l;
                let mut a1h = a0l;
                let mut a2l = a0l;
                let mut a2h = a0l;
                let mut a3l = a0l;
                let mut a3h = a0l;

                let mut vp = v.add(o);
                let mut j = 0usize;
                while j < count {
                    let v_lo = v128_load(vp as *const v128);
                    let v_hi = v128_load(vp.add(4) as *const v128);
                    vp = vp.add(width);

                    let w0 = f32x4_splat(*p0.add(j));
                    a0l = f32x4_add(a0l, f32x4_mul(w0, v_lo));
                    a0h = f32x4_add(a0h, f32x4_mul(w0, v_hi));

                    let w1 = f32x4_splat(*p1.add(j));
                    a1l = f32x4_add(a1l, f32x4_mul(w1, v_lo));
                    a1h = f32x4_add(a1h, f32x4_mul(w1, v_hi));

                    let w2 = f32x4_splat(*p2.add(j));
                    a2l = f32x4_add(a2l, f32x4_mul(w2, v_lo));
                    a2h = f32x4_add(a2h, f32x4_mul(w2, v_hi));

                    let w3 = f32x4_splat(*p3.add(j));
                    a3l = f32x4_add(a3l, f32x4_mul(w3, v_lo));
                    a3h = f32x4_add(a3h, f32x4_mul(w3, v_hi));

                    j += 1;
                }
                v128_store(yp0.add(o) as *mut v128, a0l);
                v128_store(yp0.add(o + 4) as *mut v128, a0h);
                v128_store(yp1.add(o) as *mut v128, a1l);
                v128_store(yp1.add(o + 4) as *mut v128, a1h);
                v128_store(yp2.add(o) as *mut v128, a2l);
                v128_store(yp2.add(o + 4) as *mut v128, a2h);
                v128_store(yp3.add(o) as *mut v128, a3l);
                v128_store(yp3.add(o + 4) as *mut v128, a3h);
                o += 8;
            }
            while o < width {
                let mut s0 = 0.0_f32;
                let mut s1 = 0.0_f32;
                let mut s2 = 0.0_f32;
                let mut s3 = 0.0_f32;
                let mut j = 0usize;
                while j < count {
                    let vj = *v.add(j * width + o);
                    s0 += *p0.add(j) * vj;
                    s1 += *p1.add(j) * vj;
                    s2 += *p2.add(j) * vj;
                    s3 += *p3.add(j) * vj;
                    j += 1;
                }
                *yp0.add(o) = s0;
                *yp1.add(o) = s1;
                *yp2.add(o) = s2;
                *yp3.add(o) = s3;
                o += 1;
            }
        } else {
            let mut r = 0usize;
            while r < rows {
                let pr = scores.add(r * count);
                let yp = out.add((t + r) * width);
                let mut o = 0usize;
                while o < full_w8 {
                    let mut al = f32x4_splat(0.0);
                    let mut ah = al;
                    let mut vp = v.add(o);
                    let mut j = 0usize;
                    while j < count {
                        let v_lo = v128_load(vp as *const v128);
                        let v_hi = v128_load(vp.add(4) as *const v128);
                        vp = vp.add(width);
                        let wr = f32x4_splat(*pr.add(j));
                        al = f32x4_add(al, f32x4_mul(wr, v_lo));
                        ah = f32x4_add(ah, f32x4_mul(wr, v_hi));
                        j += 1;
                    }
                    v128_store(yp.add(o) as *mut v128, al);
                    v128_store(yp.add(o + 4) as *mut v128, ah);
                    o += 8;
                }
                while o < width {
                    let mut s = 0.0_f32;
                    let mut j = 0usize;
                    while j < count {
                        s += *pr.add(j) * *v.add(j * width + o);
                        j += 1;
                    }
                    *yp.add(o) = s;
                    o += 1;
                }
                r += 1;
            }
        }
        t += 4;
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn store_partial_8(dst: *mut f32, lo: v128, hi: v128, rem: usize) {
    let mut tmp = [0.0f32; 8];
    v128_store(tmp.as_mut_ptr() as *mut v128, lo);
    v128_store(tmp.as_mut_ptr().add(4) as *mut v128, hi);
    let mut i = 0usize;
    while i < rem {
        *dst.add(i) = *tmp.as_ptr().add(i);
        i += 1;
    }
}

// Native unit test harness (`cargo test --target <host>`) validating exact packing & logical stride logic.
#[cfg(not(target_arch = "wasm32"))]
pub fn pack_weights_ref(w: &[f32], outputs: usize, inputs: usize) -> Vec<f32> {
    let out_pad = (outputs + 7) & !7;
    let mut packed = vec![0.0f32; out_pad * inputs];
    let panels = out_pad >> 3;
    for p in 0..panels {
        let o0 = p << 3;
        for k in 0..inputs {
            let base = p * (inputs << 3) + (k << 3);
            for lane in 0..8 {
                let o = o0 + lane;
                if o < outputs {
                    packed[base + lane] = w[o * inputs + k];
                }
            }
        }
    }
    packed
}

#[cfg(not(target_arch = "wasm32"))]
pub fn gemm_packed_ref(
    x: &[f32],
    count: usize,
    w_packed: &[f32],
    bias: Option<&[f32]>,
    outputs: usize,
    inputs: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; count * outputs];
    let panels = (outputs + 7) >> 3;
    for t in 0..count {
        for p in 0..panels {
            let o0 = p << 3;
            let mut acc = [0.0f32; 8];
            if let Some(b) = bias {
                for lane in 0..8 {
                    if o0 + lane < outputs {
                        acc[lane] = b[o0 + lane];
                    }
                }
            }
            for k in 0..inputs {
                let xv = x[t * inputs + k];
                let base = p * (inputs << 3) + (k << 3);
                for lane in 0..8 {
                    acc[lane] += xv * w_packed[base + lane];
                }
            }
            let rem = (outputs - o0).min(8);
            for lane in 0..rem {
                y[t * outputs + o0 + lane] = acc[lane];
            }
        }
    }
    y
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn packed_stride_matches_row_major_including_541() {
        for &(count, inputs, outputs) in &[(1, 3, 2), (5, 17, 3), (7, 32, 36), (9, 64, 125), (6, 192, 541)] {
            let x: Vec<f32> = (0..count * inputs).map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.5).collect();
            let w: Vec<f32> = (0..outputs * inputs).map(|i| ((i * 53) % 97) as f32 * 0.01 - 0.48).collect();
            let b: Vec<f32> = (0..outputs).map(|i| ((i * 19) % 41) as f32 * 0.02 - 0.4).collect();
            let wp = pack_weights_ref(&w, outputs, inputs);
            let got = gemm_packed_ref(&x, count, &wp, Some(&b), outputs, inputs);
            assert_eq!(got.len(), count * outputs);
            for t in 0..count {
                for o in 0..outputs {
                    let mut exp = b[o];
                    for k in 0..inputs {
                        exp += x[t * inputs + k] * w[o * inputs + k];
                    }
                    assert_eq!(got[t * outputs + o].to_bits(), exp.to_bits(), "mismatch at ({t},{o})");
                }
            }
        }
    }
}
