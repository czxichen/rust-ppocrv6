use crate::error::{OcrError, Result};
use crate::ops::conv2d::{ConvActivation, apply_conv_activation};
use crate::tensor::Tensor;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use rayon::prelude::*;

/// Output-channel register tile height (`6 × 16` SIMD+FMA microkernel uses 12 YMM / 24 NEON accumulators).
pub const MR: usize = 6;
/// Spatial column register tile width (`16` floats = 1 cache line).
pub const NR: usize = 16;
/// K-dimension cache block size (`6 * 384 * 4 = 9 KB` packed `A` panel fits comfortably in L1d).
pub const KC: usize = 384;
/// Number of `NR`-wide `B` panels packed per L2 block (`3 * 16 * 384 * 4 = 72 KB` in L2 cache).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const NP_BLK: usize = 3;

/// Pre-packed weight layout for `1×1` convolutions (`strides=[1,1], pads=0, dilations=1, group=1`).
///
/// Packs row-major `[M, K]` weights at model load time into `[kb_blocks][m_panels][kc][MR]`
/// micro-panels with zero-padding on partial `MR` tail rows, eliminating per-frame weight packing.
#[derive(Debug)]
pub struct PackedConv1x1Weight {
    pub m: usize,
    pub k: usize,
    pub data: Vec<f32>,
    pub kb_offsets: Vec<usize>,
}

impl PackedConv1x1Weight {
    /// Pre-pack a `1×1` Conv2d weight tensor `[out_c, in_c, 1, 1]`.
    ///
    /// Returns `None` if `weight` is not a `1×1` kernel or is too small (`m < 16 || k < 16`)
    /// to benefit from pre-packing.
    pub fn from_weight(weight: &Tensor) -> Option<Self> {
        if weight.ndim() != 4 || weight.shape()[2] != 1 || weight.shape()[3] != 1 {
            return None;
        }
        let m = weight.shape()[0];
        let k = weight.shape()[1];
        if m < 16 || k < 16 {
            return None;
        }

        let w_cont_holder;
        let w_slice = if weight.is_contiguous() {
            weight.as_slice()
        } else {
            w_cont_holder = weight.to_contiguous();
            w_cont_holder.as_slice()
        };

        let m_panels = m.div_ceil(MR);
        let num_kb = k.div_ceil(KC);
        let total_floats = num_kb * m_panels * KC * MR;
        let mut data = Vec::with_capacity(total_floats);
        let mut kb_offsets = Vec::with_capacity(num_kb);

        for kb_idx in 0..num_kb {
            let kb = kb_idx * KC;
            let kc = (k - kb).min(KC);
            kb_offsets.push(data.len());

            for mp in 0..m_panels {
                let oc_start = mp * MR;
                let m_rem = (m - oc_start).min(MR);
                for p in 0..kc {
                    let kp = kb + p;
                    for r in 0..m_rem {
                        data.push(w_slice[(oc_start + r) * k + kp]);
                    }
                    if m_rem < MR {
                        data.resize(data.len() + (MR - m_rem), 0.0);
                    }
                }
            }
        }

        Some(Self {
            m,
            k,
            data,
            kb_offsets,
        })
    }

    /// Memory occupied by the pre-packed weight buffer in bytes.
    #[inline]
    pub fn footprint_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }
}

/// Pack `kc` rows × `actual_w` (`<= 16`) columns of `in_ptr` (row stride `in_stride`) into
/// contiguous `kc × 16` layout, zero-padding columns `actual_w..16`.
///
/// # Safety
/// Caller must verify AVX2+FMA support and ensure `in_ptr` is readable for `kc` rows of width
/// `in_stride` (at least `actual_w` valid elements per row) and `dst` is writable for `kc * 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_b_panel_16_avx2(
    mut in_ptr: *const f32,
    in_stride: usize,
    kc: usize,
    actual_w: usize,
    mut dst: *mut f32,
) {
    unsafe {
        use std::arch::x86_64::*;

        if actual_w == NR {
            let mut p = 0;
            while p + 4 <= kc {
                let r0 = in_ptr;
                let r1 = in_ptr.add(in_stride);
                let r2 = in_ptr.add(in_stride * 2);
                let r3 = in_ptr.add(in_stride * 3);

                let v00 = _mm256_loadu_ps(r0);
                let v01 = _mm256_loadu_ps(r0.add(8));
                let v10 = _mm256_loadu_ps(r1);
                let v11 = _mm256_loadu_ps(r1.add(8));
                let v20 = _mm256_loadu_ps(r2);
                let v21 = _mm256_loadu_ps(r2.add(8));
                let v30 = _mm256_loadu_ps(r3);
                let v31 = _mm256_loadu_ps(r3.add(8));

                _mm256_storeu_ps(dst, v00);
                _mm256_storeu_ps(dst.add(8), v01);
                _mm256_storeu_ps(dst.add(16), v10);
                _mm256_storeu_ps(dst.add(24), v11);
                _mm256_storeu_ps(dst.add(32), v20);
                _mm256_storeu_ps(dst.add(40), v21);
                _mm256_storeu_ps(dst.add(48), v30);
                _mm256_storeu_ps(dst.add(56), v31);

                in_ptr = in_ptr.add(in_stride * 4);
                dst = dst.add(64);
                p += 4;
            }
            while p < kc {
                let v0 = _mm256_loadu_ps(in_ptr);
                let v1 = _mm256_loadu_ps(in_ptr.add(8));
                _mm256_storeu_ps(dst, v0);
                _mm256_storeu_ps(dst.add(8), v1);
                in_ptr = in_ptr.add(in_stride);
                dst = dst.add(16);
                p += 1;
            }
        } else {
            for _ in 0..kc {
                std::ptr::copy_nonoverlapping(in_ptr, dst, actual_w);
                std::ptr::write_bytes(dst.add(actual_w), 0, NR - actual_w);
                in_ptr = in_ptr.add(in_stride);
                dst = dst.add(NR);
            }
        }
    }
}

/// AVX2+FMA `6 × 16` microkernel with fused bias, activation, and `Accum::Add` support.
///
/// # Safety
/// - CPU must support AVX2+FMA (`crate::ops::avx2_fma_enabled()`).
/// - `a_ptr` must be readable for `kc * MR` floats in `[kc][MR]` order.
/// - `b_ptr` must be readable for `kc * NR` floats in `[kc][NR]` order.
/// - `c_ptr` must be valid for `m_rem` rows of stride `c_stride` (`>= n_rem`).
/// - If `apply_epilogue && bias_ptr.is_some()`, `bias_ptr` must be readable for `m_rem` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_6x16_avx2(
    kc: usize,
    mut a_ptr: *const f32,
    mut b_ptr: *const f32,
    c_ptr: *mut f32,
    c_stride: usize,
    m_rem: usize,
    n_rem: usize,
    load_c: bool,
    apply_epilogue: bool,
    bias_ptr: Option<*const f32>,
    activation: ConvActivation,
) {
    unsafe {
        use std::arch::x86_64::*;

        let is_full = m_rem == MR && n_rem == NR;

        let (
            mut c00,
            mut c01,
            mut c10,
            mut c11,
            mut c20,
            mut c21,
            mut c30,
            mut c31,
            mut c40,
            mut c41,
            mut c50,
            mut c51,
        ) = if !load_c {
            let z = _mm256_setzero_ps();
            (z, z, z, z, z, z, z, z, z, z, z, z)
        } else if is_full {
            (
                _mm256_loadu_ps(c_ptr),
                _mm256_loadu_ps(c_ptr.add(8)),
                _mm256_loadu_ps(c_ptr.add(c_stride)),
                _mm256_loadu_ps(c_ptr.add(c_stride + 8)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 2)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 2 + 8)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 3)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 3 + 8)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 4)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 4 + 8)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 5)),
                _mm256_loadu_ps(c_ptr.add(c_stride * 5 + 8)),
            )
        } else {
            let mut buf = [0.0f32; MR * NR];
            for r in 0..m_rem {
                std::ptr::copy_nonoverlapping(
                    c_ptr.add(r * c_stride),
                    buf.as_mut_ptr().add(r * NR),
                    n_rem,
                );
            }
            let bp = buf.as_ptr();
            (
                _mm256_loadu_ps(bp),
                _mm256_loadu_ps(bp.add(8)),
                _mm256_loadu_ps(bp.add(16)),
                _mm256_loadu_ps(bp.add(24)),
                _mm256_loadu_ps(bp.add(32)),
                _mm256_loadu_ps(bp.add(40)),
                _mm256_loadu_ps(bp.add(48)),
                _mm256_loadu_ps(bp.add(56)),
                _mm256_loadu_ps(bp.add(64)),
                _mm256_loadu_ps(bp.add(72)),
                _mm256_loadu_ps(bp.add(80)),
                _mm256_loadu_ps(bp.add(88)),
            )
        };

        macro_rules! fma_step {
            ($a_off:expr, $b_off:expr) => {{
                let b0 = _mm256_loadu_ps(b_ptr.add($b_off));
                let b1 = _mm256_loadu_ps(b_ptr.add($b_off + 8));

                let a0 = _mm256_broadcast_ss(&*a_ptr.add($a_off));
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);

                let a1 = _mm256_broadcast_ss(&*a_ptr.add($a_off + 1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);

                let a2 = _mm256_broadcast_ss(&*a_ptr.add($a_off + 2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);

                let a3 = _mm256_broadcast_ss(&*a_ptr.add($a_off + 3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);

                let a4 = _mm256_broadcast_ss(&*a_ptr.add($a_off + 4));
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);

                let a5 = _mm256_broadcast_ss(&*a_ptr.add($a_off + 5));
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);
            }};
        }

        let mut p = 0;
        while p + 4 <= kc {
            _mm_prefetch(a_ptr.add(48) as *const i8, _MM_HINT_T0);
            fma_step!(0, 0);
            fma_step!(6, 16);
            fma_step!(12, 32);
            fma_step!(18, 48);
            a_ptr = a_ptr.add(24);
            b_ptr = b_ptr.add(64);
            p += 4;
        }
        while p < kc {
            fma_step!(0, 0);
            a_ptr = a_ptr.add(6);
            b_ptr = b_ptr.add(16);
            p += 1;
        }

        if apply_epilogue {
            if let Some(bp) = bias_ptr {
                macro_rules! add_bias_row {
                    ($row_idx:expr, $lo:ident, $hi:ident) => {
                        if $row_idx < m_rem {
                            let vb = _mm256_broadcast_ss(&*bp.add($row_idx));
                            $lo = _mm256_add_ps($lo, vb);
                            $hi = _mm256_add_ps($hi, vb);
                        }
                    };
                }
                add_bias_row!(0, c00, c01);
                add_bias_row!(1, c10, c11);
                add_bias_row!(2, c20, c21);
                add_bias_row!(3, c30, c31);
                add_bias_row!(4, c40, c41);
                add_bias_row!(5, c50, c51);
            }

            match activation {
                ConvActivation::None => {}
                ConvActivation::Relu => {
                    let zero = _mm256_setzero_ps();
                    macro_rules! relu_row {
                        ($row_idx:expr, $lo:ident, $hi:ident) => {
                            if $row_idx < m_rem {
                                $lo = _mm256_max_ps($lo, zero);
                                $hi = _mm256_max_ps($hi, zero);
                            }
                        };
                    }
                    relu_row!(0, c00, c01);
                    relu_row!(1, c10, c11);
                    relu_row!(2, c20, c21);
                    relu_row!(3, c30, c31);
                    relu_row!(4, c40, c41);
                    relu_row!(5, c50, c51);
                }
                ConvActivation::HardSigmoid { alpha, beta } => {
                    let va = _mm256_set1_ps(alpha);
                    let vb = _mm256_set1_ps(beta);
                    let zero = _mm256_setzero_ps();
                    let one = _mm256_set1_ps(1.0);
                    macro_rules! hsig_row {
                        ($row_idx:expr, $lo:ident, $hi:ident) => {
                            if $row_idx < m_rem {
                                $lo = _mm256_min_ps(
                                    _mm256_max_ps(_mm256_fmadd_ps($lo, va, vb), zero),
                                    one,
                                );
                                $hi = _mm256_min_ps(
                                    _mm256_max_ps(_mm256_fmadd_ps($hi, va, vb), zero),
                                    one,
                                );
                            }
                        };
                    }
                    hsig_row!(0, c00, c01);
                    hsig_row!(1, c10, c11);
                    hsig_row!(2, c20, c21);
                    hsig_row!(3, c30, c31);
                    hsig_row!(4, c40, c41);
                    hsig_row!(5, c50, c51);
                }
                ConvActivation::HardSwish => {
                    macro_rules! hswish_row {
                        ($row_idx:expr, $lo:ident, $hi:ident) => {
                            if $row_idx < m_rem {
                                $lo = crate::ops::conv2d::avx2_hardswish($lo);
                                $hi = crate::ops::conv2d::avx2_hardswish($hi);
                            }
                        };
                    }
                    hswish_row!(0, c00, c01);
                    hswish_row!(1, c10, c11);
                    hswish_row!(2, c20, c21);
                    hswish_row!(3, c30, c31);
                    hswish_row!(4, c40, c41);
                    hswish_row!(5, c50, c51);
                }
                ConvActivation::Gelu => {
                    macro_rules! gelu_row {
                        ($row_idx:expr, $lo:ident, $hi:ident) => {
                            if $row_idx < m_rem {
                                $lo = crate::ops::conv2d::avx2_gelu($lo);
                                $hi = crate::ops::conv2d::avx2_gelu($hi);
                            }
                        };
                    }
                    gelu_row!(0, c00, c01);
                    gelu_row!(1, c10, c11);
                    gelu_row!(2, c20, c21);
                    gelu_row!(3, c30, c31);
                    gelu_row!(4, c40, c41);
                    gelu_row!(5, c50, c51);
                }
            }
        }

        if is_full {
            _mm256_storeu_ps(c_ptr, c00);
            _mm256_storeu_ps(c_ptr.add(8), c01);
            _mm256_storeu_ps(c_ptr.add(c_stride), c10);
            _mm256_storeu_ps(c_ptr.add(c_stride + 8), c11);
            _mm256_storeu_ps(c_ptr.add(c_stride * 2), c20);
            _mm256_storeu_ps(c_ptr.add(c_stride * 2 + 8), c21);
            _mm256_storeu_ps(c_ptr.add(c_stride * 3), c30);
            _mm256_storeu_ps(c_ptr.add(c_stride * 3 + 8), c31);
            _mm256_storeu_ps(c_ptr.add(c_stride * 4), c40);
            _mm256_storeu_ps(c_ptr.add(c_stride * 4 + 8), c41);
            _mm256_storeu_ps(c_ptr.add(c_stride * 5), c50);
            _mm256_storeu_ps(c_ptr.add(c_stride * 5 + 8), c51);
        } else {
            let mut buf = [0.0f32; MR * NR];
            let bp = buf.as_mut_ptr();
            _mm256_storeu_ps(bp, c00);
            _mm256_storeu_ps(bp.add(8), c01);
            _mm256_storeu_ps(bp.add(16), c10);
            _mm256_storeu_ps(bp.add(24), c11);
            _mm256_storeu_ps(bp.add(32), c20);
            _mm256_storeu_ps(bp.add(40), c21);
            _mm256_storeu_ps(bp.add(48), c30);
            _mm256_storeu_ps(bp.add(56), c31);
            _mm256_storeu_ps(bp.add(64), c40);
            _mm256_storeu_ps(bp.add(72), c41);
            _mm256_storeu_ps(bp.add(80), c50);
            _mm256_storeu_ps(bp.add(88), c51);

            for r in 0..m_rem {
                std::ptr::copy_nonoverlapping(bp.add(r * NR), c_ptr.add(r * c_stride), n_rem);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn conv2d_1x1_packed_avx2(
    batch_size: usize,
    in_slice: &[f32],
    packed: &PackedConv1x1Weight,
    bias_slice: Option<&[f32]>,
    activation: ConvActivation,
    accum: crate::ops::Accum,
    out_spatial: usize,
    out_slice: &mut [f32],
) {
    let m = packed.m;
    let k = packed.k;
    let n = out_spatial;
    let m_panels = m.div_ceil(MR);
    let total_n_panels = n.div_ceil(NR);
    let flops = 2 * m * k * n;
    let num_threads = crate::tensor::parallel_degree(flops, 4_000_000);
    let pack_b_stride_max = k.min(KC);

    let run_range = |b_in_ptr: *const f32,
                     b_out_ptr: *mut f32,
                     np_start: usize,
                     np_end: usize,
                     mp_start: usize,
                     mp_end: usize| {
        let mut pack_b = crate::tensor::acquire_buffer(NP_BLK * pack_b_stride_max * NR);
        #[allow(clippy::uninit_vec)]
        unsafe {
            pack_b.set_len(NP_BLK * pack_b_stride_max * NR);
        }

        for np_blk in (np_start..np_end).step_by(NP_BLK) {
            let n_p_cnt = (np_end - np_blk).min(NP_BLK);

            for (kb_idx, &kb_off) in packed.kb_offsets.iter().enumerate() {
                let kb = kb_idx * KC;
                let kc = (k - kb).min(KC);
                let load_c = kb > 0 || matches!(accum, crate::ops::Accum::Add);
                let apply_epilogue = kb + kc == k;
                let strip_stride = kc * NR;

                for j in 0..n_p_cnt {
                    let col_start = (np_blk + j) * NR;
                    let actual_w = (n - col_start).min(NR);
                    unsafe {
                        pack_b_panel_16_avx2(
                            b_in_ptr.add(kb * n + col_start),
                            n,
                            kc,
                            actual_w,
                            pack_b.as_mut_ptr().add(j * strip_stride),
                        );
                    }
                }

                for mp in mp_start..mp_end {
                    let oc_start = mp * MR;
                    let m_rem = (m - oc_start).min(MR);
                    let a_panel = unsafe { packed.data.as_ptr().add(kb_off + mp * kc * MR) };
                    let b_row_ptr = bias_slice.map(|bs| unsafe { bs.as_ptr().add(oc_start) });

                    for j in 0..n_p_cnt {
                        let col_start = (np_blk + j) * NR;
                        let n_rem = (n - col_start).min(NR);
                        unsafe {
                            kernel_6x16_avx2(
                                kc,
                                a_panel,
                                pack_b.as_ptr().add(j * strip_stride),
                                b_out_ptr.add(oc_start * n + col_start),
                                n,
                                m_rem,
                                n_rem,
                                load_c,
                                apply_epilogue,
                                b_row_ptr,
                                activation,
                            );
                        }
                    }
                }
            }
        }

        crate::tensor::release_buffer(pack_b);
    };

    for b in 0..batch_size {
        let in_b_off = b * k * n;
        let out_b_off = b * m * n;
        let in_ptr_usize = unsafe { in_slice.as_ptr().add(in_b_off) } as usize;
        let out_ptr_usize = unsafe { out_slice.as_mut_ptr().add(out_b_off) } as usize;

        if num_threads > 1 && total_n_panels >= 2 {
            let eff_t = num_threads.min(total_n_panels);
            let base = total_n_panels / eff_t;
            let extra = total_n_panels % eff_t;
            (0..eff_t).into_par_iter().for_each(|tid| {
                let np_start = tid * base + tid.min(extra);
                let count = base + usize::from(tid < extra);
                run_range(
                    in_ptr_usize as *const f32,
                    out_ptr_usize as *mut f32,
                    np_start,
                    np_start + count,
                    0,
                    m_panels,
                );
            });
        } else if num_threads > 1 && m_panels >= 4 {
            let eff_t = num_threads.min(m_panels);
            let base = m_panels / eff_t;
            let extra = m_panels % eff_t;
            (0..eff_t).into_par_iter().for_each(|tid| {
                let mp_start = tid * base + tid.min(extra);
                let count = base + usize::from(tid < extra);
                run_range(
                    in_ptr_usize as *const f32,
                    out_ptr_usize as *mut f32,
                    0,
                    total_n_panels,
                    mp_start,
                    mp_start + count,
                );
            });
        } else {
            run_range(
                in_ptr_usize as *const f32,
                out_ptr_usize as *mut f32,
                0,
                total_n_panels,
                0,
                m_panels,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn pack_b_panel_16_neon(
    mut in_ptr: *const f32,
    in_stride: usize,
    kc: usize,
    actual_w: usize,
    mut dst: *mut f32,
) {
    use std::arch::aarch64::*;
    unsafe {
        if actual_w == NR {
            for _ in 0..kc {
                vst1q_f32(dst, vld1q_f32(in_ptr));
                vst1q_f32(dst.add(4), vld1q_f32(in_ptr.add(4)));
                vst1q_f32(dst.add(8), vld1q_f32(in_ptr.add(8)));
                vst1q_f32(dst.add(12), vld1q_f32(in_ptr.add(12)));
                in_ptr = in_ptr.add(in_stride);
                dst = dst.add(NR);
            }
        } else {
            for _ in 0..kc {
                std::ptr::copy_nonoverlapping(in_ptr, dst, actual_w);
                std::ptr::write_bytes(dst.add(actual_w), 0, NR - actual_w);
                in_ptr = in_ptr.add(in_stride);
                dst = dst.add(NR);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_6x16_neon(
    kc: usize,
    mut a_ptr: *const f32,
    mut b_ptr: *const f32,
    c_ptr: *mut f32,
    c_stride: usize,
    m_rem: usize,
    n_rem: usize,
    load_c: bool,
    apply_epilogue: bool,
    bias_ptr: Option<*const f32>,
    activation: ConvActivation,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut c = [[vdupq_n_f32(0.0); 4]; MR];
        if load_c {
            if n_rem == NR {
                for (r, crow) in c.iter_mut().enumerate().take(m_rem) {
                    let row_p = c_ptr.add(r * c_stride);
                    crow[0] = vld1q_f32(row_p);
                    crow[1] = vld1q_f32(row_p.add(4));
                    crow[2] = vld1q_f32(row_p.add(8));
                    crow[3] = vld1q_f32(row_p.add(12));
                }
            } else {
                let mut buf = [0.0f32; MR * NR];
                for (r, crow) in c.iter_mut().enumerate().take(m_rem) {
                    let dst = buf.as_mut_ptr().add(r * NR);
                    std::ptr::copy_nonoverlapping(c_ptr.add(r * c_stride), dst, n_rem);
                    crow[0] = vld1q_f32(dst);
                    crow[1] = vld1q_f32(dst.add(4));
                    crow[2] = vld1q_f32(dst.add(8));
                    crow[3] = vld1q_f32(dst.add(12));
                }
            }
        }

        for _ in 0..kc {
            let va0123 = vld1q_f32(a_ptr);
            let va45 = vld1_f32(a_ptr.add(4));
            let vb0 = vld1q_f32(b_ptr);
            let vb1 = vld1q_f32(b_ptr.add(4));
            let vb2 = vld1q_f32(b_ptr.add(8));
            let vb3 = vld1q_f32(b_ptr.add(12));

            c[0][0] = vfmaq_laneq_f32::<0>(c[0][0], vb0, va0123);
            c[0][1] = vfmaq_laneq_f32::<0>(c[0][1], vb1, va0123);
            c[0][2] = vfmaq_laneq_f32::<0>(c[0][2], vb2, va0123);
            c[0][3] = vfmaq_laneq_f32::<0>(c[0][3], vb3, va0123);

            c[1][0] = vfmaq_laneq_f32::<1>(c[1][0], vb0, va0123);
            c[1][1] = vfmaq_laneq_f32::<1>(c[1][1], vb1, va0123);
            c[1][2] = vfmaq_laneq_f32::<1>(c[1][2], vb2, va0123);
            c[1][3] = vfmaq_laneq_f32::<1>(c[1][3], vb3, va0123);

            c[2][0] = vfmaq_laneq_f32::<2>(c[2][0], vb0, va0123);
            c[2][1] = vfmaq_laneq_f32::<2>(c[2][1], vb1, va0123);
            c[2][2] = vfmaq_laneq_f32::<2>(c[2][2], vb2, va0123);
            c[2][3] = vfmaq_laneq_f32::<2>(c[2][3], vb3, va0123);

            c[3][0] = vfmaq_laneq_f32::<3>(c[3][0], vb0, va0123);
            c[3][1] = vfmaq_laneq_f32::<3>(c[3][1], vb1, va0123);
            c[3][2] = vfmaq_laneq_f32::<3>(c[3][2], vb2, va0123);
            c[3][3] = vfmaq_laneq_f32::<3>(c[3][3], vb3, va0123);

            c[4][0] = vfmaq_lane_f32::<0>(c[4][0], vb0, va45);
            c[4][1] = vfmaq_lane_f32::<0>(c[4][1], vb1, va45);
            c[4][2] = vfmaq_lane_f32::<0>(c[4][2], vb2, va45);
            c[4][3] = vfmaq_lane_f32::<0>(c[4][3], vb3, va45);

            c[5][0] = vfmaq_lane_f32::<1>(c[5][0], vb0, va45);
            c[5][1] = vfmaq_lane_f32::<1>(c[5][1], vb1, va45);
            c[5][2] = vfmaq_lane_f32::<1>(c[5][2], vb2, va45);
            c[5][3] = vfmaq_lane_f32::<1>(c[5][3], vb3, va45);

            a_ptr = a_ptr.add(MR);
            b_ptr = b_ptr.add(NR);
        }

        if apply_epilogue {
            for (r, crow) in c.iter_mut().enumerate().take(m_rem) {
                if let Some(bp) = bias_ptr {
                    let bv = vdupq_n_f32(*bp.add(r));
                    crow[0] = vaddq_f32(crow[0], bv);
                    crow[1] = vaddq_f32(crow[1], bv);
                    crow[2] = vaddq_f32(crow[2], bv);
                    crow[3] = vaddq_f32(crow[3], bv);
                }
                if activation != ConvActivation::None {
                    crow[0] = crate::ops::conv2d::apply_act_neon(crow[0], activation);
                    crow[1] = crate::ops::conv2d::apply_act_neon(crow[1], activation);
                    crow[2] = crate::ops::conv2d::apply_act_neon(crow[2], activation);
                    crow[3] = crate::ops::conv2d::apply_act_neon(crow[3], activation);
                }
            }
        }

        if n_rem == NR {
            for (r, crow) in c.iter().enumerate().take(m_rem) {
                let row_p = c_ptr.add(r * c_stride);
                vst1q_f32(row_p, crow[0]);
                vst1q_f32(row_p.add(4), crow[1]);
                vst1q_f32(row_p.add(8), crow[2]);
                vst1q_f32(row_p.add(12), crow[3]);
            }
        } else {
            let mut buf = [0.0f32; MR * NR];
            for (r, crow) in c.iter().enumerate().take(m_rem) {
                let bp = buf.as_mut_ptr().add(r * NR);
                vst1q_f32(bp, crow[0]);
                vst1q_f32(bp.add(4), crow[1]);
                vst1q_f32(bp.add(8), crow[2]);
                vst1q_f32(bp.add(12), crow[3]);
                std::ptr::copy_nonoverlapping(bp, c_ptr.add(r * c_stride), n_rem);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn conv2d_1x1_packed_neon(
    batch_size: usize,
    in_slice: &[f32],
    packed: &PackedConv1x1Weight,
    bias_slice: Option<&[f32]>,
    activation: ConvActivation,
    accum: crate::ops::Accum,
    out_spatial: usize,
    out_slice: &mut [f32],
) {
    let m = packed.m;
    let k = packed.k;
    let n = out_spatial;
    let m_panels = m.div_ceil(MR);
    let total_n_panels = n.div_ceil(NR);
    let flops = 2 * m * k * n;
    let num_threads = crate::tensor::parallel_degree(flops, 4_000_000);
    let pack_b_stride_max = k.min(KC);

    let run_range = |b_in_ptr: *const f32,
                     b_out_ptr: *mut f32,
                     np_start: usize,
                     np_end: usize,
                     mp_start: usize,
                     mp_end: usize| {
        let mut pack_b = crate::tensor::acquire_buffer(NP_BLK * pack_b_stride_max * NR);
        #[allow(clippy::uninit_vec)]
        unsafe {
            pack_b.set_len(NP_BLK * pack_b_stride_max * NR);
        }

        for np_blk in (np_start..np_end).step_by(NP_BLK) {
            let n_p_cnt = (np_end - np_blk).min(NP_BLK);

            for (kb_idx, &kb_off) in packed.kb_offsets.iter().enumerate() {
                let kb = kb_idx * KC;
                let kc = (k - kb).min(KC);
                let load_c = kb > 0 || matches!(accum, crate::ops::Accum::Add);
                let apply_epilogue = kb + kc == k;
                let strip_stride = kc * NR;

                for j in 0..n_p_cnt {
                    let col_start = (np_blk + j) * NR;
                    let actual_w = (n - col_start).min(NR);
                    unsafe {
                        pack_b_panel_16_neon(
                            b_in_ptr.add(kb * n + col_start),
                            n,
                            kc,
                            actual_w,
                            pack_b.as_mut_ptr().add(j * strip_stride),
                        );
                    }
                }

                for mp in mp_start..mp_end {
                    let oc_start = mp * MR;
                    let m_rem = (m - oc_start).min(MR);
                    let a_panel = unsafe { packed.data.as_ptr().add(kb_off + mp * kc * MR) };
                    let b_row_ptr = bias_slice.map(|bs| unsafe { bs.as_ptr().add(oc_start) });

                    for j in 0..n_p_cnt {
                        let col_start = (np_blk + j) * NR;
                        let n_rem = (n - col_start).min(NR);
                        unsafe {
                            kernel_6x16_neon(
                                kc,
                                a_panel,
                                pack_b.as_ptr().add(j * strip_stride),
                                b_out_ptr.add(oc_start * n + col_start),
                                n,
                                m_rem,
                                n_rem,
                                load_c,
                                apply_epilogue,
                                b_row_ptr,
                                activation,
                            );
                        }
                    }
                }
            }
        }

        crate::tensor::release_buffer(pack_b);
    };

    for b in 0..batch_size {
        let in_b_off = b * k * n;
        let out_b_off = b * m * n;
        let in_ptr_usize = unsafe { in_slice.as_ptr().add(in_b_off) } as usize;
        let out_ptr_usize = unsafe { out_slice.as_mut_ptr().add(out_b_off) } as usize;

        if num_threads > 1 && total_n_panels >= 2 {
            let eff_t = num_threads.min(total_n_panels);
            let base = total_n_panels / eff_t;
            let extra = total_n_panels % eff_t;
            (0..eff_t).into_par_iter().for_each(|tid| {
                let np_start = tid * base + tid.min(extra);
                let count = base + usize::from(tid < extra);
                run_range(
                    in_ptr_usize as *const f32,
                    out_ptr_usize as *mut f32,
                    np_start,
                    np_start + count,
                    0,
                    m_panels,
                );
            });
        } else if num_threads > 1 && m_panels >= 4 {
            let eff_t = num_threads.min(m_panels);
            let base = m_panels / eff_t;
            let extra = m_panels % eff_t;
            (0..eff_t).into_par_iter().for_each(|tid| {
                let mp_start = tid * base + tid.min(extra);
                let count = base + usize::from(tid < extra);
                run_range(
                    in_ptr_usize as *const f32,
                    out_ptr_usize as *mut f32,
                    0,
                    total_n_panels,
                    mp_start,
                    mp_start + count,
                );
            });
        } else {
            run_range(
                in_ptr_usize as *const f32,
                out_ptr_usize as *mut f32,
                0,
                total_n_panels,
                0,
                m_panels,
            );
        }
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn conv2d_1x1_packed_scalar(
    batch_size: usize,
    in_slice: &[f32],
    packed: &PackedConv1x1Weight,
    bias_slice: Option<&[f32]>,
    activation: ConvActivation,
    accum: crate::ops::Accum,
    out_spatial: usize,
    out_slice: &mut [f32],
) {
    let m = packed.m;
    let k = packed.k;
    let n = out_spatial;
    let m_panels = m.div_ceil(MR);

    for b in 0..batch_size {
        let in_b_off = b * k * n;
        let out_b_off = b * m * n;
        if matches!(accum, crate::ops::Accum::Replace) {
            out_slice[out_b_off..out_b_off + m * n].fill(0.0);
        }

        for (kb_idx, &kb_off) in packed.kb_offsets.iter().enumerate() {
            let kb = kb_idx * KC;
            let kc = (k - kb).min(KC);
            let apply_epilogue = kb + kc == k;

            for mp in 0..m_panels {
                let oc_start = mp * MR;
                let m_rem = (m - oc_start).min(MR);
                let a_panel = &packed.data[kb_off + mp * kc * MR..kb_off + (mp + 1) * kc * MR];

                for r in 0..m_rem {
                    let oc = oc_start + r;
                    let bias_val = bias_slice.map(|bs| bs[oc]).unwrap_or(0.0);
                    let out_row = &mut out_slice[out_b_off + oc * n..out_b_off + (oc + 1) * n];

                    for p in 0..kc {
                        let a_val = a_panel[p * MR + r];
                        let in_row = &in_slice[in_b_off + (kb + p) * n..in_b_off + (kb + p + 1) * n];
                        for (dst, &x) in out_row.iter_mut().zip(in_row.iter()) {
                            *dst += a_val * x;
                        }
                    }

                    if apply_epilogue {
                        for dst in out_row.iter_mut() {
                            *dst = apply_conv_activation(*dst + bias_val, activation);
                        }
                    }
                }
            }
        }
    }
}

/// Execute a `1×1` Conv2d using load-time pre-packed Panel-A weights with optional bias,
/// activation, and `Accum::Add` residual accumulation fused into the microkernel epilogue.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_1x1_packed(
    input: &Tensor,
    packed: &PackedConv1x1Weight,
    bias: Option<&Tensor>,
    activation: ConvActivation,
    accum: crate::ops::Accum,
    out_slice: &mut [f32],
) -> Result<()> {
    if input.ndim() != 4 {
        return Err(OcrError::OperatorError {
            op: "Conv2d".into(),
            msg: format!("Expected 4D input tensor, got ndim={}", input.ndim()),
        });
    }
    let [batch_size, in_channels, in_h, in_w] = [
        input.shape()[0],
        input.shape()[1],
        input.shape()[2],
        input.shape()[3],
    ];
    if in_channels != packed.k {
        return Err(OcrError::OperatorError {
            op: "Conv2d".into(),
            msg: format!(
                "Packed Conv1x1 input channels ({}) do not match weight ({})",
                in_channels, packed.k
            ),
        });
    }
    let out_spatial = in_h * in_w;
    let expected_out = batch_size * packed.m * out_spatial;
    if out_slice.len() != expected_out {
        return Err(OcrError::OperatorError {
            op: "Conv2d".into(),
            msg: format!(
                "Packed Conv1x1 output buffer len ({}) does not match expected ({})",
                out_slice.len(),
                expected_out
            ),
        });
    }
    if let Some(b) = bias
        && b.numel() != packed.m
    {
        return Err(OcrError::OperatorError {
            op: "Conv2d".into(),
            msg: format!(
                "Bias length ({}) must match out_channels ({})",
                b.numel(),
                packed.m
            ),
        });
    }

    let in_cont_holder;
    let in_slice = if input.is_contiguous() {
        input.as_slice()
    } else {
        in_cont_holder = input.to_contiguous();
        in_cont_holder.as_slice()
    };
    let bias_cont_holder;
    let bias_slice: Option<&[f32]> = match bias {
        Some(b) => {
            if b.is_contiguous() {
                Some(b.as_slice())
            } else {
                bias_cont_holder = b.to_contiguous();
                Some(bias_cont_holder.as_slice())
            }
        }
        None => None,
    };

    #[cfg(target_arch = "x86_64")]
    if crate::ops::avx2_fma_enabled() {
        conv2d_1x1_packed_avx2(
            batch_size,
            in_slice,
            packed,
            bias_slice,
            activation,
            accum,
            out_spatial,
            out_slice,
        );
        return Ok(());
    }

    #[cfg(target_arch = "aarch64")]
    {
        conv2d_1x1_packed_neon(
            batch_size,
            in_slice,
            packed,
            bias_slice,
            activation,
            accum,
            out_spatial,
            out_slice,
        );
        Ok(())
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        conv2d_1x1_packed_scalar(
            batch_size,
            in_slice,
            packed,
            bias_slice,
            activation,
            accum,
            out_spatial,
            out_slice,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Conv2dParams, conv2d};

    fn make_data(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (i as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add(seed.wrapping_mul(1013904223))
                    >> 8;
                ((h % 2003) as f32 / 1000.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn packed_conv1x1_matches_reference_across_shapes_and_activations() {
        let cases = [
            // (batch, m, k, h, w) covering tail MR (not /6), tail NR (not /16), k < KC, k > KC, n <= 16
            (1usize, 19usize, 29usize, 5usize, 7usize),     // m%6=1, n=35 (n%16=3), k < KC
            (2usize, 24usize, 64usize, 3usize, 16usize),    // batch=2, exact MR/NR
            (1usize, 384usize, 768usize, 3usize, 13usize),  // k=768 > KC (2 kb blocks), n=39
            (1usize, 37usize, 400usize, 1usize, 11usize),   // m%6=1, k > KC, n=11 < 16 (m-split path)
        ];
        let activations = [
            ConvActivation::None,
            ConvActivation::Relu,
            ConvActivation::HardSigmoid {
                alpha: 0.2,
                beta: 0.5,
            },
            ConvActivation::HardSwish,
            ConvActivation::Gelu,
        ];

        for &(batch, m, k, h, w) in &cases {
            let x = Tensor::from_vec(&[batch, k, h, w], make_data(batch * k * h * w, 1)).unwrap();
            let weight = Tensor::from_vec(&[m, k, 1, 1], make_data(m * k, 2)).unwrap();
            let bias = Tensor::from_vec(&[m], make_data(m, 3)).unwrap();
            let packed = PackedConv1x1Weight::from_weight(&weight).expect("pack weight");

            for &act in &activations {
                for with_bias in [true, false] {
                    let b_opt = with_bias.then_some(&bias);
                    let params = Conv2dParams {
                        activation: act,
                        ..Default::default()
                    };
                    let want = conv2d(&x, &weight, b_opt, &params).unwrap();
                    let mut got = vec![0.0f32; batch * m * h * w];
                    conv2d_1x1_packed(
                        &x,
                        &packed,
                        b_opt,
                        act,
                        crate::ops::Accum::Replace,
                        &mut got,
                    )
                    .unwrap();

                    for (i, (&g, &w_val)) in got.iter().zip(want.as_slice()).enumerate() {
                        let diff = (g - w_val).abs();
                        assert!(
                            diff <= 1e-4,
                            "Replace mismatch ({batch},{m},{k},{h}x{w}) act={act:?} bias={with_bias} idx={i}: got={g}, want={w_val}"
                        );
                    }
                }
            }

            // Verify Accum::Add fused residual accumulation
            let init_res = make_data(batch * m * h * w, 4);
            let params_none = Conv2dParams::default();
            let conv_out = conv2d(&x, &weight, Some(&bias), &params_none).unwrap();
            let mut got_add = init_res.clone();
            conv2d_1x1_packed(
                &x,
                &packed,
                Some(&bias),
                ConvActivation::None,
                crate::ops::Accum::Add,
                &mut got_add,
            )
            .unwrap();

            for (i, ((&g, &c), &r)) in got_add
                .iter()
                .zip(conv_out.as_slice())
                .zip(init_res.iter())
                .enumerate()
            {
                let want = c + r;
                let diff = (g - want).abs();
                assert!(
                    diff <= 1e-4,
                    "Add mismatch ({batch},{m},{k},{h}x{w}) idx={i}: got={g}, want={want}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_conv1x1_avx2_matches_scalar() {
        let x = Tensor::from_vec(&[1, 390, 3, 25], make_data(390 * 75, 5)).unwrap();
        let weight = Tensor::from_vec(&[29, 390, 1, 1], make_data(29 * 390, 6)).unwrap();
        let bias = Tensor::from_vec(&[29], make_data(29, 7)).unwrap();
        let packed = PackedConv1x1Weight::from_weight(&weight).unwrap();

        let mut got_avx2 = vec![0.0f32; 29 * 75];
        let mut got_scalar = vec![0.0f32; 29 * 75];

        crate::ops::simd::with_avx2_override(true, || {
            conv2d_1x1_packed(
                &x,
                &packed,
                Some(&bias),
                ConvActivation::Gelu,
                crate::ops::Accum::Replace,
                &mut got_avx2,
            )
            .unwrap();
        });
        crate::ops::simd::with_avx2_override(false, || {
            conv2d_1x1_packed(
                &x,
                &packed,
                Some(&bias),
                ConvActivation::Gelu,
                crate::ops::Accum::Replace,
                &mut got_scalar,
            )
            .unwrap();
        });

        for (i, (&a, &s)) in got_avx2.iter().zip(got_scalar.iter()).enumerate() {
            assert!(
                (a - s).abs() <= 1e-4,
                "AVX2 vs scalar mismatch at {i}: avx2={a}, scalar={s}"
            );
        }
    }
}
