use crate::error::Result;
use crate::tensor::{Tensor, acquire_buffer, release_buffer};
use image::{DynamicImage, GenericImageView};
use std::borrow::Cow;

#[inline]
fn triangle_kernel(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0 { 1.0 - ax } else { 0.0 }
}

fn build_triangle_taps(src_len: usize, dst_len: usize) -> (usize, Vec<(usize, usize)>, Vec<f32>) {
    let ratio = src_len as f32 / dst_len as f32;
    let sratio = if ratio < 1.0 { 1.0 } else { ratio };
    let support = 1.0 * sratio;
    let max_taps = (2.0 * support).ceil() as usize + 2;
    let mut spans = Vec::with_capacity(dst_len);
    let mut weights = vec![0.0f32; dst_len * max_taps];

    for dst_i in 0..dst_len {
        let center = (dst_i as f32 + 0.5) * ratio - 0.5;
        let left = (center - support).ceil() as isize;
        let right = (center + support).floor() as isize;
        let left_c = left.clamp(0, src_len as isize - 1) as usize;
        let right_c = right.max(left).clamp(0, src_len as isize - 1) as usize;
        let len = (right_c - left_c + 1).min(max_taps);
        spans.push((left_c, len));

        let mut sum = 0.0f32;
        let w_base = dst_i * max_taps;
        for k in 0..len {
            let src_i = left_c + k;
            let w = triangle_kernel((src_i as f32 - center) / sratio);
            weights[w_base + k] = w;
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for k in 0..len {
                weights[w_base + k] *= inv;
            }
        } else {
            weights[w_base] = 1.0;
        }
    }
    (max_taps, spans, weights)
}

pub struct RecPreprocess {
    pub target_h: u32,
    pub max_w: u32,
}

impl Default for RecPreprocess {
    fn default() -> Self {
        Self {
            target_h: 48,
            max_w: 960,
        }
    }
}

impl RecPreprocess {
    pub fn new(target_h: u32) -> Self {
        Self {
            target_h,
            ..Default::default()
        }
    }

    pub fn with_max_w(target_h: u32, max_w: u32) -> Self {
        Self { target_h, max_w }
    }

    /// Resize a crop to `target_h` while preserving aspect ratio, without padding.
    ///
    /// # Divergence from PaddleOCR — pinned, not fixed
    ///
    /// The reference is `TextRecognizer.resize_norm_img` (PaddleOCR `release/2.7`,
    /// `tools/infer/predict_rec.py`):
    ///
    /// ```python
    /// imgW = int(imgH * max_wh_ratio)          # max_wh_ratio starts at rec_image_shape[2]/imgH
    /// if math.ceil(imgH * ratio) > imgW: resized_w = imgW
    /// else:                                   resized_w = int(math.ceil(imgH * ratio))
    /// padding_im = np.zeros((imgC, imgH, imgW)); padding_im[:, :, 0:resized_w] = resized_image
    /// ```
    ///
    /// Two differences from the above, both currently deliberate:
    ///
    /// 1. **Minimum width.** `max_wh_ratio` is seeded with `rec_image_shape[2] / imgH`, and
    ///    the bundled `models_v6/ppocrv6_rec.yml` sets `RecResizeImg: {image_shape: [3, 48,
    ///    320]}`. So the reference never produces a canvas narrower than 320 px. This stage
    ///    clamps to `[32, max_w]` instead. (The *base* of 48 is correct on both sides — only
    ///    the floor differs.)
    /// 2. **Padding.** The reference always zero-pads on the right to the canvas width; this
    ///    stage emits a tight crop with no padding. That changes the CTC time-step count
    ///    relative to the reference, so a given line can decode differently here.
    ///
    /// Neither has been A/B'd: `tools/compare_rust_onnx.py` feeds both engines a *synthetic*
    /// tensor, so pre-processing is not covered by any harness in this repo. The
    /// `wide_image_respects_max_w` / `extreme_aspect_ratio_saturates_instead_of_overflowing`
    /// tests below pin the current behaviour so a future change has to be deliberate.
    pub fn process(&self, img: &DynamicImage) -> Result<Tensor> {
        let (orig_w, orig_h) = img.dimensions();
        let orig_h = orig_h.max(1);

        // `target_h` is user-controlled (`new` / `with_max_w`); a zero height would make
        // `resize_exact` produce an empty buffer and the pixel loop below index out of
        // bounds, so clamp it to at least one pixel.
        let target_h = self.target_h.max(1);

        // The lower bound (32) must never exceed the upper bound, otherwise
        // `clamp(32, max_w)` panics (reverse interval). `max_w` is user-controlled too.
        let max_w = self.max_w.max(32);

        let aspect_ratio = orig_w as f32 / orig_h as f32;
        // `as u32` saturates on overflow/NaN, so this is already bounded.
        let target_w = ((target_h as f32 * aspect_ratio).ceil() as u32).clamp(32, max_w);

        let rgb_cow = match img {
            DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
            other => Cow::Owned(other.to_rgb8()),
        };
        let src_w = rgb_cow.width().max(1) as usize;
        let src_h = rgb_cow.height().max(1) as usize;
        let src_raw = rgb_cow.as_raw();

        let h = target_h as usize;
        let w = target_w as usize;
        let hw = h * w;
        let mut tensor = Tensor::empty(&[1, 3, h, w]);
        let out = tensor.as_mut_slice();
        let (c0, rest) = out.split_at_mut(hw);
        let (c1, c2) = rest.split_at_mut(hw);

        let inv_127_5 = 1.0 / 127.5f32;

        // Fast path when dimensions match: direct planar normalize without resampling.
        if src_w == w && src_h == h {
            for (i, px) in src_raw.chunks_exact(3).take(hw).enumerate() {
                c0[i] = (px[0] as f32 * inv_127_5) - 1.0;
                c1[i] = (px[1] as f32 * inv_127_5) - 1.0;
                c2[i] = (px[2] as f32 * inv_127_5) - 1.0;
            }
            return Ok(tensor);
        }

        // Separable Triangle resize directly into NCHW normalised f32 planes (zero intermediate RgbImage).
        let (h_taps, h_spans, h_weights) = build_triangle_taps(src_w, w);
        let (v_taps, v_spans, v_weights) = build_triangle_taps(src_h, h);

        let horiz_len = src_h * w * 3;
        let mut horiz = acquire_buffer(horiz_len);
        horiz.resize(horiz_len, 0.0);

        for sy in 0..src_h {
            let src_row = &src_raw[sy * src_w * 3..(sy + 1) * src_w * 3];
            let dst_row = &mut horiz[sy * w * 3..(sy + 1) * w * 3];
            let (hc0, hrest) = dst_row.split_at_mut(w);
            let (hc1, hc2) = hrest.split_at_mut(w);

            for ox in 0..w {
                let (left, len) = h_spans[ox];
                let w_slice = &h_weights[ox * h_taps..ox * h_taps + len];
                let mut r_acc = 0.0f32;
                let mut g_acc = 0.0f32;
                let mut b_acc = 0.0f32;
                let mut p_off = left * 3;
                for &wt in w_slice {
                    r_acc += src_row[p_off] as f32 * wt;
                    g_acc += src_row[p_off + 1] as f32 * wt;
                    b_acc += src_row[p_off + 2] as f32 * wt;
                    p_off += 3;
                }
                hc0[ox] = r_acc;
                hc1[ox] = g_acc;
                hc2[ox] = b_acc;
            }
        }

        let row_stride = w * 3;
        for oy in 0..h {
            let (top, len) = v_spans[oy];
            let w_slice = &v_weights[oy * v_taps..oy * v_taps + len];
            let out_off = oy * w;
            let o0 = &mut c0[out_off..out_off + w];
            let o1 = &mut c1[out_off..out_off + w];
            let o2 = &mut c2[out_off..out_off + w];

            o0.fill(0.0);
            o1.fill(0.0);
            o2.fill(0.0);

            for (k, &wt) in w_slice.iter().enumerate() {
                let sy = top + k;
                let h_row = &horiz[sy * row_stride..(sy + 1) * row_stride];
                let hr0 = &h_row[0..w];
                let hr1 = &h_row[w..2 * w];
                let hr2 = &h_row[2 * w..3 * w];
                #[cfg(target_arch = "aarch64")]
                let mut ox = {
                    use std::arch::aarch64::*;
                    let mut x = 0;
                    unsafe {
                        let vwt = vdupq_n_f32(wt);
                        while x + 4 <= w {
                            vst1q_f32(
                                o0.as_mut_ptr().add(x),
                                vfmaq_f32(vld1q_f32(o0.as_ptr().add(x)), vld1q_f32(hr0.as_ptr().add(x)), vwt),
                            );
                            vst1q_f32(
                                o1.as_mut_ptr().add(x),
                                vfmaq_f32(vld1q_f32(o1.as_ptr().add(x)), vld1q_f32(hr1.as_ptr().add(x)), vwt),
                            );
                            vst1q_f32(
                                o2.as_mut_ptr().add(x),
                                vfmaq_f32(vld1q_f32(o2.as_ptr().add(x)), vld1q_f32(hr2.as_ptr().add(x)), vwt),
                            );
                            x += 4;
                        }
                    }
                    x
                };
                #[cfg(not(target_arch = "aarch64"))]
                let mut ox = 0;
                while ox < w {
                    o0[ox] += hr0[ox] * wt;
                    o1[ox] += hr1[ox] * wt;
                    o2[ox] += hr2[ox] * wt;
                    ox += 1;
                }
            }

            #[cfg(target_arch = "aarch64")]
            let mut ox = {
                use std::arch::aarch64::*;
                let mut x = 0;
                unsafe {
                    let vinv = vdupq_n_f32(inv_127_5);
                    let vone = vdupq_n_f32(-1.0);
                    while x + 4 <= w {
                        vst1q_f32(
                            o0.as_mut_ptr().add(x),
                            vfmaq_f32(vone, vld1q_f32(o0.as_ptr().add(x)), vinv),
                        );
                        vst1q_f32(
                            o1.as_mut_ptr().add(x),
                            vfmaq_f32(vone, vld1q_f32(o1.as_ptr().add(x)), vinv),
                        );
                        vst1q_f32(
                            o2.as_mut_ptr().add(x),
                            vfmaq_f32(vone, vld1q_f32(o2.as_ptr().add(x)), vinv),
                        );
                        x += 4;
                    }
                }
                x
            };
            #[cfg(not(target_arch = "aarch64"))]
            let mut ox = 0;
            while ox < w {
                o0[ox] = o0[ox] * inv_127_5 - 1.0;
                o1[ox] = o1[ox] * inv_127_5 - 1.0;
                o2[ox] = o2[ox] * inv_127_5 - 1.0;
                ox += 1;
            }
        }

        release_buffer(horiz);
        Ok(tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32) -> DynamicImage {
        DynamicImage::ImageRgb8(image::RgbImage::from_pixel(w, h, image::Rgb([128, 64, 32])))
    }

    #[test]
    fn max_w_below_lower_bound_does_not_panic() {
        // `with_max_w(_, 8)` used to build the reverse interval `clamp(32, 8)` -> panic.
        let p = RecPreprocess::with_max_w(48, 8);
        let t = p.process(&solid(100, 10)).expect("process ok");
        assert_eq!(t.shape(), &[1, 3, 48, 32]);
    }

    #[test]
    fn zero_target_h_is_clamped_to_one() {
        let p = RecPreprocess::with_max_w(0, 960);
        let t = p.process(&solid(64, 64)).expect("process ok");
        assert_eq!(t.shape(), &[1, 3, 1, 32]);
    }

    #[test]
    fn wide_image_respects_max_w() {
        let p = RecPreprocess::with_max_w(48, 200);
        let t = p.process(&solid(1000, 10)).expect("process ok");
        assert_eq!(t.shape()[3], 200);
    }

    #[test]
    fn extreme_aspect_ratio_saturates_instead_of_overflowing() {
        let p = RecPreprocess::with_max_w(48, 960);
        let t = p.process(&solid(65_000, 1)).expect("process ok");
        assert_eq!(t.shape(), &[1, 3, 48, 960]);
    }

    /// Pins the 32-px floor, which is where this stage diverges from the reference's 320
    /// (see the note on `process`). The shipped `rec_image_shape` is `[3, 48, 320]`, so
    /// PaddleOCR would never emit a canvas narrower than 320.
    #[test]
    fn floor_is_32_not_the_reference_320() {
        let p = RecPreprocess::with_max_w(48, 960);
        // aspect 0.5 -> 48 * 0.5 = 24, floored to 32 here; the reference would use 320.
        let t = p.process(&solid(50, 100)).expect("process ok");
        assert_eq!(t.shape(), &[1, 3, 48, 32]);
    }

    /// There is no right padding: the tensor width *is* the resized width, unlike the
    /// reference which zero-pads up to the canvas width. See the note on `process`.
    #[test]
    fn output_is_a_tight_crop_with_no_padding() {
        let p = RecPreprocess::with_max_w(48, 960);
        // A black image: every column must be the normalised black value, with no trailing
        // run of mid-grey (127.5 -> 0.0) padding as the reference would produce.
        let t = p
            .process(&DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                400,
                40,
                image::Rgb([0, 0, 0]),
            )))
            .expect("process ok");
        assert_eq!(t.shape(), &[1, 3, 48, 480]);
        let out = t.as_slice();
        let last_plane = 2 * 48 * 480;
        for i in 0..480 {
            assert!(
                (out[last_plane + i] - (-1.0)).abs() < 1e-6,
                "column {i} is not content: {}",
                out[last_plane + i]
            );
        }
    }
}
