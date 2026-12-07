//! Channels-last AVX2/FMA kernels. VST1 construction guarantees whole 8-channel
//! weight tiles, and the forward graph supplies disjoint input and output buffers.
use super::{Kernels, Layer};
use core::arch::x86_64::*;

pub(super) struct Avx2;

impl Kernels for Avx2 {
    fn project(src: &[f32], first: &Layer, second: Option<&Layer>, dst: &mut [f32]) {
        debug_assert_eq!(src.len() % first.inputs, 0);
        debug_assert_eq!(dst.len(), src.len() / first.inputs * first.outputs);
        // SAFETY: this backend is dispatched only after runtime AVX2/FMA detection.
        unsafe {
            match second {
                Some(gate) => project::<true>(src, first, gate, dst),
                None => project::<false>(src, first, first, dst),
            }
        }
    }

    fn depthwise(
        src: &[f32],
        side: usize,
        layer: &Layer,
        dst: &mut [f32],
        add: bool,
        scratch: &mut [f32],
    ) {
        let c = layer.outputs;
        let width = side + 6;
        let stride = width * c;
        let pad = &mut scratch[..side * stride];
        // Clip the vertical tap range per row and pad horizontally for branch-free tiles.
        for (row, input) in pad.chunks_exact_mut(stride).zip(src.chunks_exact(side * c)) {
            let (left, row) = row.split_at_mut(3 * c);
            let (data, right) = row.split_at_mut(side * c);
            left.fill(0.0);
            data.copy_from_slice(input);
            right.fill(0.0);
        }
        debug_assert!(side == 4 || side.is_multiple_of(8));
        debug_assert_eq!(src.len(), dst.len());
        debug_assert_eq!(dst.len(), side * side * c);
        // SAFETY: each row is divisible by the selected tile width and has a three-pixel halo.
        unsafe {
            match (add, side == 4) {
                (true, true) => depthwise::<4, true>(pad, side, layer, dst),
                (true, false) => depthwise::<8, true>(pad, side, layer, dst),
                (false, true) => depthwise::<4, false>(pad, side, layer, dst),
                (false, false) => depthwise::<8, false>(pad, side, layer, dst),
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn project<const GATE: bool>(src: &[f32], first: &Layer, second: &Layer, dst: &mut [f32]) {
    let ci = first.inputs;
    let co = first.outputs;
    let pixels = src.len() / ci;
    let mut oc = 0;
    while oc < co {
        // A pair computes either adjacent output tiles, or the two branches of one star tile.
        let pair = GATE || oc + 16 <= co;
        let oc2 = if !GATE && pair { oc + 8 } else { oc };
        let tile = Projection {
            wa: first.weights.as_ptr().add(oc * ci),
            wb: second.weights.as_ptr().add(oc2 * ci),
            ba: _mm256_load_ps(first.bias.as_ptr().add(oc)),
            bb: _mm256_load_ps(second.bias.as_ptr().add(oc2)),
            ci,
            co,
        };
        let output = dst.as_mut_ptr().add(oc);
        if pair {
            tile.pixels::<GATE, true>(src.as_ptr(), output, pixels);
        } else {
            tile.pixels::<false, false>(src.as_ptr(), output, pixels);
        }
        oc += if !GATE && pair { 16 } else { 8 };
    }
}

struct Projection {
    wa: *const f32,
    wb: *const f32,
    ba: __m256,
    bb: __m256,
    ci: usize,
    co: usize,
}

impl Projection {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pixels<const GATE: bool, const PAIR: bool>(
        &self,
        src: *const f32,
        dst: *mut f32,
        n: usize,
    ) {
        let mut i = 0;
        while i + 6 <= n {
            self.tile::<6, GATE, PAIR>(src.add(i * self.ci), dst.add(i * self.co));
            i += 6;
        }
        if i + 4 <= n {
            self.tile::<4, GATE, PAIR>(src.add(i * self.ci), dst.add(i * self.co));
            i += 4;
        }
        if i + 2 <= n {
            self.tile::<2, GATE, PAIR>(src.add(i * self.ci), dst.add(i * self.co));
            i += 2;
        }
        while i < n {
            self.tile::<1, GATE, PAIR>(src.add(i * self.ci), dst.add(i * self.co));
            i += 1;
        }
    }

    // Six pixels × two vectors = twelve independent FMA chains. A broadcast feeds
    // both branches. The nonlinear product is stored directly from registers.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn tile<const P: usize, const GATE: bool, const PAIR: bool>(
        &self,
        src: *const f32,
        dst: *mut f32,
    ) {
        let mut a = [self.ba; P];
        let mut b = [self.bb; P];
        for ic in 0..self.ci {
            let wa = _mm256_load_ps(self.wa.add(ic * 8));
            let wb = if PAIR {
                _mm256_load_ps(self.wb.add(ic * 8))
            } else {
                wa
            };
            for p in 0..P {
                let x = _mm256_set1_ps(*src.add(p * self.ci + ic));
                a[p] = _mm256_fmadd_ps(x, wa, a[p]);
                if PAIR {
                    b[p] = _mm256_fmadd_ps(x, wb, b[p]);
                }
            }
        }
        for p in 0..P {
            let output = dst.add(p * self.co);
            if GATE {
                let relu6 = _mm256_min_ps(
                    _mm256_max_ps(a[p], _mm256_setzero_ps()),
                    _mm256_set1_ps(6.0),
                );
                _mm256_storeu_ps(output, _mm256_mul_ps(relu6, b[p]));
            } else {
                _mm256_storeu_ps(output, a[p]);
                if PAIR {
                    _mm256_storeu_ps(output.add(8), b[p]);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn depthwise<const P: usize, const ADD: bool>(
    pad: &[f32],
    side: usize,
    layer: &Layer,
    dst: &mut [f32],
) {
    let c = layer.outputs;
    for oc in (0..c).step_by(8) {
        let w = layer.weights.as_ptr().add(oc * 49);
        let bias = _mm256_load_ps(layer.bias.as_ptr().add(oc));
        for y in 0..side {
            for x in (0..side).step_by(P) {
                let mut acc = [bias; P];
                for ky in 3usize.saturating_sub(y)..7.min(side + 3 - y) {
                    let row = pad.as_ptr().add(((y + ky - 3) * (side + 6) + x) * c + oc);
                    for kx in 0..7 {
                        let weight = _mm256_load_ps(w.add((ky * 7 + kx) * 8));
                        for (p, value) in acc.iter_mut().enumerate() {
                            *value = _mm256_fmadd_ps(
                                _mm256_loadu_ps(row.add((kx + p) * c)),
                                weight,
                                *value,
                            );
                        }
                    }
                }
                for (p, mut value) in acc.into_iter().enumerate() {
                    let out = dst.as_mut_ptr().add(((y * side + x + p) * c) + oc);
                    if ADD {
                        value = _mm256_add_ps(value, _mm256_loadu_ps(out));
                    }
                    _mm256_storeu_ps(out, value);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{StellateEncoder, StellateOutputs, RGB_BYTES};

    #[test]
    fn inference_restores_callers_mxcsr() {
        let model = StellateEncoder::baked().unwrap();
        let mut ws = model.workspace();
        let mut out = StellateOutputs::default();
        if model.use_avx2 {
            let mut original = 0u32;
            let mut after = 0u32;
            // Keep the host's exception masks and rounding. Exercise a caller with FTZ/DAZ off.
            unsafe {
                core::arch::asm!("stmxcsr [{}]", in(reg) &mut original, options(nostack, preserves_flags));
                let before = original & !0x8040;
                core::arch::asm!("ldmxcsr [{}]", in(reg) &before, options(nostack, preserves_flags));
                let result = model.encode_rgb(&[0; RGB_BYTES], &mut ws, &mut out);
                core::arch::asm!("stmxcsr [{}]", in(reg) &mut after, options(nostack, preserves_flags));
                core::arch::asm!("ldmxcsr [{}]", in(reg) &original, options(nostack, preserves_flags));
                result.unwrap();
                assert_eq!(after, before);
            }
        }
    }
}
