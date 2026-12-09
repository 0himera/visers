use super::{Kernels, Layer, StellateEncoder, StellateOutputs};
use crate::l2_normalize;

// torch.var_mean(correction=0), with epsilon inside the square root. Center the
// second pass to preserve nearly constant channels in large residual activations.
pub(super) fn moments(map: &[f32], c: usize, dst: &mut [f32]) {
    let (mu, sd) = dst.split_at_mut(c);
    let inv_n = 1.0 / (map.len() / c) as f64;
    let mut means = [0.0f64; 96];
    let means = &mut means[..c];
    for pixel in map.chunks_exact(c) {
        for (sum, &x) in means.iter_mut().zip(pixel) {
            *sum += f64::from(x);
        }
    }
    for (m, center) in mu.iter_mut().zip(means.iter_mut()) {
        *center *= inv_n;
        *m = *center as f32;
    }
    let mut squared = [0.0f64; 96];
    for pixel in map.chunks_exact(c) {
        for ((sum, &x), &center) in squared[..c].iter_mut().zip(pixel).zip(means.iter()) {
            let d = f64::from(x) - center;
            *sum += d * d;
        }
    }
    for (v, &sum) in sd.iter_mut().zip(&squared[..c]) {
        *v = ((sum * inv_n) as f32 + 1e-5).sqrt();
    }
}

pub(super) fn pool_previous(map: &[f32], dst: &mut [[f32; 291]; 16]) {
    // Adaptive average pool 8×8 -> 4×4 consists of disjoint 2×2 windows.
    for (i, token) in dst.iter_mut().enumerate() {
        let top_left = (i / 4 * 2 * 8 + i % 4 * 2) * 96;
        for (c, value) in token[..96].iter_mut().enumerate() {
            let j = top_left + c;
            *value = (map[j] + map[j + 96] + map[j + 8 * 96] + map[j + 9 * 96]) * 0.25;
        }
    }
}

fn mlp<K: Kernels>(src: &[f32], layers: &[Layer; 2], dst: &mut [f32]) {
    let mut hidden = [0.0; 128];
    K::project(src, &layers[0], None, &mut hidden);
    for v in &mut hidden {
        // PyTorch GELU(approximate="none").
        *v = 0.5 * *v * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
    K::project(&hidden, &layers[1], None, dst);
    l2_normalize(dst);
}

impl StellateEncoder {
    pub(super) fn heads<K: Kernels>(
        &self,
        style: &mut [f32; 336],
        token_in: &mut [[f32; 291]; 16],
        last: &[f32],
        out: &mut StellateOutputs,
    ) {
        let mean = style.iter().map(|&v| f64::from(v)).sum::<f64>() / 336.0;
        let var = style
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / 336.0;
        let inv_std = 1.0 / (var as f32 + 1e-5).sqrt();
        for ((x, &weight), &bias) in style
            .iter_mut()
            .zip(self.norm_weight.as_slice())
            .zip(self.norm_bias.as_slice())
        {
            *x = (*x - mean as f32) * inv_std * weight + bias;
        }
        mlp::<K>(style, &self.style, &mut out.z_style);

        let mut gap = [0.0; 192];
        // torch.linspace forms the inner points using a step from the nearest endpoint.
        let inner = 1.0_f32 - 2.0_f32 / 3.0;
        let axis = [-1.0, -inner, inner, 1.0];
        for (i, (token, pixel)) in token_in.iter_mut().zip(last.chunks_exact(192)).enumerate() {
            for (sum, &v) in gap.iter_mut().zip(pixel) {
                *sum += v * (1.0 / 16.0);
            }
            token[96..288].copy_from_slice(pixel); // adaptive 4×4 -> 4×4
            let (x, y) = (axis[i % 4], axis[i / 4]);
            token[288..].copy_from_slice(&[x, y, (x * x + y * y).sqrt()]);
        }

        let mut gated = [0.0; 256];
        let mut residual = [0.0; 256];
        K::project(&gap, &self.inv[0], None, &mut gated);
        K::project(&gap, &self.inv[1], None, &mut residual);
        for (v, r) in gated.iter_mut().zip(residual) {
            *v = v.clamp(0.0, 6.0) * r;
        }
        K::project(&gated, &self.inv[2], None, &mut out.z_inv);
        for (v, r) in out.z_inv.iter_mut().zip(residual) {
            *v += r;
        }
        l2_normalize(&mut out.z_inv);

        let mut spatial = [0.0; 16 * 128];
        K::project(
            token_in.as_flattened(),
            &self.token[0],
            Some(&self.token[1]),
            &mut spatial,
        );
        K::project(
            &spatial,
            &self.token[2],
            None,
            out.tokens.as_flattened_mut(),
        );
        // Average raw tokens; the training graph flattens NCHW (channel, quadrant).
        let mut quad = [0.0; 256];
        for (i, token) in out.tokens.iter_mut().enumerate() {
            let q = i / 8 * 2 + i % 4 / 2;
            for (c, &v) in token.iter().enumerate() {
                quad[c * 4 + q] += 0.25 * v;
            }
            l2_normalize(token);
        }
        mlp::<K>(&quad, &self.eq, &mut out.z_eq);

        let factors = out.z_inv.iter().map(|v| v * 0.65_f32.sqrt()).chain(
            out.z_eq
                .iter()
                .chain(&out.z_style)
                .map(|v| v * 0.175_f32.sqrt()),
        );
        for (v, factor) in out.z.iter_mut().zip(factors) {
            *v = factor;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_variance_centers_between_adjacent_floats() {
        let map = [100_000_000.0, 100_000_008.0];
        let mut out = [0.0; 2];
        moments(&map, 1, &mut out);
        assert_eq!(out, [100_000_000.0, (16.0_f32 + 1e-5).sqrt()]);
    }

    #[test]
    fn spatial_moments_use_population_variance_and_stabilize_constant_channels() {
        let map = [4.0, 100000.0, 4.0, 100002.0, 4.0, 100004.0, 4.0, 100006.0];
        let mut out = [0.0; 4];
        moments(&map, 2, &mut out);
        assert_eq!(
            out,
            [4.0, 100003.0, 1e-5_f32.sqrt(), (5.0_f32 + 1e-5).sqrt()]
        );
    }
}
