use super::{Kernels, Layer};

pub(super) struct Scalar;

// The eight outputs of a tile use adjacent weights for each input channel.
fn dot(pixel: &[f32], layer: &Layer, oc: usize) -> [f32; 8] {
    let mut acc: [f32; 8] = layer.bias.as_slice()[oc..oc + 8].try_into().unwrap();
    let start = oc * layer.inputs;
    let weights = &layer.weights.as_slice()[start..start + 8 * layer.inputs];
    for (&x, w) in pixel.iter().zip(weights.chunks_exact(8)) {
        for lane in 0..8 {
            acc[lane] += x * w[lane];
        }
    }
    acc
}

impl Kernels for Scalar {
    fn project(src: &[f32], first: &Layer, second: Option<&Layer>, dst: &mut [f32]) {
        for (pixel, output) in src
            .chunks_exact(first.inputs)
            .zip(dst.chunks_exact_mut(first.outputs))
        {
            for (tile, values) in output.chunks_exact_mut(8).enumerate() {
                let mut a = dot(pixel, first, tile * 8);
                if let Some(second) = second {
                    let b = dot(pixel, second, tile * 8);
                    for lane in 0..8 {
                        a[lane] = a[lane].clamp(0.0, 6.0) * b[lane];
                    }
                }
                values.copy_from_slice(&a);
            }
        }
    }

    fn depthwise(
        src: &[f32],
        side: usize,
        layer: &Layer,
        dst: &mut [f32],
        add: bool,
        _scratch: &mut [f32],
    ) {
        let c = layer.outputs;
        for (pixel, output) in dst.chunks_exact_mut(c).enumerate() {
            for (tile, values) in output.chunks_exact_mut(8).enumerate() {
                let oc = tile * 8;
                let mut acc: [f32; 8] = layer.bias.as_slice()[oc..oc + 8].try_into().unwrap();
                for ky in 0..7 {
                    let iy = (pixel / side + ky).wrapping_sub(3);
                    if iy >= side {
                        continue;
                    }
                    for kx in 0..7 {
                        let ix = (pixel % side + kx).wrapping_sub(3);
                        if ix >= side {
                            continue;
                        }
                        let start = (iy * side + ix) * c + oc;
                        let w = oc * 49 + (ky * 7 + kx) * 8;
                        for lane in 0..8 {
                            acc[lane] += src[start + lane] * layer.weights.as_slice()[w + lane];
                        }
                    }
                }
                for lane in 0..8 {
                    values[lane] = if add {
                        values[lane] + acc[lane]
                    } else {
                        acc[lane]
                    };
                }
            }
        }
    }
}
