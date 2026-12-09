//! VST1 has a fixed graph. Validate each descriptor before allocating or packing
//! its payload. The SIMD and scalar kernels use the same eight-output weight tiles.
use super::{Block, Layer, Stage, StellateEncoder, STAGES};
use crate::AlignedF32;

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let (data, rest) = self.0.split_at_checked(n).ok_or("truncated VST1 payload")?;
        self.0 = rest;
        Ok(data)
    }

    fn floats(&mut self, n: usize) -> Result<AlignedF32, &'static str> {
        let bytes = self.take(4 * n)?;
        let mut values = AlignedF32::zeros(n);
        for (out, raw) in values.as_mut_slice().iter_mut().zip(bytes.chunks_exact(4)) {
            *out = f32::from_le_bytes(raw.try_into().unwrap());
            if !out.is_finite() {
                return Err("non-finite VST1 parameter");
            }
        }
        Ok(values)
    }

    fn layer(
        &mut self,
        ci: usize,
        co: usize,
        k: usize,
        groups: usize,
    ) -> Result<Layer, &'static str> {
        for expected in [ci, co, k, groups] {
            if usize::from(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) != expected {
                return Err("unexpected VST1 layer shape");
            }
        }
        let inputs = k * k * (ci / groups);
        let scales = self.floats(co)?;
        if scales.as_slice().iter().any(|&s| s <= 0.0) {
            return Err("invalid VST1 scale");
        }
        let bias = self.floats(co)?;
        let q = self.take(inputs * co)?;
        let mut weights = AlignedF32::zeros(q.len());
        for (tile, packed) in weights
            .as_mut_slice()
            .chunks_exact_mut(inputs * 8)
            .enumerate()
        {
            let oc = tile * 8;
            for (dst, row) in packed.chunks_exact_mut(8).zip(q.chunks_exact(co)) {
                for lane in 0..8 {
                    let v = row[oc + lane] as i8;
                    dst[lane] = f32::from(v) * scales.as_slice()[oc + lane];
                    if v == i8::MIN || !dst[lane].is_finite() {
                        return Err("invalid VST1 quantized weight");
                    }
                }
            }
        }
        Ok(Layer {
            inputs,
            outputs: co,
            weights,
            bias,
        })
    }

    fn dense(&mut self, ci: usize, co: usize) -> Result<Layer, &'static str> {
        self.layer(ci, co, 1, 1)
    }
}

impl StellateEncoder {
    /// Load a folded, per-output-channel W8 VST1 (v2) model. Unpacking happens once.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = Reader(bytes);
        if r.take(4)? != b"VST1" || r.take(4)? != 2u32.to_le_bytes() {
            return Err("invalid VST1 header");
        }
        let norm = r.floats(6)?;
        let (mean, std) = norm.as_slice().split_at(3);
        if std.iter().any(|&s| s <= 0.0) {
            return Err("invalid VST1 normalization std");
        }
        let norm_lut =
            std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - mean[c]) / std[c]));
        let stem = r.layer(3, 32, 3, 1)?;
        let mut stages = Vec::with_capacity(STAGES.len());
        let mut ci = 32;
        for (c, depth) in STAGES {
            let down = r.layer(ci, c, 3, 1)?;
            let mut blocks = Vec::with_capacity(depth);
            for _ in 0..depth {
                blocks.push(Block {
                    dw: r.layer(c, c, 7, c)?,
                    f1: r.dense(c, 4 * c)?,
                    f2: r.dense(c, 4 * c)?,
                    g: r.dense(4 * c, c)?,
                    dw2: r.layer(c, c, 7, c)?,
                });
            }
            stages.push(Stage { down, blocks });
            ci = c;
        }
        let model = Self {
            norm_lut,
            stem,
            stages,
            inv: [r.dense(192, 256)?, r.dense(192, 256)?, r.dense(256, 256)?],
            token: [r.dense(291, 128)?, r.dense(291, 128)?, r.dense(128, 64)?],
            style: [r.dense(336, 128)?, r.dense(128, 64)?],
            eq: [r.dense(256, 128)?, r.dense(128, 64)?],
            norm_weight: r.floats(336)?,
            norm_bias: r.floats(336)?,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            use_avx2: is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        };
        if !r.0.is_empty() {
            return Err("trailing VST1 data");
        }
        Ok(model)
    }
}
