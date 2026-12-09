//! Fixed 128×128 inference graph for the trained StarFactoredNano.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2;
mod heads;
mod scalar;
mod weights;

use std::{cell::RefCell, sync::OnceLock};

use crate::{AlignedF32, RGB_BYTES, RGB_SIDE};
use scalar::Scalar;

include!(concat!(env!("OUT_DIR"), "/stellate_model.rs"));

/// Size of the baked, unsliced stellate-v1 model in bytes.
pub const STELLATE_BAKED_BYTES_LEN: usize = STELLATE_BAKED_BYTES.0.len();

/// Whether the Stellate weights were present at build time.
pub const STELLATE_BAKED_AVAILABLE: bool = STELLATE_BAKED_BYTES_LEN != 0;

const STAGES: [(usize, usize); 4] = [(24, 2), (48, 2), (96, 8), (192, 3)];
const FEATURE_FLOATS: usize = 32 * 32 * 24;
const EXPANDED_FLOATS: usize = 64 * 64 * 32;
const PATCH_PIXELS: usize = 16;
const PATCH_FLOATS: usize = PATCH_PIXELS * 9 * 96;
const STAGGER: usize = 16;

/// Fused embedding, unit-length subspaces, and row-major 4×4 unit-length tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct StellateOutputs {
    pub z: [f32; 384],
    pub z_inv: [f32; 256],
    pub z_eq: [f32; 64],
    pub z_style: [f32; 64],
    pub tokens: [[f32; 64]; 16],
}

impl Default for StellateOutputs {
    fn default() -> Self {
        Self {
            z: [0.0; 384],
            z_inv: [0.0; 256],
            z_eq: [0.0; 64],
            z_style: [0.0; 64],
            tokens: [[0.0; 64]; 16],
        }
    }
}

/// One 64-byte-aligned activation arena per concurrent inference.
pub struct StellateWorkspace {
    arena: AlignedF32,
}

struct Layer {
    // Reduction dimension (includes spatial taps for a convolution).
    inputs: usize,
    outputs: usize,
    weights: AlignedF32,
    bias: AlignedF32,
}

struct Block {
    dw: Layer,
    f1: Layer,
    f2: Layer,
    g: Layer,
    dw2: Layer,
}

struct Stage {
    down: Layer,
    blocks: Vec<Block>,
}

/// StarNet-S1 backbone and the trained invariant, equivariant, style and spatial heads.
pub struct StellateEncoder {
    norm_lut: [[f32; 256]; 3],
    stem: Layer,
    stages: Vec<Stage>,
    inv: [Layer; 3],
    token: [Layer; 3],
    style: [Layer; 2],
    eq: [Layer; 2],
    norm_weight: AlignedF32,
    norm_bias: AlignedF32,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    use_avx2: bool,
}

trait Kernels {
    // Each input pixel is an independent affine projection. With two layers,
    // fuse ReLU6(first) * second before storing a single expanded activation.
    fn project(src: &[f32], first: &Layer, second: Option<&Layer>, dst: &mut [f32]);
    fn depthwise(
        src: &[f32],
        side: usize,
        layer: &Layer,
        dst: &mut [f32],
        add: bool,
        scratch: &mut [f32],
    );
}

impl StellateEncoder {
    pub fn baked() -> Result<Self, &'static str> {
        if !STELLATE_BAKED_AVAILABLE {
            return Err("stellate_v1.bin was not baked at build time");
        }
        Self::from_bytes(&STELLATE_BAKED_BYTES.0)
    }

    pub fn workspace(&self) -> StellateWorkspace {
        StellateWorkspace {
            arena: AlignedF32::zeros(
                FEATURE_FLOATS + RGB_BYTES + EXPANDED_FLOATS + PATCH_FLOATS + 3 * STAGGER,
            ),
        }
    }

    pub fn backend(&self) -> &'static str {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if self.use_avx2 {
            return "avx2+fma";
        }
        "scalar"
    }

    /// Encode a packed 128×128 RGB frame into caller-owned outputs, with no heap allocations.
    pub fn encode_rgb(
        &self,
        rgb: &[u8],
        ws: &mut StellateWorkspace,
        out: &mut StellateOutputs,
    ) -> Result<(), &'static str> {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if self.use_avx2 {
            if rgb.len() != RGB_BYTES {
                return Err("stellate-v1 expects 128x128x3 RGB bytes");
            }
            // SAFETY: from_bytes checked CPU support and validated the complete graph.
            let _guard = unsafe { crate::avx2::FtzDazGuard::new() };
            self.run::<avx2::Avx2>(rgb, ws, out);
            return Ok(());
        }
        self.encode_rgb_scalar(rgb, ws, out)
    }

    /// Portable reference implementation of the complete folded W8 graph.
    pub fn encode_rgb_scalar(
        &self,
        rgb: &[u8],
        ws: &mut StellateWorkspace,
        out: &mut StellateOutputs,
    ) -> Result<(), &'static str> {
        if rgb.len() != RGB_BYTES {
            return Err("stellate-v1 expects 128x128x3 RGB bytes");
        }
        self.run::<Scalar>(rgb, ws, out);
        Ok(())
    }

    fn run<K: Kernels>(&self, rgb: &[u8], ws: &mut StellateWorkspace, out: &mut StellateOutputs) {
        let (mut current, rest) = ws.arena.as_mut_slice().split_at_mut(FEATURE_FLOATS);
        let (mut tmp, rest) = rest[STAGGER..].split_at_mut(RGB_BYTES);
        let (expanded, rest) = rest[STAGGER..].split_at_mut(EXPANDED_FLOATS);
        let patches = &mut rest[STAGGER..];

        for (pixel, dst) in rgb.chunks_exact(3).zip(tmp.chunks_exact_mut(3)) {
            for c in 0..3 {
                dst[c] = self.norm_lut[c][pixel[c] as usize];
            }
        }
        downsample::<K>(tmp, RGB_SIDE, &self.stem, patches, expanded);
        for v in expanded.iter_mut() {
            *v = v.clamp(0.0, 6.0);
        }

        let mut moments = [0.0; 336];
        let mut moment_offset = 0;
        let mut token_inputs = [[0.0; 291]; 16];
        let mut side = 64;
        for (index, stage) in self.stages.iter().enumerate() {
            if index == 0 {
                downsample::<K>(expanded, side, &stage.down, patches, current);
            } else {
                downsample::<K>(current, side, &stage.down, patches, tmp);
                std::mem::swap(&mut current, &mut tmp);
            }
            side /= 2;
            let c = stage.down.outputs;
            let n = side * side * c;
            for block in &stage.blocks {
                K::depthwise(
                    &current[..n],
                    side,
                    &block.dw,
                    &mut tmp[..n],
                    false,
                    expanded,
                );
                K::project(
                    &tmp[..n],
                    &block.f1,
                    Some(&block.f2),
                    &mut expanded[..4 * n],
                );
                K::project(&expanded[..4 * n], &block.g, None, &mut tmp[..n]);
                K::depthwise(
                    &tmp[..n],
                    side,
                    &block.dw2,
                    &mut current[..n],
                    true,
                    expanded,
                );
            }
            if index < 3 {
                heads::moments(
                    &current[..n],
                    c,
                    &mut moments[moment_offset..moment_offset + 2 * c],
                );
                moment_offset += 2 * c;
            }
            if index == 2 {
                heads::pool_previous(&current[..n], &mut token_inputs);
            }
        }
        self.heads::<K>(&mut moments, &mut token_inputs, &current[..16 * 192], out);
    }
}

// Lower only 16 stride-two 3×3 patches at a time. Both paths reuse their pointwise
// projection kernel. Padding is zero in normalized activation space.
fn downsample<K: Kernels>(
    src: &[f32],
    side: usize,
    layer: &Layer,
    patches: &mut [f32],
    dst: &mut [f32],
) {
    let ci = layer.inputs / 9;
    let width = side / 2;
    let pixels = width * width;
    for start in (0..pixels).step_by(PATCH_PIXELS) {
        let n = PATCH_PIXELS.min(pixels - start);
        let buf = &mut patches[..n * layer.inputs];
        for (pixel, patch) in (start..start + n).zip(buf.chunks_exact_mut(layer.inputs)) {
            let y = 2 * (pixel / width);
            let x = 2 * (pixel % width);
            for (ky, row) in patch.chunks_exact_mut(3 * ci).enumerate() {
                let iy = (y + ky).wrapping_sub(1);
                if iy >= side {
                    row.fill(0.0);
                } else if x == 0 {
                    row[..ci].fill(0.0);
                    row[ci..].copy_from_slice(&src[iy * side * ci..(iy * side + 2) * ci]);
                } else {
                    let start = (iy * side + x - 1) * ci;
                    row.copy_from_slice(&src[start..start + 3 * ci]);
                }
            }
        }
        K::project(
            buf,
            layer,
            None,
            &mut dst[start * layer.outputs..(start + n) * layer.outputs],
        );
    }
}

static BAKED: OnceLock<Result<StellateEncoder, &'static str>> = OnceLock::new();
pub(crate) fn baked_encoder() -> Result<&'static StellateEncoder, &'static str> {
    BAKED
        .get_or_init(StellateEncoder::baked)
        .as_ref()
        .map_err(|&err| err)
}

thread_local! {
    static WORKSPACE: RefCell<Option<StellateWorkspace>> = const { RefCell::new(None) };
}

/// Encode one packed RGB frame using shared weights and a reusable thread-local workspace.
pub fn encode_stellate_single_rgb(rgb: &[u8]) -> Result<StellateOutputs, &'static str> {
    let model = baked_encoder()?;
    let mut out = StellateOutputs::default();
    WORKSPACE.with_borrow_mut(|ws| {
        model.encode_rgb(rgb, ws.get_or_insert_with(|| model.workspace()), &mut out)
    })?;
    Ok(out)
}
