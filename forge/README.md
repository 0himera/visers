# Visers Nano — Python Forge

Reference PyTorch architecture, `Conv+BN` folding, and `VSN1` (`W8` int8) binary exporter for `visers-nano`.

## Requirements

- `torch >= 2.2`
- `timm >= 1.0`
- `numpy`

## Export a trained checkpoint to `weights/nano_v1.bin`

```bash
python forge/export_vsn1.py --checkpoint /path/to/nano-folded-w8-best.pt --out weights/nano_v1.bin
```

## Export visers-stellate

Run the trained model with the reference checkout’s Forge interpreter. The exporter
reads the checkpoint, checks that every decoded tensor equals the audit quantizer’s
tensor, and regenerates both PyTorch references. The optional final flag also runs
the held-out v6 retrieval evaluation for the fused and invariant embeddings.
Use `--verify-native` with an importable build of `visers.stellate` to score the
Rust engine on the same images and check both selection scores against FP32.

```bash
../visers/forge/.venv/bin/python -B forge/export_stellate.py --visers ../visers --verify-test
```

`weights/stellate_v2.bin` uses little-endian VST1. The header contains the magic,
a u32 version (1), and six f32 RGB means and standard deviations. Each Conv2d or
Linear layer starts with four u16 values (input channels, output channels, kernel
width, groups), followed by one f32 scale and one f32 bias per output (two arrays),
then symmetric int8 weights in kernel-Y, kernel-X, group-input, output order.
Linear layers use a 1×1 kernel. The fixed graph ends with the FP32 LayerNorm
weight and bias arrays. The exporter lists all 90 layers in file order.

The four 128×128 P6 frames in `tests/fixtures/stellate/` are canonical validation
images from `artifacts/visers-data-v5/full-view/rgb.npy` in the reference checkout.
The art IDs 12177 and 44854 are rows 2401 and 38374. COCO val2017 IDs 100283
and 357081 are rows 113257 and 115748. Each reference file contains little-endian
f32 values in filename order, then field order (z, z_inv, z_eq, z_style, 16 row-major tokens).


The inspected graph came from timm 1.0.31 and PyTorch 2.15.0. Packed RGB is
divided by 255, centered by (0.485, 0.456, 0.406), and scaled by standard
deviations (0.229, 0.224, 0.225). The 3×3 stem and four 3×3 downsamplers use
stride 2 and padding 1. The stem has ReLU6. Stages contain 2, 2, 8, and 3
blocks. Each block applies dwconv (padding 3), the star gate, g, dwconv2
(padding 3), and a residual addition. The four stage outputs are the feature taps.

The style head takes population variance with correction 0 and computes
`sqrt(var + 1e-5)`. Its affine LayerNorm also uses epsilon 1e-5. The style and
equivariant MLPs use erf-based GELU. Adaptive average pooling maps the last
two stages to 4×4. Token coordinates are x, y in [−1, 1] and their radius.
The equivariant MLP reads channel-major pooled quadrants of the raw token map.
Subspace and per-token L2 normalization use epsilon 1e-12.
