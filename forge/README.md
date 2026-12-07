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

```bash
../visers/forge/.venv/bin/python -B forge/export_stellate.py --visers ../visers --verify-test
```

`weights/stellate_v1.bin` uses little-endian VST1. The header contains the magic,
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
