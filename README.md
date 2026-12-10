![Visers banner featuring a prism and a stream of images](assets/banner.webp)

# Visers <a href="https://huggingface.co/0himera/visers-nano"><img align="right" height="24" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg" alt="Visers Nano on Hugging Face"></a>

**Visers** is a Rust CPU inference engine for visual embeddings with native Rust and Python APIs.

Both baked models take `128×128` RGB images and embed their W8 weights directly into the binary with zero steady-state heap allocations:
- **Nano** (`nano-v1`, `489 KiB`): sub-millisecond (**0.400 ms P50**, `2,393 img/s` 1T / `13,155 img/s` 6T) Matryoshka `256D` / `128D` / `64D` visual embedding (`MobileNetV4-Conv-Small-0.50` distilled from `SigLIP2 Base`).
- **Stellate** (`stellate`, `3.00 MiB`, `3.01M` params): **2.712 ms P50** (`362 img/s` 1T / `1,903 img/s` 6T) StarNet-S1 encoder returning a **384D** fused embedding, three normalized subspaces (`z_inv` 256D, `z_eq` 64D, `z_style` 64D), and **16 spatial tokens** (`16×64D`). Dual-teacher distilled (`SigLIP2 Base` + `DINOv2-Small`) with physics, camera geometry, occlusion, and photo-edit post-training.

Visers approach to embedding model weights at compile time was inspired by [`flowercomputers/encoders`](https://github.com/flowercomputers/encoders).

[Quick Start](#quick-start) · [Visers Stellate](#visers-stellate) · [Python API](bindings/python/README.md) · [Image Files](#image-files) · [Benchmarks](#benchmarks) · [Batch Encoding](#batch-encoding) · [Cargo Features](#cargo-features) · [Architecture](ARCHITECTURE.md)

---

## Quick Start

### Python

Add Visers to your Python 3.10+ project with uv.

```bash
uv add visers
```

Replace `photo.jpg` with the path to an image in your project.

```python
from pathlib import Path
import visers as nano

image = Path("photo.jpg")
embedding = nano.encode_single(image)                     # (256,)
batch = nano.encode([image, image.read_bytes()], jobs=2)  # (2, 256)
print(nano.similarity(embedding, batch[1]))
```

Both calls return NumPy `float32` arrays. Use `mode="full"` to match Forge preprocessing. Installation, input types, batch errors and build-time dimensions are covered in the [Python API guide](bindings/python/README.md).

### Rust

Enable `image-files` to encode paths or encoded bytes directly. For a sibling checkout, add this dependency to your application's `Cargo.toml`.

```toml
[dependencies]
visers = { package = "visers-nano", path = "../visers-nano", features = ["image-files"] }
```

```rust
use visers::{encode, encode_single, similarity};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let query = encode_single("assets/banner.webp")?;
    let rows = encode(["assets/banner.webp", "assets/domain-comparison.png"])?;
    println!("cosine = {:.4}", similarity(&query, &rows[0])?);
    Ok(())
}
```

Paths resolve against the process working directory. Run the examples from the Visers checkout to use its bundled images. The default Rust build accepts packed 128×128 RGB directly through `encode_single_rgb` and `encode_batch_rgb`. Use release builds to measure inference speed.

---

## Visers Stellate

`stellate` runs a `3.01M`-parameter StarNet-S1 backbone (`3,140,272 B` / `3.00 MiB` baked W8 payload) with four residual stages (24, 48, 96, and 192 channels at spatial widths 32, 16, 8, and 4). Each block gates two pointwise projections with `ReLU6(f1) * f2` between two biased 7×7 depthwise convolutions.

| Field | Shape | Source |
|---|---|---|
| `z_inv` | `256` | Star-projected semantic identity distilled from `SigLIP2 Base` + `DINOv2-Small` |
| `z_eq` | `64` | Camera 6-DoF & 2D physics state (`MLP` over pooled token quadrants) |
| `z_style` | `64` | Photometric/color-grading moments from stages 1–3 (`mean` + `std`) |
| `tokens` | `16 × 64` | Normalized 4×4 spatial descriptors from stages 3–4 + `(x, y, radius)` |
| `z` | `384` | Concatenated subspaces scaled by `√0.55`, `√0.225`, and `√0.225` |

Rust exposes `encode_stellate_single_rgb`, `StellateEncoder`, and `StellateSpinPool`.
With `image-files`, `encode_stellate_single` accepts paths or encoded bytes, and the CLI runs via `nano_image --model stellate --head z_inv photo.jpg`. Python exposes all five arrays through `from visers import stellate` and `stellate.encode_single("photo.jpg")`. Disable the default `stellate` Cargo feature (`default-features = false`) when building a Nano-only Rust binary without the 3.00 MiB payload. [Measured latency, scaling, physics & parity](BENCHMARKS.md#visers-stellate)

## Image Files

Build the optional file pipeline and pass images directly to the CLI. It recognizes JPEG, PNG, WebP, GIF, BMP and PNM by their contents. Each output is an L2-normalized Nano embedding.

```bash
cargo build --release --features image-files --bin nano_image
target/release/nano_image assets/banner.webp
target/release/nano_image --jobs 2 --profile -o embeddings.f32 assets/banner.webp assets/domain-comparison.png
```

The CLI prints one JSON array per input in argument order. With `-o`, a batch writes consecutive little-endian `f32` vectors in the same order. `--profile` reports file read, decode, resize and inference times to stderr.

The default fast mode uses fractional JPEG decoding and decoder-side scaling for opaque still WebP. Add `--full` to reproduce the Forge preprocessing with full-resolution decode, EXIF orientation, RGB conversion and Pillow 13 BOX resizing of the whole frame to 128×128. Both modes discard alpha and use the first frame of GIF and animated WebP. Use one preprocessing mode consistently when building and querying an index.

| Rust call with `image-files` | Result |
|---|---|
| `encode_single(input)` | One `[f32; DIMENSIONS]` from a path or encoded bytes |
| `encode(inputs)` | Ordered, contiguous rows in fast mode, using available cores |
| `encode_into(input, &mut out)` | Writes one row into an existing buffer and returns stage timings |
| `encode_with_options(&inputs, mode, jobs)` | Ordered rows from any mix of `ImageInput::Path` and `ImageInput::Bytes`, with explicit preprocessing and worker count |

Both batch calls return the lowest failing input index on error. For per-file results, use `image_io::encode_files`. Run `cargo doc --features image-files --open` for the full Rust API.

For a caller-managed model, keep a pipeline and an output buffer across calls.

```rust
use visers::{image_io::DecodeMode, NanoEncoder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = NanoEncoder::baked()?;
    let mut pipeline = model.image_pipeline(DecodeMode::Fast);
    let mut embedding = vec![0.0; model.embedding_dim()];
    pipeline.encode_file("assets/banner.webp", &mut embedding)?;

    let upload = std::fs::read("assets/domain-comparison.png")?;
    let timings = pipeline.encode_bytes(&upload, &mut embedding)?;
    println!("decode took {:?}", timings.decode);
    Ok(())
}
```

For multiple files, `image_io::encode_files(&model, &paths, mode, jobs)` accepts a `NonZeroUsize` worker count and returns an ordered result for each input. Each worker owns its decoder, pixel buffers and inference workspace.

The bundled codecs need a C compiler and CMake. Install NASM before building on x86 for JPEG SIMD, or use an installed libturbojpeg 3.x with `TURBOJPEG_SOURCE=pkg-config TURBOJPEG_DYNAMIC=1 cargo build --release --features image-files --bin nano_image`. The packed-RGB library uses the Rust `libm` crate for Stellate’s erf-based GELU.

---

## Benchmarks

### Retrieval Quality, Payload Weight & Latency

CPU latency uses a single pinned thread on **Intel Core i7-8700K @ 3.70 GHz** from in-memory RGB. Retrieval scores use strictly held-out `abstract-v2` (`5,940` images) and artist-disjoint `visers-v6` (`12,075` images), plus `Flowers102` OOD kNN-5. See [BENCHMARKS.md](BENCHMARKS.md) for full details and physics/occlusion evaluations.

![Speed, quality, and payload weight Pareto](assets/pareto-speed-quality.png)

![Per-domain quality, throughput, and payload footprint](assets/domain-comparison.png)

### Runtime Throughput & Per-Stage Profile

![Measured CPU throughput, payload footprint, and Nano stage profile](assets/nano-throughput-profile.png)

### Physics, Occlusion & Factored Subspaces (Stellate)

![Physics, occlusion, and zero-diffusion transfer capabilities](assets/stellate-capabilities.png)

### Detailed Retrieval & Footprint Comparison

| Model | Backend | Payload Size | CPU P50 (ms) | `abstract-v2` Sel | `visers-v6` Sel | `Flowers102` kNN-5 | Art Style | Art Genre | Photo (COCO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Visers Nano (`W8`, `256D`)** | **Rust AVX2 · 128px** | **489 KiB** | **0.400** | **0.5307** | **0.4488** | **0.3627** | **0.7686** | **0.5291** | **0.4126** |
| **Visers Stellate (`W8`, `384D`)** | **Rust AVX2 · 128px** | **3.00 MiB** | **2.712** | **0.5834** | **0.5138** *(z_inv)* | **0.5136** *(z_inv)* | **0.8012** | **0.5632** | **0.4846** |
| CPUBone Nano | ORT FP32 · 128px | 18.9 MiB | 2.222 | 0.4950 | 0.4110 | 0.4905 | 0.7160 | 0.4675 | 0.3982 |
| CPUBone Nano | ORT FP32 · 224px | 18.9 MiB | 5.403 | 0.5334 | 0.4568 | 0.6084 | 0.7332 | 0.4883 | 0.4560 |
| CPUBone B0 | ORT FP32 · 224px | 33.7 MiB | 11.475 | 0.5488 | — | — | 0.7304 | 0.4843 | 0.4903 |
| TinyCLIP 8M | ORT FP32 · 224px | 31.7 MiB | 37.405 | 0.5852 | 0.5037 | 0.7738 | 0.7741 | 0.5363 | 0.5152 |
| MobileCLIP2-S0 | ORT FP32 · 256px | 43.4 MiB | 65.803 | 0.6333 | 0.5721 | 0.8928 | 0.7718 | 0.5707 | 0.5953 |
| DINOv2-Small | ORT FP32 · 224px | 22.1M params | 110.608 | 0.6006 | 0.5476 | 0.9880 | 0.7221 | 0.5383 | 0.5710 |
| MobileCLIP2-S2 | ORT FP32 · 256px | 136.4 MiB | 184.226 | 0.6620 | 0.6003 | 0.9541 | 0.8019 | 0.5916 | 0.6274 |
| *SigLIP2 Base (Teacher)* | *ViT-B/16 · 224px* | *93M params* | *342.926* | *0.6614* | *0.5963* | *0.9680* | *0.8380* | *0.5907* | *0.6084* |

See [BENCHMARKS.md](BENCHMARKS.md) for physics/camera geometry, 40% occlusion `MaxSim` (`0.912`), zero-shot grading / CEM servoing results, and FP32-vs-Rust parity checks.

---

## Batch Encoding

Reuse a `NanoWorkspace` and output buffers for allocation-free encoding. A persistent `NanoSpinPool` can encode a batch across multiple cores.

```rust
use std::sync::Arc;
use visers::{NanoEncoder, NanoSpinPool, RGB_BYTES};

fn main() -> Result<(), &'static str> {
    let first = vec![128u8; RGB_BYTES];
    let second = vec![192u8; RGB_BYTES];
    let images = [first.as_slice(), second.as_slice()];

    let encoder = Arc::new(NanoEncoder::baked()?);
    let mut workspace = encoder.workspace();
    let dim = encoder.embedding_dim();

    let mut out = vec![0.0; dim];
    encoder.encode_rgb(images[0], &mut workspace, &mut out)?;

    // Six threads total, including the caller. Output vectors follow input order.
    let pool = NanoSpinPool::new(encoder, 6);
    let mut batch_out = vec![0.0; images.len() * dim];
    pool.encode_batch(&images, &mut workspace, &mut batch_out)?;
    Ok(())
}
```

---

## Why Visers Nano?

- **Standalone Rust inference.** The packed-RGB engine reads its model weights from the executable.
- **Release throughput.** The `v1.0.0` RGB build measured `2,268 img/s` on one core and `13,224 img/s` on six.
- **4.4× lower P50 latency and +0.147 selection score vs `Visers v0.3`** with a `SigLIP2`-distilled `MobileNetV4` trunk.
- **13.1× the single-core throughput of `CPUBone Nano (224px)`** at similar retrieval quality (`0.531` vs `0.533` selection score).
- **Matryoshka (MRL) dimension flags:** Select `dim-256` (default, `489 KiB`), `dim-128` (`428 KiB`), or `dim-64` (`397 KiB`) at compile time.
- **Portable x86_64 + scalar fallback:** Uses `is_x86_feature_detected!("avx2")` + `fma` at runtime and automatically falls back to scalar code on non-AVX2 CPUs.

---

## Cargo Features

| Cargo feature | Result | Payload Size |
|---|---|---|
| `dim-256` *(default)* | `256D` Nano output | `500,572 B` (`489 KiB`) |
| `dim-128` | `128D` Nano output | `438,556 B` (`428 KiB`) |
| `dim-64` | `64D` Nano output | `406,876 B` (`397 KiB`) |
| `stellate` *(default)* | Enables `StellateEncoder`, `stellate` CLI/Python | `3,140,272 B` (`3.00 MiB`) |
| `simd` *(default)* | AVX2/FMA runtime kernels with scalar fallback | — |
| `image-files` | JPEG/PNG/WebP/GIF/BMP/PNM decoding & CLI | — |

```toml
# Nano-only 64D build (397 KiB baked weights, omits Stellate's 3.00 MiB payload)
visers = { package = "visers-nano", git = "https://github.com/0himera/visers", default-features = false, features = ["dim-64", "simd"] }
```

## CLI & Benchmarks

`corpus.rgb` contains one or more consecutive `128×128×3` RGB frames. The output file contains consecutive little-endian `f32` embedding vectors.

```bash
# Benchmark single-thread and six-thread inference
cargo run --release --example nano_rgb -- corpus.rgb --bench
cargo run --release --example nano_rgb -- corpus.rgb --bench-batch 6

# Print per-stage timings with AVX2/FMA
cargo run --release --example nano_rgb -- corpus.rgb --profile

# Encode the corpus to a file
cargo run --release --example nano_rgb -- corpus.rgb embeddings.f32
```

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the `VSN1` weight format, SIMD kernels, and batch execution.

## Releases

GitHub Actions tests pull requests and builds Python distributions on pushes to `main` and version tags. An annotated `v<version>` tag matching the workspace version publishes the tested wheels and source distribution to PyPI. The GitHub release includes those files, the Linux x86-64 `nano_rgb` CLI and the benchmark charts. [PyPI](https://pypi.org/project/visers/) · [GitHub releases](https://github.com/0himera/visers/releases)

PyPI Trusted Publishing uses the `pypi` environment in `.github/workflows/ci.yml` from `0himera/visers`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
