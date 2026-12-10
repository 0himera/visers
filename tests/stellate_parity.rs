#![cfg(feature = "stellate")]
//! Row-wise parity, including each of the 16 spatial tokens independently.
use std::sync::OnceLock;
use visers_nano::{StellateEncoder, StellateOutputs, STELLATE_BAKED_BYTES_LEN};

const FRAMES: [&[u8]; 4] = [
    include_bytes!("fixtures/stellate/art-12177.ppm"),
    include_bytes!("fixtures/stellate/art-44854.ppm"),
    include_bytes!("fixtures/stellate/photo-100283.ppm"),
    include_bytes!("fixtures/stellate/photo-357081.ppm"),
];
const FP32: &[u8] = include_bytes!("fixtures/stellate/fp32.bin");
const W8: &[u8] = include_bytes!("fixtures/stellate/w8.bin");
const WEIGHTS: &[u8] = include_bytes!("../weights/stellate_v2.bin");
const FIELDS: [&str; 5] = ["z", "z_inv", "z_eq", "z_style", "tokens"];

fn rgb(ppm: &[u8]) -> &[u8] {
    ppm.strip_prefix(b"P6\n128 128\n255\n").unwrap()
}

fn model() -> &'static StellateEncoder {
    static MODEL: OnceLock<StellateEncoder> = OnceLock::new();
    MODEL.get_or_init(|| StellateEncoder::baked().unwrap())
}

fn reference(bytes: &[u8], i: usize) -> StellateOutputs {
    let stride = (384 + 256 + 64 + 64 + 16 * 64) * 4;
    assert_eq!(bytes.len(), FRAMES.len() * stride);
    let mut values = bytes[i * stride..(i + 1) * stride]
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()));
    let mut out = StellateOutputs::default();
    for x in out
        .z
        .iter_mut()
        .chain(&mut out.z_inv)
        .chain(&mut out.z_eq)
        .chain(&mut out.z_style)
        .chain(out.tokens.as_flattened_mut())
    {
        *x = values.next().unwrap();
    }
    out
}

#[derive(Clone, Copy)]
struct Error {
    min_cos: f64,
    max_abs: f32,
}

impl Error {
    fn observe(&mut self, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite());
            self.max_abs = self.max_abs.max((x - y).abs());
            let (x, y) = (f64::from(x), f64::from(y));
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        assert!((aa - 1.0).abs() < 2e-6 && (bb - 1.0).abs() < 2e-6);
        self.min_cos = self.min_cos.min(ab / (aa * bb).sqrt());
    }
}

fn compare(errors: &mut [Error; 5], a: &StellateOutputs, b: &StellateOutputs) {
    errors[0].observe(&a.z, &b.z);
    errors[1].observe(&a.z_inv, &b.z_inv);
    errors[2].observe(&a.z_eq, &b.z_eq);
    errors[3].observe(&a.z_style, &b.z_style);
    for (x, y) in a.tokens.iter().zip(&b.tokens) {
        errors[4].observe(x, y);
    }
}

#[test]
fn pytorch_and_rust_all_heads() {
    let model = model();
    let mut ws = model.workspace();
    let mut errors = [[Error {
        min_cos: 1.0,
        max_abs: 0.0,
    }; 5]; 6];
    for (i, ppm) in FRAMES.iter().enumerate() {
        let fp = reference(FP32, i);
        let w8 = reference(W8, i);
        let mut scalar = StellateOutputs::default();
        let mut native = StellateOutputs::default();
        model
            .encode_rgb_scalar(rgb(ppm), &mut ws, &mut scalar)
            .unwrap();
        model.encode_rgb(rgb(ppm), &mut ws, &mut native).unwrap();
        for (error, (a, b)) in errors.iter_mut().zip([
            (&fp, &w8),
            (&fp, &scalar),
            (&fp, &native),
            (&w8, &scalar),
            (&w8, &native),
            (&scalar, &native),
        ]) {
            compare(error, a, b);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        assert_eq!(model.backend(), "avx2+fma");
    }
    println!("backend {}", model.backend());
    for (i, (name, row)) in [
        "fp32/w8",
        "fp32/scalar",
        "fp32/native",
        "w8/scalar",
        "w8/native",
        "scalar/native",
    ]
    .iter()
    .zip(errors)
    .enumerate()
    {
        for (j, (field, e)) in FIELDS.iter().zip(row).enumerate() {
            println!(
                "{name:14} {field:8} min_cos={:.12} max_abs={:.9e}",
                e.min_cos, e.max_abs
            );
            let (cos, abs) = if i < 3 {
                [
                    (0.9993, 0.012),
                    (0.9993, 0.010),
                    (0.9995, 0.010),
                    (0.9980, 0.025),
                    (0.9985, 0.018),
                ][j]
            } else {
                (0.99999999995, 2e-6)
            };
            assert!(e.min_cos > cos && e.max_abs < abs, "{name} {field}");
        }
    }
}

#[test]
fn validates_vst1_and_rgb_before_encoding() {
    assert_eq!(STELLATE_BAKED_BYTES_LEN, WEIGHTS.len());
    for n in [0, 8, 41, WEIGHTS.len() - 1] {
        assert!(StellateEncoder::from_bytes(&WEIGHTS[..n]).is_err());
    }
    for (at, data) in [
        (0, b"VSN1".as_slice()),
        (4, &[1]),
        (20, &0f32.to_le_bytes()),
        (32, &[99]),
        (40, &f32::NAN.to_le_bytes()),
        (40 + 32 * 8, &[128]),
    ] {
        let mut bad = WEIGHTS.to_vec();
        bad[at..at + data.len()].copy_from_slice(data);
        assert!(StellateEncoder::from_bytes(&bad).is_err());
    }
    let mut trailing = WEIGHTS.to_vec();
    trailing.push(0);
    assert!(StellateEncoder::from_bytes(&trailing).is_err());
    let mut out = StellateOutputs::default();
    out.z.fill(7.0);
    assert!(model()
        .encode_rgb(&[], &mut model().workspace(), &mut out)
        .is_err());
    assert_eq!(out.z, [7.0; 384]);
}
