#![cfg(all(feature = "image-files", feature = "stellate"))]

use std::{num::NonZeroUsize, path::Path, process::Command};
use visers_nano::{
    encode_stellate_single, encode_stellate_single_rgb, encode_stellate_with_options,
    image_io::DecodeMode, ImageInput,
};

const PPM: &[u8] = include_bytes!("fixtures/stellate/photo-100283.ppm");
const ART: &[u8] = include_bytes!("fixtures/stellate/art-12177.ppm");
const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/stellate/photo-100283.ppm"
);

#[test]
fn files_and_buffers_match_raw_outputs_in_order() {
    let rgb = |bytes: &'static [u8]| bytes.strip_prefix(b"P6\n128 128\n255\n").unwrap();
    let expected = encode_stellate_single_rgb(rgb(PPM)).unwrap();
    let art = encode_stellate_single_rgb(rgb(ART)).unwrap();
    assert_eq!(encode_stellate_single(Path::new(PATH)).unwrap(), expected);
    assert_eq!(encode_stellate_single(PPM).unwrap(), expected);
    let inputs = [ImageInput::Bytes(ART), ImageInput::from(PATH)];
    let jobs = NonZeroUsize::new(2).unwrap();
    for mode in [DecodeMode::Fast, DecodeMode::Full] {
        let rows = encode_stellate_with_options(&inputs, mode, jobs).unwrap();
        assert_eq!(rows[0], art);
        assert_eq!(rows[1], expected);
        let bad = [inputs[0], ImageInput::Bytes(b""), ImageInput::Bytes(b"?")];
        assert_eq!(
            encode_stellate_with_options(&bad, mode, jobs)
                .unwrap_err()
                .index,
            1
        );
    }
}

#[test]
fn cli_writes_selected_head_in_token_order() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("tokens.f32");
    let status = Command::new(env!("CARGO_BIN_EXE_nano_image"))
        .args([
            "--model",
            "visers-stellate",
            "--full",
            "--head",
            "tokens",
            "-o",
        ])
        .arg(&output)
        .arg(PATH)
        .status()
        .unwrap();
    assert!(status.success());
    let bytes = std::fs::read(output).unwrap();
    let expected = encode_stellate_single(PPM).unwrap();
    let flat: Vec<_> = expected
        .tokens
        .as_flattened()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(bytes, flat);

    let result = Command::new(env!("CARGO_BIN_EXE_nano_image"))
        .args(["--model", "stellate", PATH])
        .output()
        .unwrap();
    assert!(result.status.success());
    let text = std::str::from_utf8(&result.stdout).unwrap().trim();
    let row: Vec<f32> = text
        .strip_prefix('[')
        .unwrap()
        .strip_suffix(']')
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(row, expected.z);
}
