//! Decode image files for the Nano and Stellate encoders. Enable the `image-files` Cargo feature.

mod api;
mod batch;
mod box_resize;
mod decode;
mod orientation;
mod resize;
mod webp;

pub use api::{encode, encode_into, encode_single, encode_with_options, ImageBatchError, ImageInput};
#[cfg(feature = "stellate")]
pub use api::{encode_stellate_single, encode_stellate_with_options};
pub use batch::{encode_files, FileEmbedding};
#[cfg(feature = "stellate")]
pub use batch::{encode_stellate_files, StellateFileEmbedding};

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::{NanoEncoder, NanoWorkspace};
#[cfg(feature = "stellate")]
use crate::{StellateEncoder, StellateOutputs, StellateWorkspace};

/// Select the image preprocessing used before the Nano model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodeMode {
    /// Use decoder-side scaling for large JPEGs and opaque still WebPs, and a SIMD BOX resize.
    #[default]
    Fast,
    /// Decode the full raster and use the BOX pass order and rounding from Forge (Pillow 13).
    Full,
}

/// Wall time per stage. Decoder-side scaling is included in `decode`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ImageTimings {
    pub read: Duration,
    pub decode: Duration,
    pub resize: Duration,
    pub inference: Duration,
}

#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Decode(#[from] image::ImageError),
    #[error(transparent)]
    Jpeg(#[from] turbojpeg::Error),
    #[error("WebP decoding failed ({0})")]
    WebP(String),
    #[error(transparent)]
    Resize(#[from] fast_image_resize::ResizeError),
    #[error(transparent)]
    Buffer(#[from] fast_image_resize::ImageBufferError),
    #[error("{0}")]
    Encode(&'static str),
}

/// A reusable file/bytes-to-embedding pipeline. Give each concurrent worker its own instance.
pub struct ImagePipeline<'a> {
    encoded: Vec<u8>,
    encoder: &'a NanoEncoder,
    workspace: NanoWorkspace,
    frame: Preprocessor,
}

/// File and encoded-byte inference with all five Stellate outputs.
#[cfg(feature = "stellate")]
pub struct StellateImagePipeline<'a> {
    encoded: Vec<u8>,
    encoder: &'a StellateEncoder,
    workspace: StellateWorkspace,
    frame: Preprocessor,
}

#[derive(Default)]
struct Preprocessor {
    decoder: decode::Decoder,
    thumbnail: resize::Thumbnail,
    oriented: Vec<u8>,
    mode: DecodeMode,
}

impl NanoEncoder {
    pub fn image_pipeline(&self, mode: DecodeMode) -> ImagePipeline<'_> {
        ImagePipeline {
            encoded: Vec::new(),
            encoder: self,
            workspace: self.workspace(),
            frame: Preprocessor {
                mode,
                ..Default::default()
            },
        }
    }
}

#[cfg(feature = "stellate")]
impl StellateEncoder {
    pub fn image_pipeline(&self, mode: DecodeMode) -> StellateImagePipeline<'_> {
        StellateImagePipeline {
            encoded: Vec::new(),
            encoder: self,
            workspace: self.workspace(),
            frame: Preprocessor {
                mode,
                ..Default::default()
            },
        }
    }
}

impl<'a> ImageInput<'a> {
    fn read(self, buf: &'a mut Vec<u8>) -> Result<(&'a [u8], Duration), ImageError> {
        match self {
            Self::Bytes(bytes) => Ok((bytes, Duration::ZERO)),
            Self::Path(path) => {
                let start = Instant::now();
                buf.clear();
                File::open(path)?.read_to_end(buf)?;
                Ok((buf, start.elapsed()))
            }
        }
    }
}

impl ImagePipeline<'_> {
    fn encode_input(
        &mut self,
        input: ImageInput<'_>,
        out: &mut [f32],
    ) -> Result<ImageTimings, ImageError> {
        let (bytes, read) = input.read(&mut self.encoded)?;
        if out.len() < self.encoder.embedding_dim() {
            return Err(ImageError::Encode(
                "output slice is too small for the embedding",
            ));
        }
        self.frame.encode(bytes, read, |rgb| {
            self.encoder.encode_rgb(rgb, &mut self.workspace, out)
        })
    }

    /// Read an image from disk. Its signature selects the codec.
    pub fn encode_file(
        &mut self,
        path: impl AsRef<Path>,
        out: &mut [f32],
    ) -> Result<ImageTimings, ImageError> {
        self.encode_input(ImageInput::Path(path.as_ref()), out)
    }

    /// Encode an in-memory file, including a file with no name or extension.
    pub fn encode_bytes(
        &mut self,
        bytes: &[u8],
        out: &mut [f32],
    ) -> Result<ImageTimings, ImageError> {
        self.encode_input(ImageInput::Bytes(bytes), out)
    }
}

#[cfg(feature = "stellate")]
impl StellateImagePipeline<'_> {
    /// Decode one path or encoded byte slice and write all heads into caller-owned storage.
    pub fn encode_into<'a>(
        &mut self,
        input: impl Into<ImageInput<'a>>,
        out: &mut StellateOutputs,
    ) -> Result<ImageTimings, ImageError> {
        let (bytes, read) = input.into().read(&mut self.encoded)?;
        self.frame.encode(bytes, read, |rgb| {
            self.encoder.encode_rgb(rgb, &mut self.workspace, out)
        })
    }
}

impl Preprocessor {
    fn encode(
        &mut self,
        bytes: &[u8],
        read: Duration,
        infer: impl FnOnce(&[u8]) -> Result<(), &'static str>,
    ) -> Result<ImageTimings, ImageError> {
        let start = Instant::now();
        let (mut image, orientation) = self.decoder.decode(bytes, self.mode)?;
        let decoded = Instant::now();
        let orientation = match self.mode {
            DecodeMode::Full => {
                image.apply_orientation(orientation);
                image::metadata::Orientation::NoTransforms
            }
            DecodeMode::Fast => orientation,
        };
        let rgb = self.thumbnail.rgb(&image, self.mode)?;
        let rgb = orientation::apply_to_thumbnail(rgb, orientation, &mut self.oriented)?;
        let resized = Instant::now();
        infer(rgb).map_err(ImageError::Encode)?;
        let inference = resized.elapsed();
        self.decoder.recycle(image);
        Ok(ImageTimings {
            read,
            decode: decoded - start,
            resize: resized - decoded,
            inference,
        })
    }
}
