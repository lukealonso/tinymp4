pub mod error;
pub mod flac;
pub mod isom;
pub mod mux;

#[cfg(feature = "nvenc")]
pub mod nvenc;

pub use error::{Error, Result};
pub use flac::{AudioPcmF32, EncodedFlacClip, FlacFrame, encode_verbatim_flac};
pub use mux::{EncodedH264Clip, EncodedVideoFrame, mux_mp4, mux_mp4_pcm};

#[cfg(feature = "nvenc")]
pub use nvenc::{H264EncodeConfig, Nv12ClipInput, NvencCapabilities, NvencLibrary};
