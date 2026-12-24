//! Minimal hand-written NVIDIA Video Codec SDK (`cuviddec.h` / `nvcuvid.h`) ABI definitions.
//! Struct sizes, alignments, and field offsets are verified by compile-time assertions
//! against the official CUVID C headers.

#![allow(non_camel_case_types, non_snake_case, dead_code, clippy::upper_case_acronyms)]

use std::ffi::{c_int, c_short, c_uchar, c_uint, c_ulong, c_ulonglong, c_ushort, c_void};
use std::mem::{align_of, offset_of, size_of};

pub type CUresult = c_int;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUvideodecoder = *mut c_void;
pub type CUvideoparser = *mut c_void;
pub type CUvideoctxlock = *mut c_void;
pub type CUvideotimestamp = i64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;

// cudaVideoCodec
pub const CUDA_VIDEO_CODEC_H264: c_uint = 4;

// cudaVideoChromaFormat
pub const CUDA_VIDEO_CHROMA_FORMAT_420: c_uint = 1;

// cudaVideoSurfaceFormat
pub const CUDA_VIDEO_SURFACE_FORMAT_NV12: c_uint = 0;

// cudaVideoDeinterlaceMode
pub const CUDA_VIDEO_DEINTERLACE_MODE_WEAVE: c_uint = 0;

// cudaVideoCreateFlags
pub const CUDA_VIDEO_CREATE_PREFER_CUVID: c_ulong = 0x04;

// CUvideopacketflags
pub const CUVID_PKT_ENDOFSTREAM: c_ulong = 0x01;
pub const CUVID_PKT_TIMESTAMP: c_ulong = 0x02;
pub const CUVID_PKT_ENDOFPICTURE: c_ulong = 0x08;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RectShort {
    pub left: c_short,
    pub top: c_short,
    pub right: c_short,
    pub bottom: c_short,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RectInt {
    pub left: c_int,
    pub top: c_int,
    pub right: c_int,
    pub bottom: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDDECODECAPS {
    pub eCodecType: c_uint,
    pub eChromaFormat: c_uint,
    pub nBitDepthMinus8: c_uint,
    pub reserved1: [c_uint; 3],
    pub bIsSupported: c_uchar,
    pub nNumNVDECs: c_uchar,
    pub nOutputFormatMask: c_ushort,
    pub nMaxWidth: c_uint,
    pub nMaxHeight: c_uint,
    pub nMaxMBCount: c_uint,
    pub nMinWidth: c_ushort,
    pub nMinHeight: c_ushort,
    pub bIsHistogramSupported: c_uchar,
    pub nCounterBitDepth: c_uchar,
    pub nMaxHistogramBins: c_ushort,
    pub bIsDecodeStatsSupported: c_uchar,
    pub reserved4: [c_uchar; 3],
    pub reserved3: [c_uint; 9],
}

impl Default for CUVIDDECODECAPS {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDDECODECREATEINFO {
    pub ulWidth: c_ulong,
    pub ulHeight: c_ulong,
    pub ulNumDecodeSurfaces: c_ulong,
    pub CodecType: c_uint,
    pub ChromaFormat: c_uint,
    pub ulCreationFlags: c_ulong,
    pub bitDepthMinus8: c_ulong,
    pub ulIntraDecodeOnly: c_ulong,
    pub ulMaxWidth: c_ulong,
    pub ulMaxHeight: c_ulong,
    pub Reserved1: c_ulong,
    pub display_area: RectShort,
    pub OutputFormat: c_uint,
    pub DeinterlaceMode: c_uint,
    pub ulTargetWidth: c_ulong,
    pub ulTargetHeight: c_ulong,
    pub ulNumOutputSurfaces: c_ulong,
    pub vidLock: CUvideoctxlock,
    pub target_rect: RectShort,
    pub enableHistogram: c_ulong,
    pub enableDecodeFeatures: c_ulong,
    pub Reserved2: [c_ulong; 3],
}

impl Default for CUVIDDECODECREATEINFO {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDRECONFIGUREDECODERINFO {
    pub ulWidth: c_uint,
    pub ulHeight: c_uint,
    pub ulTargetWidth: c_uint,
    pub ulTargetHeight: c_uint,
    pub ulNumDecodeSurfaces: c_uint,
    pub reserved1: [c_uint; 12],
    pub display_area: RectShort,
    pub target_rect: RectShort,
    pub reserved2: [c_uint; 11],
}

impl Default for CUVIDRECONFIGUREDECODERINFO {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDPROCPARAMS {
    pub progressive_frame: c_int,
    pub second_field: c_int,
    pub top_field_first: c_int,
    pub unpaired_field: c_int,
    pub reserved_flags: c_uint,
    pub reserved_zero: c_uint,
    pub raw_input_dptr: c_ulonglong,
    pub raw_input_pitch: c_uint,
    pub raw_input_format: c_uint,
    pub raw_output_dptr: c_ulonglong,
    pub raw_output_pitch: c_uint,
    pub Reserved1: c_uint,
    pub output_stream: CUstream,
    pub Reserved: [c_uint; 46],
    pub histogram_dptr: *mut c_ulonglong,
    pub pCuvidProcExt: *mut c_void,
}

impl Default for CUVIDPROCPARAMS {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VideoFrameRate {
    pub numerator: c_uint,
    pub denominator: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DisplayAspectRatio {
    pub x: c_int,
    pub y: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VideoSignalDescription {
    /// Bit 0..=2: video_format, bit 3: video_full_range_flag, bit 4..=7: reserved.
    pub flags: c_uchar,
    pub color_primaries: c_uchar,
    pub transfer_characteristics: c_uchar,
    pub matrix_coefficients: c_uchar,
}

impl VideoSignalDescription {
    pub fn full_range(self) -> bool {
        (self.flags & 0x08) != 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDEOFORMAT {
    pub codec: c_uint,
    pub frame_rate: VideoFrameRate,
    pub progressive_sequence: c_uchar,
    pub bit_depth_luma_minus8: c_uchar,
    pub bit_depth_chroma_minus8: c_uchar,
    pub min_num_decode_surfaces: c_uchar,
    pub coded_width: c_uint,
    pub coded_height: c_uint,
    pub display_area: RectInt,
    pub chroma_format: c_uint,
    pub bitrate: c_uint,
    pub display_aspect_ratio: DisplayAspectRatio,
    pub video_signal_description: VideoSignalDescription,
    pub seqhdr_data_length: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDPARSERDISPINFO {
    pub picture_index: c_int,
    pub progressive_frame: c_int,
    pub top_field_first: c_int,
    pub repeat_first_field: c_int,
    pub timestamp: CUvideotimestamp,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUVIDSOURCEDATAPACKET {
    pub flags: c_ulong,
    pub payload_size: c_ulong,
    pub payload: *const c_uchar,
    pub timestamp: CUvideotimestamp,
}

pub type PFNVIDSEQUENCECALLBACK =
    Option<unsafe extern "system" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int>;
pub type PFNVIDDECODECALLBACK =
    Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> c_int>;
pub type PFNVIDDISPLAYCALLBACK =
    Option<unsafe extern "system" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUVIDPARSERPARAMS {
    pub CodecType: c_uint,
    pub ulMaxNumDecodeSurfaces: c_uint,
    pub ulClockRate: c_uint,
    pub ulErrorThreshold: c_uint,
    pub ulMaxDisplayDelay: c_uint,
    pub bitfields: c_uint,
    pub uReserved1: [c_uint; 4],
    pub pUserData: *mut c_void,
    pub pfnSequenceCallback: PFNVIDSEQUENCECALLBACK,
    pub pfnDecodePicture: PFNVIDDECODECALLBACK,
    pub pfnDisplayPicture: PFNVIDDISPLAYCALLBACK,
    pub pfnGetOperatingPoint: *mut c_void,
    pub pfnGetSEIMsg: *mut c_void,
    pub pvReserved2: [*mut c_void; 5],
    pub pExtVideoInfo: *mut c_void,
}

impl Default for CUVIDPARSERPARAMS {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub type CuvidGetDecoderCaps = unsafe extern "system" fn(*mut CUVIDDECODECAPS) -> CUresult;
pub type CuvidCtxLockCreate = unsafe extern "system" fn(*mut CUvideoctxlock, CUcontext) -> CUresult;
pub type CuvidCtxLockDestroy = unsafe extern "system" fn(CUvideoctxlock) -> CUresult;
pub type CuvidCreateVideoParser =
    unsafe extern "system" fn(*mut CUvideoparser, *mut CUVIDPARSERPARAMS) -> CUresult;
pub type CuvidParseVideoData =
    unsafe extern "system" fn(CUvideoparser, *mut CUVIDSOURCEDATAPACKET) -> CUresult;
pub type CuvidDestroyVideoParser = unsafe extern "system" fn(CUvideoparser) -> CUresult;
pub type CuvidCreateDecoder =
    unsafe extern "system" fn(*mut CUvideodecoder, *mut CUVIDDECODECREATEINFO) -> CUresult;
pub type CuvidReconfigureDecoder =
    unsafe extern "system" fn(CUvideodecoder, *mut CUVIDRECONFIGUREDECODERINFO) -> CUresult;
pub type CuvidDestroyDecoder = unsafe extern "system" fn(CUvideodecoder) -> CUresult;
pub type CuvidDecodePicture = unsafe extern "system" fn(CUvideodecoder, *mut c_void) -> CUresult;
pub type CuvidMapVideoFrame64 = unsafe extern "system" fn(
    CUvideodecoder,
    c_int,
    *mut c_ulonglong,
    *mut c_uint,
    *mut CUVIDPROCPARAMS,
) -> CUresult;
pub type CuvidUnmapVideoFrame64 =
    unsafe extern "system" fn(CUvideodecoder, c_ulonglong) -> CUresult;

// Compile-time ABI layout verification on 64-bit targets (matching NVIDIA Video Codec SDK
// `dynlink_cuviddec.h` / `dynlink_nvcuvid.h` across LP64 Unix and LLP64 Windows).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<CUVIDDECODECAPS>() == 88);
    assert!(align_of::<CUVIDDECODECAPS>() == 4);
    assert!(offset_of!(CUVIDDECODECAPS, bIsSupported) == 24);
    assert!(offset_of!(CUVIDDECODECAPS, nOutputFormatMask) == 26);
    assert!(offset_of!(CUVIDDECODECAPS, nMaxWidth) == 28);
    assert!(offset_of!(CUVIDDECODECAPS, nMaxHeight) == 32);
    assert!(offset_of!(CUVIDDECODECAPS, nMinWidth) == 40);
    assert!(offset_of!(CUVIDDECODECAPS, nMinHeight) == 42);

    assert!(size_of::<CUVIDRECONFIGUREDECODERINFO>() == 128);
    assert!(align_of::<CUVIDRECONFIGUREDECODERINFO>() == 4);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, ulWidth) == 0);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, ulHeight) == 4);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, ulTargetWidth) == 8);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, ulTargetHeight) == 12);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, ulNumDecodeSurfaces) == 16);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, display_area) == 68);
    assert!(offset_of!(CUVIDRECONFIGUREDECODERINFO, target_rect) == 76);

    assert!(size_of::<CUVIDPROCPARAMS>() == 264);
    assert!(align_of::<CUVIDPROCPARAMS>() == 8);
    assert!(offset_of!(CUVIDPROCPARAMS, raw_input_dptr) == 24);
    assert!(offset_of!(CUVIDPROCPARAMS, output_stream) == 56);
    assert!(offset_of!(CUVIDPROCPARAMS, histogram_dptr) == 248);
    assert!(offset_of!(CUVIDPROCPARAMS, pCuvidProcExt) == 256);

    assert!(size_of::<CUVIDEOFORMAT>() == 64);
    assert!(align_of::<CUVIDEOFORMAT>() == 4);
    assert!(offset_of!(CUVIDEOFORMAT, min_num_decode_surfaces) == 15);
    assert!(offset_of!(CUVIDEOFORMAT, coded_width) == 16);
    assert!(offset_of!(CUVIDEOFORMAT, display_area) == 24);
    assert!(offset_of!(CUVIDEOFORMAT, chroma_format) == 40);
    assert!(offset_of!(CUVIDEOFORMAT, video_signal_description) == 56);
    assert!(offset_of!(CUVIDEOFORMAT, seqhdr_data_length) == 60);

    assert!(size_of::<CUVIDPARSERDISPINFO>() == 24);
    assert!(align_of::<CUVIDPARSERDISPINFO>() == 8);
    assert!(offset_of!(CUVIDPARSERDISPINFO, timestamp) == 16);

    assert!(size_of::<CUVIDPARSERPARAMS>() == 136);
    assert!(align_of::<CUVIDPARSERPARAMS>() == 8);
    assert!(offset_of!(CUVIDPARSERPARAMS, ulMaxDisplayDelay) == 16);
    assert!(offset_of!(CUVIDPARSERPARAMS, uReserved1) == 24);
    assert!(offset_of!(CUVIDPARSERPARAMS, pUserData) == 40);
    assert!(offset_of!(CUVIDPARSERPARAMS, pfnSequenceCallback) == 48);
    assert!(offset_of!(CUVIDPARSERPARAMS, pfnDecodePicture) == 56);
    assert!(offset_of!(CUVIDPARSERPARAMS, pfnDisplayPicture) == 64);
    assert!(offset_of!(CUVIDPARSERPARAMS, pExtVideoInfo) == 128);
};

// LP64 Unix (`c_ulong` = 8 bytes).
#[cfg(all(target_pointer_width = "64", unix))]
const _: () = {
    assert!(size_of::<CUVIDDECODECREATEINFO>() == 176);
    assert!(align_of::<CUVIDDECODECREATEINFO>() == 8);
    assert!(offset_of!(CUVIDDECODECREATEINFO, CodecType) == 24);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ChromaFormat) == 28);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulCreationFlags) == 32);
    assert!(offset_of!(CUVIDDECODECREATEINFO, display_area) == 80);
    assert!(offset_of!(CUVIDDECODECREATEINFO, OutputFormat) == 88);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulTargetWidth) == 96);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulNumOutputSurfaces) == 112);
    assert!(offset_of!(CUVIDDECODECREATEINFO, vidLock) == 120);
    assert!(offset_of!(CUVIDDECODECREATEINFO, target_rect) == 128);
    assert!(offset_of!(CUVIDDECODECREATEINFO, enableHistogram) == 136);

    assert!(size_of::<CUVIDSOURCEDATAPACKET>() == 32);
    assert!(align_of::<CUVIDSOURCEDATAPACKET>() == 8);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, payload_size) == 8);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, payload) == 16);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, timestamp) == 24);
};

// LLP64 Windows (`c_ulong` = 4 bytes).
#[cfg(all(target_pointer_width = "64", windows))]
const _: () = {
    assert!(size_of::<CUVIDDECODECREATEINFO>() == 112);
    assert!(align_of::<CUVIDDECODECREATEINFO>() == 8);
    assert!(offset_of!(CUVIDDECODECREATEINFO, CodecType) == 12);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ChromaFormat) == 16);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulCreationFlags) == 20);
    assert!(offset_of!(CUVIDDECODECREATEINFO, display_area) == 44);
    assert!(offset_of!(CUVIDDECODECREATEINFO, OutputFormat) == 52);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulTargetWidth) == 60);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulNumOutputSurfaces) == 68);
    assert!(offset_of!(CUVIDDECODECREATEINFO, vidLock) == 72);
    assert!(offset_of!(CUVIDDECODECREATEINFO, target_rect) == 80);
    assert!(offset_of!(CUVIDDECODECREATEINFO, enableHistogram) == 88);

    assert!(size_of::<CUVIDSOURCEDATAPACKET>() == 24);
    assert!(align_of::<CUVIDSOURCEDATAPACKET>() == 8);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, payload_size) == 4);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, payload) == 8);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, timestamp) == 16);
};
