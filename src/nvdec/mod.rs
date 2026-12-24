mod cuda;
mod sys;

use std::ffi::{c_int, c_short, c_uint, c_ulong, c_ulonglong, c_void};

use crate::demux::{DemuxLimits, DemuxedH264Track, demux_h264_mp4};
use crate::error::{Error, Result};
use crate::mux::{EncodedH264Clip, EncodedVideoFrame, mux_mp4};
use cuda::CudaDriver;
use sys::*;

/// Default pre-allocated DPB decode surface count for persistent H.264 sessions:
/// covers H.264's maximum 16 reference frames + 1 current decode picture + 4 display reorder delay.
pub const DEFAULT_PERSISTENT_DECODE_SURFACES: u32 = 21;

/// Maximum DPB decode surface count admitted by `cuvidReconfigureDecoder`.
const MAX_DECODE_SURFACES: u32 = 32;

/// Display reorder delay configured on `CUVIDPARSERPARAMS`.
const PARSER_MAX_DISPLAY_DELAY: u32 = 4;

/// Embedded 64x64 1-frame Constrained Baseline H.264 clip (SPS + PPS + 4-byte length-prefixed
/// AVCC IDR slice) used to verify `cuvidReconfigureDecoder`, `cuvidDecodePicture`, and
/// `cuvidMapVideoFrame64` during persistent session warmup.
const WARMUP_H264_WIDTH: u32 = 64;
const WARMUP_H264_HEIGHT: u32 = 64;
const WARMUP_H264_SPS: &[u8] = &[
    0x67, 0x42, 0xc0, 0x0a, 0xdc, 0x42, 0x6c, 0x04, 0x40, 0x00, 0x00, 0x03, 0x00, 0x40, 0x00,
    0x00, 0x03, 0x02, 0x03, 0xc4, 0x89, 0xe0,
];
const WARMUP_H264_PPS: &[u8] = &[0x68, 0xce, 0x0f, 0x2c, 0x80];
const WARMUP_H264_IDR_AVCC: &[u8] = &[
    0x00, 0x00, 0x00, 0x17, 0x65, 0x88, 0x84, 0x04, 0xbc, 0x98, 0xa0, 0x00, 0x20, 0x2f, 0x27,
    0x27, 0x27, 0x5d, 0x75, 0xd7, 0x5d, 0x75, 0xd7, 0x5d, 0x75, 0xd7, 0x80,
];

/// Capabilities probed from an NVDEC H.264 4:2:0 8-bit NV12 hardware decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecCapabilities {
    pub num_nvdecs: u8,
    pub min_width: u16,
    pub min_height: u16,
    pub max_width: u32,
    pub max_height: u32,
    pub max_mb_count: u32,
}

/// Bounds applied to an NVDEC H.264 decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeConfig {
    pub max_width: u32,
    pub max_height: u32,
    pub max_frames: usize,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            max_width: 4096,
            max_height: 4096,
            max_frames: 768,
        }
    }
}

/// Configuration for opening a persistent, reusable H.264 4:2:0 8-bit NV12 NVDEC session.
///
/// Pre-allocating one `CUvideodecoder` at high-water dimensions before persistent GPU worker
/// kernels launch keeps `cuModuleLoadData()` (inside `cuvidCreateDecoder`) and `cuMemFree_v2()`
/// (inside `CVidPostProc::Reconfigure` on upward resize) off the live serving path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentNvdecConfig {
    /// Maximum admitted target width for the primary tier (aligned down to 16 pixels and clamped
    /// to hardware capabilities).
    pub max_width: u32,
    /// Maximum admitted target height for the primary tier (aligned down to 16 pixels and clamped
    /// to hardware capabilities).
    pub max_height: u32,
    /// Optional fallback `(max_width, max_height)` tier attempted if the primary tier fails with
    /// `CUDA_ERROR_OUT_OF_MEMORY`.
    pub fallback_dimensions: Option<(u32, u32)>,
    /// Pre-allocated DPB decode surface count (`4..=32`, default `21`). Streams requesting more
    /// surfaces are rejected rather than growing the DPB pool while persistent workers are active.
    pub num_decode_surfaces: u32,
    /// Whether to run an in-memory 64x64 1-frame H.264 warmup decode during `open` to verify
    /// `cuvidReconfigureDecoder`, `cuvidDecodePicture`, and `cuvidMapVideoFrame64` at startup.
    pub warmup: bool,
}

impl Default for PersistentNvdecConfig {
    fn default() -> Self {
        Self {
            max_width: 4096,
            max_height: 2160,
            fallback_dimensions: Some((1920, 1088)),
            num_decode_surfaces: DEFAULT_PERSISTENT_DECODE_SURFACES,
            warmup: true,
        }
    }
}

/// Caller decision for each frame delivered in display order by NVDEC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepAction {
    /// Copy the decoded NV12 surface to host memory and keep it.
    Keep,
    /// Skip copying this frame and continue decoding.
    Skip,
    /// Stop decoding immediately without copying this frame or feeding remaining packets.
    Stop,
}

/// Tightly packed host-side NV12 decoded video frame (1.5 bytes/pixel).
#[derive(Clone, Debug)]
pub struct DecodedNv12Frame {
    pub width: u32,
    pub height: u32,
    /// Presentation timestamp in the source track's timescale units.
    pub timestamp: i64,
    /// Row-major luma plane (`width * height` bytes).
    pub y_plane: Vec<u8>,
    /// Row-major interleaved chroma plane (`width * (height / 2)` bytes, U then V).
    pub uv_plane: Vec<u8>,
    pub full_range: bool,
    pub matrix_coefficients: u8,
}

#[derive(Clone, Copy)]
struct CuvidFns {
    get_decoder_caps: CuvidGetDecoderCaps,
    ctx_lock_create: CuvidCtxLockCreate,
    ctx_lock_destroy: CuvidCtxLockDestroy,
    create_video_parser: CuvidCreateVideoParser,
    parse_video_data: CuvidParseVideoData,
    destroy_video_parser: CuvidDestroyVideoParser,
    create_decoder: CuvidCreateDecoder,
    reconfigure_decoder: CuvidReconfigureDecoder,
    destroy_decoder: CuvidDestroyDecoder,
    decode_picture: CuvidDecodePicture,
    map_video_frame: CuvidMapVideoFrame64,
    unmap_video_frame: CuvidUnmapVideoFrame64,
}

/// Dynamically loaded NVDEC (`libnvcuvid` / `nvcuvid.dll`) and CUDA driver entry points.
///
/// Underlying shared libraries are process-pinned (`RTLD_NODELETE` on Linux,
/// `LOAD_LIBRARY_SEARCH_SYSTEM32` on Windows) and are never unloaded on drop.
#[derive(Clone, Copy)]
pub struct NvdecLibrary {
    cuda: CudaDriver,
    fns: CuvidFns,
}

// SAFETY: Loaded driver function tables reside in process-pinned libraries and are thread-safe.
unsafe impl Send for NvdecLibrary {}
unsafe impl Sync for NvdecLibrary {}

impl NvdecLibrary {
    /// Dynamically load and permanently pin `libnvcuvid` (or `nvcuvid.dll`) and `libcuda` (or
    /// `nvcuda.dll`).
    pub fn load() -> Result<Self> {
        let cuda = CudaDriver::load()?;
        let cuvid_lib = cuda::nvcuvid_library()?;

        #[cfg(target_os = "windows")]
        let lib_name = "nvcuvid.dll";
        #[cfg(not(target_os = "windows"))]
        let lib_name = "libnvcuvid.so.1";

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let sym = unsafe { cuvid_lib.get::<$ty>(concat!($name, "\0").as_bytes()) }
                    .map_err(|e| {
                        Error::NvdecUnavailable(format!("missing {} in {lib_name}: {e}", $name))
                    })?;
                *sym
            }};
        }

        let fns = CuvidFns {
            get_decoder_caps: load_sym!("cuvidGetDecoderCaps", CuvidGetDecoderCaps),
            ctx_lock_create: load_sym!("cuvidCtxLockCreate", CuvidCtxLockCreate),
            ctx_lock_destroy: load_sym!("cuvidCtxLockDestroy", CuvidCtxLockDestroy),
            create_video_parser: load_sym!("cuvidCreateVideoParser", CuvidCreateVideoParser),
            parse_video_data: load_sym!("cuvidParseVideoData", CuvidParseVideoData),
            destroy_video_parser: load_sym!("cuvidDestroyVideoParser", CuvidDestroyVideoParser),
            create_decoder: load_sym!("cuvidCreateDecoder", CuvidCreateDecoder),
            reconfigure_decoder: load_sym!("cuvidReconfigureDecoder", CuvidReconfigureDecoder),
            destroy_decoder: load_sym!("cuvidDestroyDecoder", CuvidDestroyDecoder),
            decode_picture: load_sym!("cuvidDecodePicture", CuvidDecodePicture),
            map_video_frame: load_sym!("cuvidMapVideoFrame64", CuvidMapVideoFrame64),
            unmap_video_frame: load_sym!("cuvidUnmapVideoFrame64", CuvidUnmapVideoFrame64),
        };

        Ok(Self { cuda, fns })
    }

    /// Query NVDEC H.264 4:2:0 8-bit NV12 decode capabilities on `cuda_ctx`.
    ///
    /// # Safety
    /// `cuda_ctx` must be a valid, live `CUcontext`.
    pub unsafe fn probe_h264_nv12(&self, cuda_ctx: *mut c_void) -> Result<NvdecCapabilities> {
        let _ctx_guard = unsafe { self.cuda.push_context(cuda_ctx)? };
        unsafe { query_h264_nv12_caps(&self.fns) }
    }

    /// Open a persistent reusable H.264 4:2:0 8-bit NV12 decoder bound to `cuda_ctx`.
    ///
    /// Pre-allocates one `CUvideodecoder` at high-water dimensions (with optional OOM fallback)
    /// and pre-allocates both `CVidPostProc` output pitch and crop/scale scratch buffers so later
    /// `PersistentNvdecSession::decode_h264_track` calls only reconfigure downward via
    /// `cuvidReconfigureDecoder` and never invoke `cuModuleLoadData` or `cuMemFree_v2`.
    ///
    /// # Safety
    /// `cuda_ctx` must be a valid, live `CUcontext` that outlives the returned session through
    /// confirmed drain.
    pub unsafe fn open_persistent_h264_session(
        &self,
        cuda_ctx: *mut c_void,
        config: &PersistentNvdecConfig,
    ) -> Result<PersistentNvdecSession> {
        if cuda_ctx.is_null() {
            return Err(Error::InvalidInput(
                "NVDEC persistent session requires a non-null CUDA context".to_owned(),
            ));
        }
        if config.num_decode_surfaces < 4 || config.num_decode_surfaces > MAX_DECODE_SURFACES {
            return Err(Error::InvalidInput(format!(
                "persistent NVDEC num_decode_surfaces {} must be in 4..={MAX_DECODE_SURFACES}",
                config.num_decode_surfaces
            )));
        }

        let (caps, tiers, stream, ctx_lock, decoder, chosen_tier, used_fallback) = {
            let _ctx_guard = unsafe { self.cuda.push_context(cuda_ctx)? };
            let caps = unsafe { query_h264_nv12_caps(&self.fns)? };
            let tiers = compute_persistent_tiers(caps, config)?;

            let stream = unsafe { self.cuda.create_non_blocking_stream()? };
            let mut ctx_lock: CUvideoctxlock = std::ptr::null_mut();
            let rc = unsafe { (self.fns.ctx_lock_create)(&mut ctx_lock, cuda_ctx) };
            if rc != CUDA_SUCCESS || ctx_lock.is_null() {
                unsafe { self.cuda.destroy_stream(stream) };
                return Err(Error::NvdecSessionOpen(format!(
                    "cuvidCtxLockCreate failed with CUresult {rc}"
                )));
            }

            // Pre-allocate the persistent decoder at high-water coded and target dimensions:
            // - `ulWidth`/`ulHeight` = `coded_width`x`coded_height` (`coded_height > target_height`)
            //   ensures `CVidPostProc` pre-allocates BOTH output pitch buffers (at `target_width`x
            //   `target_height`) and crop/scale scratch buffers (at `coded_width`x`coded_height`)
            //   up front, so downward `cuvidReconfigureDecoder` calls up to `target_width`x
            //   `target_height` never call `cuCtxSynchronize`/`cuMemFree_v2` to grow either buffer.
            // - `ulNumDecodeSurfaces = config.num_decode_surfaces` pre-allocates the full DPB pool.
            let mut created: Option<(CUvideodecoder, PersistentTier, usize)> = None;
            let mut last_err = String::new();
            for (tier_idx, &tier) in tiers.iter().enumerate() {
                let display_area = RectShort {
                    left: 0,
                    top: 0,
                    right: tier.target_width as c_short,
                    bottom: tier.target_height as c_short,
                };
                let target_rect = RectShort {
                    left: 0,
                    top: 0,
                    right: tier.target_width as c_short,
                    bottom: tier.target_height as c_short,
                };
                let mut info = CUVIDDECODECREATEINFO {
                    ulWidth: tier.coded_width as c_ulong,
                    ulHeight: tier.coded_height as c_ulong,
                    ulNumDecodeSurfaces: config.num_decode_surfaces as c_ulong,
                    CodecType: CUDA_VIDEO_CODEC_H264,
                    ChromaFormat: CUDA_VIDEO_CHROMA_FORMAT_420,
                    ulCreationFlags: CUDA_VIDEO_CREATE_PREFER_CUVID,
                    bitDepthMinus8: 0,
                    ulIntraDecodeOnly: 0,
                    ulMaxWidth: tier.coded_width as c_ulong,
                    ulMaxHeight: tier.coded_height as c_ulong,
                    Reserved1: 0,
                    display_area,
                    OutputFormat: CUDA_VIDEO_SURFACE_FORMAT_NV12,
                    DeinterlaceMode: CUDA_VIDEO_DEINTERLACE_MODE_WEAVE,
                    ulTargetWidth: tier.target_width as c_ulong,
                    ulTargetHeight: tier.target_height as c_ulong,
                    ulNumOutputSurfaces: 2,
                    vidLock: ctx_lock,
                    target_rect,
                    enableHistogram: 0,
                    enableDecodeFeatures: 0,
                    Reserved2: [0; 3],
                };
                let mut decoder: CUvideodecoder = std::ptr::null_mut();
                let rc = unsafe { (self.fns.create_decoder)(&mut decoder, &mut info) };
                if rc == CUDA_SUCCESS && !decoder.is_null() {
                    created = Some((decoder, tier, tier_idx));
                    break;
                }
                last_err = format!(
                    "NVDEC persistent cuvidCreateDecoder (coded={}x{}, target={}x{}, {} surfaces) failed with CUresult {rc}",
                    tier.coded_width,
                    tier.coded_height,
                    tier.target_width,
                    tier.target_height,
                    config.num_decode_surfaces
                );
                if rc != CUDA_ERROR_OUT_OF_MEMORY || tier_idx + 1 >= tiers.len() {
                    break;
                }
            }

            let Some((decoder, chosen_tier, tier_idx)) = created else {
                unsafe {
                    let _ = (self.fns.ctx_lock_destroy)(ctx_lock);
                    self.cuda.destroy_stream(stream);
                }
                return Err(Error::NvdecSessionOpen(last_err));
            };

            (caps, tiers, stream, ctx_lock, decoder, chosen_tier, tier_idx > 0)
        };

        let mut session = PersistentNvdecSession {
            lib: *self,
            cuda_ctx: cuda_ctx as usize,
            stream,
            ctx_lock,
            decoder,
            caps,
            tier: chosen_tier,
            primary_dimensions: (tiers[0].target_width, tiers[0].target_height),
            used_fallback,
            allocated_surfaces: config.num_decode_surfaces,
            undrained: false,
        };

        if config.warmup {
            if let Err(err) = unsafe { warmup_persistent_session(&mut session) } {
                if !err.is_drained() {
                    session.undrained = true;
                }
                // Drop destroys handles when drained or retains them when `session.undrained`.
                return Err(err);
            }
        }

        Ok(session)
    }

    /// Decode an H.264 MP4 track into host-resident NV12 frames using a fresh per-clip
    /// NVDEC parser/decoder session.
    ///
    /// `keep_frame(display_index, timestamp)` selects whether each frame delivered in display
    /// order is copied to host memory (`Keep`), skipped without PCIe transfer (`Skip`), or
    /// terminates decoding early (`Stop`).
    ///
    /// # Safety
    /// `cuda_ctx` must be a valid, live `CUcontext`.
    pub unsafe fn decode_h264_track<F>(
        &self,
        cuda_ctx: *mut c_void,
        track: &DemuxedH264Track<'_>,
        config: &DecodeConfig,
        mut keep_frame: F,
    ) -> Result<Vec<DecodedNv12Frame>>
    where
        F: FnMut(usize, i64) -> KeepAction,
    {
        if track.samples.is_empty() {
            return Err(Error::InvalidInput("H.264 track has no samples".to_owned()));
        }
        if config.max_frames == 0 {
            return Err(Error::InvalidInput(
                "decode max_frames must be positive".to_owned(),
            ));
        }

        let _ctx_guard = unsafe { self.cuda.push_context(cuda_ctx)? };
        let stream = unsafe { self.cuda.create_non_blocking_stream()? };

        let mut ctx_lock: CUvideoctxlock = std::ptr::null_mut();
        let rc = unsafe { (self.fns.ctx_lock_create)(&mut ctx_lock, cuda_ctx) };
        if rc != CUDA_SUCCESS || ctx_lock.is_null() {
            unsafe { self.cuda.destroy_stream(stream) };
            return Err(Error::NvdecSessionOpen(format!(
                "cuvidCtxLockCreate failed with CUresult {rc}"
            )));
        }

        let mut state = DecodeState {
            lib: self,
            stream,
            ctx_lock,
            decoder: std::ptr::null_mut(),
            mode: DecodeMode::PerClip,
            config: *config,
            target_width: 0,
            target_height: 0,
            default_full_range: track.color.full_range,
            default_matrix: track.color.matrix.min(255) as u8,
            full_range: track.color.full_range,
            matrix_coefficients: track.color.matrix.min(255) as u8,
            display_count: 0,
            stopped: false,
            drained: true,
            error: None,
            frames: Vec::new(),
            keep_frame: &mut keep_frame,
        };

        let mut parser_params = CUVIDPARSERPARAMS {
            CodecType: CUDA_VIDEO_CODEC_H264,
            ulMaxNumDecodeSurfaces: DEFAULT_PERSISTENT_DECODE_SURFACES,
            ulClockRate: track.timescale.max(1),
            ulErrorThreshold: 0,
            ulMaxDisplayDelay: PARSER_MAX_DISPLAY_DELAY,
            pUserData: (&mut state as *mut DecodeState<'_, F>).cast(),
            pfnSequenceCallback: Some(sequence_callback::<F>),
            pfnDecodePicture: Some(decode_callback::<F>),
            pfnDisplayPicture: Some(display_callback::<F>),
            ..Default::default()
        };

        let mut parser: CUvideoparser = std::ptr::null_mut();
        let rc = unsafe { (self.fns.create_video_parser)(&mut parser, &mut parser_params) };
        if rc != CUDA_SUCCESS || parser.is_null() {
            unsafe {
                let _ = (self.fns.ctx_lock_destroy)(ctx_lock);
                self.cuda.destroy_stream(stream);
            }
            return Err(Error::NvdecSessionOpen(format!(
                "cuvidCreateVideoParser failed with CUresult {rc}"
            )));
        }

        let (feed_err, _) = unsafe { run_parse_and_drain(&mut state, parser, track, false) };

        // Only destroy GPU handles when the CUDA stream drain is confirmed.
        if state.drained {
            unsafe {
                let _ = (self.fns.destroy_video_parser)(parser);
                if !state.decoder.is_null() {
                    let _ = (self.fns.destroy_decoder)(state.decoder);
                }
                let _ = (self.fns.ctx_lock_destroy)(ctx_lock);
                self.cuda.destroy_stream(stream);
            }
        }

        if let Some(err) = state.error {
            return Err(err);
        }
        if let Some(err) = feed_err {
            return Err(err);
        }
        Ok(state.frames)
    }
}

/// Persistent single-instance H.264 4:2:0 8-bit NV12 decoder reused across clips via
/// `cuvidReconfigureDecoder`.
///
/// Created once before persistent GPU worker kernels launch and torn down explicitly via
/// [`Self::close`] (or `Drop`) only after confirmed drain. If any operation fails to confirm CUDA
/// stream drain, [`Self::is_undrained`] latches `true`, subsequent decodes fail closed, and GPU
/// handles are retained until process exit rather than destroyed against an undrained context.
pub struct PersistentNvdecSession {
    lib: NvdecLibrary,
    cuda_ctx: usize,
    stream: *mut c_void,
    ctx_lock: CUvideoctxlock,
    decoder: CUvideodecoder,
    caps: NvdecCapabilities,
    tier: PersistentTier,
    primary_dimensions: (u32, u32),
    used_fallback: bool,
    allocated_surfaces: u32,
    undrained: bool,
}

// SAFETY: All GPU calls take `&mut self` (or consume `self`) and push `self.cuda_ctx` before
// touching CUDA or NVDEC handles.
unsafe impl Send for PersistentNvdecSession {}

impl PersistentNvdecSession {
    /// Probed hardware capabilities of the underlying NVDEC H.264 decoder.
    pub fn capabilities(&self) -> NvdecCapabilities {
        self.caps
    }

    /// Maximum admitted target width for this session (never triggers upward pitch reallocation).
    pub fn max_width(&self) -> u32 {
        self.tier.target_width
    }

    /// Maximum admitted target height for this session (never triggers upward pitch reallocation).
    pub fn max_height(&self) -> u32 {
        self.tier.target_height
    }

    /// Maximum admitted coded H.264 width pre-allocated on this session.
    pub fn max_coded_width(&self) -> u32 {
        self.tier.coded_width
    }

    /// Maximum admitted coded H.264 height pre-allocated on this session.
    pub fn max_coded_height(&self) -> u32 {
        self.tier.coded_height
    }

    /// Pre-allocated DPB decode surface pool size.
    pub fn num_decode_surfaces(&self) -> u32 {
        self.allocated_surfaces
    }

    /// Primary target `(width, height)` requested before any OOM fallback.
    pub fn primary_dimensions(&self) -> (u32, u32) {
        self.primary_dimensions
    }

    /// Whether `open_persistent_h264_session` fell back to the secondary tier after
    /// `CUDA_ERROR_OUT_OF_MEMORY` on the primary tier.
    pub fn used_fallback(&self) -> bool {
        self.used_fallback
    }

    /// Whether a previous operation left the bound CUDA stream in an unconfirmed drain state.
    pub fn is_undrained(&self) -> bool {
        self.undrained
    }

    /// Explicitly release the persistent NVDEC decoder, context lock, and stream while the bound
    /// CUDA context is live (no-op retention if [`Self::is_undrained`] is `true`).
    pub fn close(self) {
        drop(self);
    }

    /// Decode an H.264 MP4 track by creating a fresh per-clip CPU bitstream parser and
    /// reconfiguring the persistent `CUvideodecoder` downward via `cuvidReconfigureDecoder`
    /// (zero `cuvidCreateDecoder`, `cuModuleLoadData`, or `cuMemFree_v2` calls).
    ///
    /// # Safety
    /// The `CUcontext` passed to `open_persistent_h264_session` must remain valid and live for the
    /// duration of this call.
    pub unsafe fn decode_h264_track<F>(
        &mut self,
        track: &DemuxedH264Track<'_>,
        config: &DecodeConfig,
        mut keep_frame: F,
    ) -> Result<Vec<DecodedNv12Frame>>
    where
        F: FnMut(usize, i64) -> KeepAction,
    {
        if self.undrained {
            return Err(Error::NvdecDecode {
                drained: false,
                message: "persistent NVDEC session is disabled after an unconfirmed CUDA stream drain"
                    .to_owned(),
            });
        }
        if track.samples.is_empty() {
            return Err(Error::InvalidInput("H.264 track has no samples".to_owned()));
        }
        if config.max_frames == 0 {
            return Err(Error::InvalidInput(
                "decode max_frames must be positive".to_owned(),
            ));
        }

        let _ctx_guard = unsafe { self.lib.cuda.push_context(self.cuda_ctx as *mut c_void)? };

        let mut state = DecodeState {
            lib: &self.lib,
            stream: self.stream,
            ctx_lock: self.ctx_lock,
            decoder: self.decoder,
            mode: DecodeMode::Persistent {
                tier: self.tier,
                allocated_surfaces: self.allocated_surfaces,
            },
            config: *config,
            target_width: 0,
            target_height: 0,
            default_full_range: track.color.full_range,
            default_matrix: track.color.matrix.min(255) as u8,
            full_range: track.color.full_range,
            matrix_coefficients: track.color.matrix.min(255) as u8,
            display_count: 0,
            stopped: false,
            drained: true,
            error: None,
            frames: Vec::new(),
            keep_frame: &mut keep_frame,
        };

        let mut parser_params = CUVIDPARSERPARAMS {
            CodecType: CUDA_VIDEO_CODEC_H264,
            ulMaxNumDecodeSurfaces: self.allocated_surfaces,
            ulClockRate: track.timescale.max(1),
            ulErrorThreshold: 0,
            ulMaxDisplayDelay: PARSER_MAX_DISPLAY_DELAY,
            pUserData: (&mut state as *mut DecodeState<'_, F>).cast(),
            pfnSequenceCallback: Some(sequence_callback::<F>),
            pfnDecodePicture: Some(decode_callback::<F>),
            pfnDisplayPicture: Some(display_callback::<F>),
            ..Default::default()
        };

        let mut parser: CUvideoparser = std::ptr::null_mut();
        let rc = unsafe { (self.lib.fns.create_video_parser)(&mut parser, &mut parser_params) };
        if rc != CUDA_SUCCESS || parser.is_null() {
            return Err(Error::NvdecSessionOpen(format!(
                "cuvidCreateVideoParser failed with CUresult {rc}"
            )));
        }

        let (feed_err, drained) = unsafe { run_parse_and_drain(&mut state, parser, track, true) };
        if !drained {
            self.undrained = true;
        }

        if drained {
            unsafe {
                let _ = (self.lib.fns.destroy_video_parser)(parser);
            }
        }

        if let Some(err) = state.error {
            return Err(err);
        }
        if let Some(err) = feed_err {
            return Err(err);
        }
        Ok(state.frames)
    }
}

impl Drop for PersistentNvdecSession {
    fn drop(&mut self) {
        if self.undrained {
            // Retain GPU handles until process exit after an unconfirmed stream drain.
            return;
        }
        if self.decoder.is_null() && self.ctx_lock.is_null() && self.stream.is_null() {
            return;
        }
        let Ok(_ctx_guard) = (unsafe { self.lib.cuda.push_context(self.cuda_ctx as *mut c_void) })
        else {
            return;
        };
        unsafe {
            if !self.stream.is_null() && self.lib.cuda.stream_synchronize(self.stream).is_err() {
                // Stream drain could not be confirmed; retain handles until process exit.
                return;
            }
            if !self.decoder.is_null() {
                let _ = (self.lib.fns.destroy_decoder)(self.decoder);
                self.decoder = std::ptr::null_mut();
            }
            if !self.ctx_lock.is_null() {
                let _ = (self.lib.fns.ctx_lock_destroy)(self.ctx_lock);
                self.ctx_lock = std::ptr::null_mut();
            }
            if !self.stream.is_null() {
                self.lib.cuda.destroy_stream(self.stream);
                self.stream = std::ptr::null_mut();
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PersistentTier {
    coded_width: u32,
    coded_height: u32,
    target_width: u32,
    target_height: u32,
}

#[derive(Clone, Copy)]
enum DecodeMode {
    PerClip,
    Persistent {
        tier: PersistentTier,
        allocated_surfaces: u32,
    },
}

unsafe fn query_h264_nv12_caps(fns: &CuvidFns) -> Result<NvdecCapabilities> {
    let mut caps = CUVIDDECODECAPS {
        eCodecType: CUDA_VIDEO_CODEC_H264,
        eChromaFormat: CUDA_VIDEO_CHROMA_FORMAT_420,
        nBitDepthMinus8: 0,
        ..Default::default()
    };
    let rc = unsafe { (fns.get_decoder_caps)(&mut caps) };
    if rc != CUDA_SUCCESS {
        return Err(Error::NvdecUnavailable(format!(
            "cuvidGetDecoderCaps failed with CUresult {rc}"
        )));
    }
    if caps.bIsSupported == 0 {
        return Err(Error::NvdecUnavailable(
            "NVDEC device does not support 8-bit 4:2:0 H.264 decoding".to_owned(),
        ));
    }
    if (caps.nOutputFormatMask & (1u16 << CUDA_VIDEO_SURFACE_FORMAT_NV12)) == 0 {
        return Err(Error::NvdecUnavailable(
            "NVDEC device does not support NV12 output surfaces for H.264".to_owned(),
        ));
    }
    Ok(NvdecCapabilities {
        num_nvdecs: caps.nNumNVDECs,
        min_width: caps.nMinWidth,
        min_height: caps.nMinHeight,
        max_width: caps.nMaxWidth,
        max_height: caps.nMaxHeight,
        max_mb_count: caps.nMaxMBCount,
    })
}

fn mb_count_fits(width: u32, height: u32, max_mb_count: u32) -> bool {
    if max_mb_count == 0 {
        return true;
    }
    let mbs = u64::from(width / 16).saturating_mul(u64::from(height / 16));
    mbs <= u64::from(max_mb_count)
}

fn compute_persistent_tiers(
    caps: NvdecCapabilities,
    config: &PersistentNvdecConfig,
) -> Result<Vec<PersistentTier>> {
    if config.warmup
        && (u32::from(caps.min_width) > WARMUP_H264_WIDTH
            || u32::from(caps.min_height) > WARMUP_H264_HEIGHT)
    {
        return Err(Error::NvdecUnavailable(format!(
            "NVDEC minimum coded dimensions {}x{} exceed {}x{} warmup clip",
            caps.min_width, caps.min_height, WARMUP_H264_WIDTH, WARMUP_H264_HEIGHT
        )));
    }

    let align16_up = |v: u32| v.saturating_add(15) & !15;
    let align16_down = |v: u32| v & !15;
    let floor_dim = if config.warmup { WARMUP_H264_WIDTH } else { 16 };
    let min_w = align16_up(u32::from(caps.min_width).max(floor_dim));
    let min_h = align16_up(u32::from(caps.min_height).max(floor_dim));
    let hw_w = align16_down(caps.max_width);
    let hw_h = align16_down(caps.max_height);

    if hw_w < min_w || hw_h < min_h {
        return Err(Error::NvdecUnavailable(format!(
            "NVDEC hardware limits ({}x{}..{}x{}) cannot host a persistent H.264 decoder",
            caps.min_width, caps.min_height, caps.max_width, caps.max_height
        )));
    }

    let build_tier = |req_w: u32, req_h: u32| -> Option<PersistentTier> {
        let w = align16_down(req_w.min(hw_w));
        let h = align16_down(req_h.min(hw_h));
        if w < min_w || h < min_h || !mb_count_fits(w, h, caps.max_mb_count) {
            return None;
        }
        // Pre-allocate `coded_height = target_height + 16` whenever hardware caps allow so
        // `CVidPostProc` allocates BOTH output pitch buffers at full `w x h` AND crop/scale
        // scratch buffers at `w x (h + 16)` during `cuvidCreateDecoder`. If hardware caps
        // prevent `+ 16`, trim `target_height` by 8 px (`coded_height = h`, `target_height = h - 8`)
        // and expose `target_height` as the session's consistent ceiling so no clip ever resizes upward.
        let coded_plus = h.saturating_add(16);
        let (coded_height, target_height) =
            if coded_plus <= hw_h && mb_count_fits(w, coded_plus, caps.max_mb_count) {
                (coded_plus, h)
            } else {
                let cropped = h.saturating_sub(8);
                if cropped < min_h {
                    return None;
                }
                (h, cropped)
            };
        Some(PersistentTier {
            coded_width: w,
            coded_height,
            target_width: w,
            target_height,
        })
    };

    let mut tiers = Vec::with_capacity(2);
    if let Some(primary) = build_tier(config.max_width, config.max_height) {
        tiers.push(primary);
    }
    if let Some((fb_w, fb_h)) = config.fallback_dimensions {
        if let Some(fallback) = build_tier(fb_w, fb_h) {
            if !tiers.contains(&fallback) {
                tiers.push(fallback);
            }
        }
    }
    if tiers.is_empty() {
        return Err(Error::NvdecUnavailable(format!(
            "requested persistent NVDEC dimensions ({}x{}) are incompatible with hardware limits ({}x{}..{}x{}, max_mb={})",
            config.max_width,
            config.max_height,
            caps.min_width,
            caps.min_height,
            caps.max_width,
            caps.max_height,
            caps.max_mb_count
        )));
    }
    Ok(tiers)
}

fn warmup_h264_mp4() -> Result<Vec<u8>> {
    let clip = EncodedH264Clip {
        width: WARMUP_H264_WIDTH,
        height: WARMUP_H264_HEIGHT,
        fps: 1,
        sps: WARMUP_H264_SPS.to_vec(),
        pps: WARMUP_H264_PPS.to_vec(),
        frames: vec![EncodedVideoFrame {
            data: WARMUP_H264_IDR_AVCC.to_vec(),
            keyframe: true,
        }],
    };
    mux_mp4(&clip, None)
}

unsafe fn warmup_persistent_session(session: &mut PersistentNvdecSession) -> Result<()> {
    let mp4 = warmup_h264_mp4()?;
    let limits = DemuxLimits {
        max_samples: 4,
        max_width: WARMUP_H264_WIDTH,
        max_height: WARMUP_H264_HEIGHT,
        max_pixels: u64::from(WARMUP_H264_WIDTH) * u64::from(WARMUP_H264_HEIGHT),
    };
    let track = demux_h264_mp4(&mp4, &limits)?;
    let decode_cfg = DecodeConfig {
        max_width: WARMUP_H264_WIDTH,
        max_height: WARMUP_H264_HEIGHT,
        max_frames: 1,
    };
    let frames = unsafe {
        session.decode_h264_track(&track, &decode_cfg, |display_idx, _ts| {
            if display_idx == 0 {
                KeepAction::Keep
            } else {
                KeepAction::Stop
            }
        })?
    };
    if frames.len() != 1
        || frames[0].width != WARMUP_H264_WIDTH
        || frames[0].height != WARMUP_H264_HEIGHT
    {
        return Err(Error::NvdecSessionOpen(format!(
            "NVDEC warmup decode returned unexpected output ({} frames)",
            frames.len()
        )));
    }
    Ok(())
}

fn validate_sequence_surfaces(
    min_num_decode_surfaces: u8,
    allocated_surfaces: u32,
) -> std::result::Result<u32, String> {
    let num_surfaces = u32::from(min_num_decode_surfaces).max(4);
    if num_surfaces > allocated_surfaces {
        return Err(format!(
            "H.264 stream requires {num_surfaces} DPB decode surfaces, exceeding persistent NVDEC pool capacity {allocated_surfaces}"
        ));
    }
    Ok(num_surfaces)
}

#[derive(Clone, Copy, Debug)]
struct ValidatedSequenceGeometry {
    target_width: u32,
    target_height: u32,
    display_area: RectShort,
}

fn validate_sequence_geometry(
    coded_width: u32,
    coded_height: u32,
    raw_display_area: RectInt,
    max_coded_width: u32,
    max_coded_height: u32,
    max_target_width: u32,
    max_target_height: u32,
) -> std::result::Result<ValidatedSequenceGeometry, String> {
    if coded_width == 0
        || coded_height == 0
        || coded_width > max_coded_width
        || coded_height > max_coded_height
    {
        return Err(format!(
            "coded H.264 dimensions {coded_width}x{coded_height} exceed limit {max_coded_width}x{max_coded_height}"
        ));
    }

    let valid_display_rect = raw_display_area.left >= 0
        && raw_display_area.top >= 0
        && raw_display_area.right > raw_display_area.left
        && raw_display_area.bottom > raw_display_area.top
        && (raw_display_area.right as u32) <= coded_width
        && (raw_display_area.bottom as u32) <= coded_height;

    let (width, height, display_area) = if valid_display_rect {
        let disp_w = (raw_display_area.right - raw_display_area.left) as u32;
        let disp_h = (raw_display_area.bottom - raw_display_area.top) as u32;
        (
            disp_w,
            disp_h,
            RectShort {
                left: raw_display_area.left as c_short,
                top: raw_display_area.top as c_short,
                right: raw_display_area.right as c_short,
                bottom: raw_display_area.bottom as c_short,
            },
        )
    } else {
        (
            coded_width,
            coded_height,
            RectShort {
                left: 0,
                top: 0,
                right: coded_width as c_short,
                bottom: coded_height as c_short,
            },
        )
    };

    let target_width = width.saturating_add(1) & !1;
    let target_height = height.saturating_add(1) & !1;
    if target_width == 0
        || target_height == 0
        || target_width > max_target_width
        || target_height > max_target_height
    {
        return Err(format!(
            "decoded H.264 dimensions {width}x{height} exceed limit {max_target_width}x{max_target_height}"
        ));
    }

    Ok(ValidatedSequenceGeometry {
        target_width,
        target_height,
        display_area,
    })
}

fn merge_teardown_sync_error(
    prior_state_err: Option<Error>,
    prior_feed_err: Option<Error>,
    sync_rc: c_int,
) -> Error {
    let sync_msg = format!("cuStreamSynchronize failed during NVDEC teardown: CUresult {sync_rc}");
    let message = match (prior_state_err, prior_feed_err) {
        (Some(state_err), _) => format!("{sync_msg} (prior decode error: {state_err})"),
        (None, Some(feed_err)) => format!("{sync_msg} (prior feed error: {feed_err})"),
        (None, None) => sync_msg,
    };
    Error::NvdecDecode {
        drained: false,
        message,
    }
}

unsafe fn run_parse_and_drain<F>(
    state: &mut DecodeState<'_, F>,
    parser: CUvideoparser,
    track: &DemuxedH264Track<'_>,
    always_flush_eos_when_stopped: bool,
) -> (Option<Error>, bool)
where
    F: FnMut(usize, i64) -> KeepAction,
{
    let mut annexb = Vec::new();
    let mut feed_err: Option<Error> = None;

    for (idx, sample) in track.samples.iter().enumerate() {
        if state.stopped || state.error.is_some() {
            break;
        }
        annexb.clear();
        let prepend_headers = idx == 0 || sample.keyframe;
        if let Err(e) = track.write_sample_annexb(idx, prepend_headers, &mut annexb) {
            feed_err = Some(e);
            break;
        }
        let mut packet = CUVIDSOURCEDATAPACKET {
            flags: CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE,
            payload_size: annexb.len() as c_ulong,
            payload: annexb.as_ptr(),
            timestamp: sample.pts,
        };
        let rc = unsafe { (state.lib.fns.parse_video_data)(parser, &mut packet) };
        if rc != CUDA_SUCCESS && state.error.is_none() {
            feed_err = Some(Error::NvdecDecode {
                drained: state.drained,
                message: format!("cuvidParseVideoData failed on sample {idx}: CUresult {rc}"),
            });
            break;
        }
    }

    let should_eos = feed_err.is_none()
        && state.error.is_none()
        && state.drained
        && (always_flush_eos_when_stopped || !state.stopped);
    if should_eos {
        let mut eos = CUVIDSOURCEDATAPACKET {
            flags: CUVID_PKT_ENDOFSTREAM,
            payload_size: 0,
            payload: std::ptr::null(),
            timestamp: 0,
        };
        let rc = unsafe { (state.lib.fns.parse_video_data)(parser, &mut eos) };
        if !state.stopped && rc != CUDA_SUCCESS && state.error.is_none() {
            feed_err = Some(Error::NvdecDecode {
                drained: state.drained,
                message: format!("cuvidParseVideoData EOS flush failed: CUresult {rc}"),
            });
        }
    }

    // Confirm stream drain before returning or tearing down parser/session handles.
    // Any sync failure unconditionally replaces `state.error` with an undrained error so callers
    // never miss an unconfirmed drain when an earlier drained error was already recorded.
    if state.drained {
        if let Err(rc) = unsafe { state.lib.cuda.stream_synchronize(state.stream) } {
            state.drained = false;
            state.error = Some(merge_teardown_sync_error(
                state.error.take(),
                feed_err.take(),
                rc,
            ));
        }
    }

    (feed_err, state.drained)
}

struct DecodeState<'a, F> {
    lib: &'a NvdecLibrary,
    stream: *mut c_void,
    ctx_lock: CUvideoctxlock,
    decoder: CUvideodecoder,
    mode: DecodeMode,
    config: DecodeConfig,
    target_width: u32,
    target_height: u32,
    default_full_range: bool,
    default_matrix: u8,
    full_range: bool,
    matrix_coefficients: u8,
    display_count: usize,
    stopped: bool,
    drained: bool,
    error: Option<Error>,
    frames: Vec<DecodedNv12Frame>,
    keep_frame: &'a mut F,
}

unsafe extern "system" fn sequence_callback<F>(
    user_data: *mut c_void,
    format: *mut CUVIDEOFORMAT,
) -> c_int
where
    F: FnMut(usize, i64) -> KeepAction,
{
    let state = unsafe { &mut *user_data.cast::<DecodeState<'_, F>>() };
    if state.error.is_some() || state.stopped {
        return 0;
    }
    let fmt = unsafe { &*format };
    if fmt.codec != CUDA_VIDEO_CODEC_H264 {
        state.error = Some(Error::InvalidBitstream(format!(
            "unexpected NVDEC codec {} in H.264 stream",
            fmt.codec
        )));
        return 0;
    }
    if fmt.chroma_format != CUDA_VIDEO_CHROMA_FORMAT_420 || fmt.bit_depth_luma_minus8 != 0 {
        state.error = Some(Error::InvalidInput(format!(
            "unsupported H.264 format (chroma={}, bit_depth={}); only 8-bit 4:2:0 is supported",
            fmt.chroma_format,
            8 + fmt.bit_depth_luma_minus8
        )));
        return 0;
    }

    let (max_coded_w, max_coded_h, max_target_w, max_target_h) = match state.mode {
        DecodeMode::PerClip => (
            state.config.max_width.saturating_add(15),
            state.config.max_height.saturating_add(15),
            state.config.max_width,
            state.config.max_height,
        ),
        DecodeMode::Persistent { tier, .. } => (
            tier.coded_width,
            tier.coded_height,
            state.config.max_width.min(tier.target_width),
            state.config.max_height.min(tier.target_height),
        ),
    };

    let geom = match validate_sequence_geometry(
        fmt.coded_width,
        fmt.coded_height,
        fmt.display_area,
        max_coded_w,
        max_coded_h,
        max_target_w,
        max_target_h,
    ) {
        Ok(g) => g,
        Err(message) => {
            state.error = Some(Error::InvalidInput(message));
            return 0;
        }
    };

    let num_surfaces = match state.mode {
        DecodeMode::PerClip => u32::from(fmt.min_num_decode_surfaces).max(4),
        DecodeMode::Persistent {
            allocated_surfaces, ..
        } => match validate_sequence_surfaces(fmt.min_num_decode_surfaces, allocated_surfaces) {
            Ok(count) => count,
            Err(message) => {
                state.error = Some(Error::InvalidInput(message));
                return 0;
            }
        },
    };

    match state.mode {
        DecodeMode::PerClip => {
            if !state.decoder.is_null() {
                if let Err(rc) = unsafe { state.lib.cuda.stream_synchronize(state.stream) } {
                    state.drained = false;
                    state.error = Some(Error::NvdecDecode {
                        drained: false,
                        message: format!(
                            "cuStreamSynchronize failed before decoder recreate: CUresult {rc}"
                        ),
                    });
                    return 0;
                }
                unsafe {
                    let _ = (state.lib.fns.destroy_decoder)(state.decoder);
                }
                state.decoder = std::ptr::null_mut();
            }

            let mut create_info = CUVIDDECODECREATEINFO {
                ulWidth: fmt.coded_width as c_ulong,
                ulHeight: fmt.coded_height as c_ulong,
                ulNumDecodeSurfaces: num_surfaces as c_ulong,
                CodecType: fmt.codec,
                ChromaFormat: fmt.chroma_format,
                ulCreationFlags: CUDA_VIDEO_CREATE_PREFER_CUVID,
                bitDepthMinus8: c_ulong::from(fmt.bit_depth_luma_minus8),
                ulIntraDecodeOnly: 0,
                ulMaxWidth: fmt.coded_width as c_ulong,
                ulMaxHeight: fmt.coded_height as c_ulong,
                Reserved1: 0,
                display_area: geom.display_area,
                OutputFormat: CUDA_VIDEO_SURFACE_FORMAT_NV12,
                DeinterlaceMode: CUDA_VIDEO_DEINTERLACE_MODE_WEAVE,
                ulTargetWidth: geom.target_width as c_ulong,
                ulTargetHeight: geom.target_height as c_ulong,
                ulNumOutputSurfaces: 2,
                vidLock: state.ctx_lock,
                target_rect: RectShort {
                    left: 0,
                    top: 0,
                    right: geom.target_width as c_short,
                    bottom: geom.target_height as c_short,
                },
                enableHistogram: 0,
                enableDecodeFeatures: 0,
                Reserved2: [0; 3],
            };

            let rc = unsafe { (state.lib.fns.create_decoder)(&mut state.decoder, &mut create_info) };
            if rc != CUDA_SUCCESS || state.decoder.is_null() {
                state.error = Some(Error::NvdecSessionOpen(format!(
                    "cuvidCreateDecoder failed for {}x{}: CUresult {rc}",
                    geom.target_width, geom.target_height
                )));
                return 0;
            }
        }
        DecodeMode::Persistent { .. } => {
            if let Err(rc) = unsafe { state.lib.cuda.stream_synchronize(state.stream) } {
                state.drained = false;
                state.error = Some(Error::NvdecDecode {
                    drained: false,
                    message: format!(
                        "cuStreamSynchronize failed before decoder reconfigure: CUresult {rc}"
                    ),
                });
                return 0;
            }

            let mut reconfig = CUVIDRECONFIGUREDECODERINFO {
                ulWidth: fmt.coded_width as c_uint,
                ulHeight: fmt.coded_height as c_uint,
                ulTargetWidth: geom.target_width as c_uint,
                ulTargetHeight: geom.target_height as c_uint,
                ulNumDecodeSurfaces: num_surfaces as c_uint,
                reserved1: [0; 12],
                display_area: geom.display_area,
                target_rect: RectShort {
                    left: 0,
                    top: 0,
                    right: geom.target_width as c_short,
                    bottom: geom.target_height as c_short,
                },
                reserved2: [0; 11],
            };
            let rc = unsafe { (state.lib.fns.reconfigure_decoder)(state.decoder, &mut reconfig) };
            if rc != CUDA_SUCCESS {
                state.error = Some(Error::NvdecDecode {
                    drained: state.drained,
                    message: format!(
                        "cuvidReconfigureDecoder failed for {}x{} -> {}x{} ({num_surfaces} surfaces): CUresult {rc}",
                        fmt.coded_width, fmt.coded_height, geom.target_width, geom.target_height
                    ),
                });
                return 0;
            }
        }
    }

    state.target_width = geom.target_width;
    state.target_height = geom.target_height;
    let vsd = fmt.video_signal_description;
    if vsd.matrix_coefficients != 0 && vsd.matrix_coefficients != 2 {
        state.matrix_coefficients = vsd.matrix_coefficients;
        state.full_range = vsd.full_range();
    } else {
        state.matrix_coefficients = state.default_matrix;
        state.full_range = state.default_full_range;
    }

    num_surfaces as c_int
}

unsafe extern "system" fn decode_callback<F>(
    user_data: *mut c_void,
    pic_params: *mut c_void,
) -> c_int
where
    F: FnMut(usize, i64) -> KeepAction,
{
    let state = unsafe { &mut *user_data.cast::<DecodeState<'_, F>>() };
    if state.error.is_some() || state.stopped || state.decoder.is_null() {
        return 0;
    }
    let rc = unsafe { (state.lib.fns.decode_picture)(state.decoder, pic_params) };
    if rc != CUDA_SUCCESS {
        state.error = Some(Error::NvdecDecode {
            drained: state.drained,
            message: format!("cuvidDecodePicture failed: CUresult {rc}"),
        });
        return 0;
    }
    1
}

unsafe extern "system" fn display_callback<F>(
    user_data: *mut c_void,
    disp_info: *mut CUVIDPARSERDISPINFO,
) -> c_int
where
    F: FnMut(usize, i64) -> KeepAction,
{
    let state = unsafe { &mut *user_data.cast::<DecodeState<'_, F>>() };
    if state.error.is_some() || state.stopped || state.decoder.is_null() || disp_info.is_null() {
        return 1;
    }
    let info = unsafe { &*disp_info };
    let display_idx = state.display_count;
    state.display_count += 1;

    match (state.keep_frame)(display_idx, info.timestamp) {
        KeepAction::Skip => return 1,
        KeepAction::Stop => {
            state.stopped = true;
            return 1;
        }
        KeepAction::Keep => {}
    }

    if state.frames.len() >= state.config.max_frames {
        state.stopped = true;
        return 1;
    }

    let mut proc_params = CUVIDPROCPARAMS {
        progressive_frame: info.progressive_frame,
        second_field: 0,
        top_field_first: info.top_field_first,
        unpaired_field: 0,
        output_stream: state.stream,
        ..Default::default()
    };

    let mut dev_ptr: c_ulonglong = 0;
    let mut pitch: u32 = 0;
    let rc = unsafe {
        (state.lib.fns.map_video_frame)(
            state.decoder,
            info.picture_index,
            &mut dev_ptr,
            &mut pitch,
            &mut proc_params,
        )
    };
    if rc != CUDA_SUCCESS {
        state.error = Some(Error::NvdecDecode {
            drained: state.drained,
            message: format!("cuvidMapVideoFrame64 failed: CUresult {rc}"),
        });
        return 0;
    }

    let w = state.target_width as usize;
    let h = state.target_height as usize;
    let src_pitch = pitch as usize;
    let Some(y_len) = w.checked_mul(h) else {
        let _ = unsafe { (state.lib.fns.unmap_video_frame)(state.decoder, dev_ptr) };
        state.error = Some(Error::InvalidInput("NV12 luma plane size overflows".to_owned()));
        return 0;
    };
    let Some(uv_len) = w.checked_mul(h / 2) else {
        let _ = unsafe { (state.lib.fns.unmap_video_frame)(state.decoder, dev_ptr) };
        state.error = Some(Error::InvalidInput("NV12 chroma plane size overflows".to_owned()));
        return 0;
    };

    // Allocate exact capacities without zero-filling (~13 MiB saved per 4K frame); `set_len` is
    // called only after `cuMemcpy2DAsync_v2` and `cuStreamSynchronize` confirm full initialization.
    let mut y_plane = Vec::<u8>::with_capacity(y_len);
    let mut uv_plane = Vec::<u8>::with_capacity(uv_len);

    let copy_y = unsafe {
        state.lib.cuda.memcpy_2d_d2h_async(
            dev_ptr,
            src_pitch,
            y_plane.as_mut_ptr(),
            w,
            w,
            h,
            state.stream,
        )
    };
    let uv_src = (dev_ptr as u64).saturating_add((src_pitch as u64).saturating_mul(h as u64));
    let copy_uv = copy_y.and_then(|()| unsafe {
        state.lib.cuda.memcpy_2d_d2h_async(
            uv_src,
            src_pitch,
            uv_plane.as_mut_ptr(),
            w,
            w,
            h / 2,
            state.stream,
        )
    });
    let sync_rc = unsafe { state.lib.cuda.stream_synchronize(state.stream) };

    if let Err(rc) = sync_rc {
        // Host DMA copies into `y_plane` and `uv_plane` may still be in flight on `state.stream`;
        // retain both backing allocations until process exit rather than freeing active DMA targets.
        std::mem::forget(y_plane);
        std::mem::forget(uv_plane);
        state.drained = false;
        state.error = Some(Error::NvdecDecode {
            drained: false,
            message: format!("cuStreamSynchronize failed after NV12 DtoH copy: CUresult {rc}"),
        });
        return 0;
    }

    let unmap_rc = unsafe { (state.lib.fns.unmap_video_frame)(state.decoder, dev_ptr) };

    if let Err(rc) = copy_uv {
        state.error = Some(Error::NvdecDecode {
            drained: true,
            message: format!("cuMemcpy2DAsync_v2 NV12 DtoH copy failed: CUresult {rc}"),
        });
        return 0;
    }
    if unmap_rc != CUDA_SUCCESS {
        state.error = Some(Error::NvdecDecode {
            drained: true,
            message: format!("cuvidUnmapVideoFrame64 failed: CUresult {unmap_rc}"),
        });
        return 0;
    }

    // SAFETY: Both `cuMemcpy2DAsync_v2` calls succeeded with `dst_pitch == width_bytes == w` over
    // `h` and `h / 2` rows respectively, and `cuStreamSynchronize` confirmed completion.
    unsafe {
        y_plane.set_len(y_len);
        uv_plane.set_len(uv_len);
    }

    state.frames.push(DecodedNv12Frame {
        width: state.target_width,
        height: state.target_height,
        timestamp: info.timestamp,
        y_plane,
        uv_plane,
        full_range: state.full_range,
        matrix_coefficients: state.matrix_coefficients,
    });
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typical_caps() -> NvdecCapabilities {
        NvdecCapabilities {
            num_nvdecs: 1,
            min_width: 48,
            min_height: 16,
            max_width: 4096,
            max_height: 4096,
            max_mb_count: 65_536,
        }
    }

    #[test]
    fn persistent_tiers_preallocate_coded_headroom_for_4k_and_fallback() {
        let tiers =
            compute_persistent_tiers(typical_caps(), &PersistentNvdecConfig::default()).unwrap();
        assert_eq!(
            tiers,
            vec![
                PersistentTier {
                    coded_width: 4096,
                    coded_height: 2176,
                    target_width: 4096,
                    target_height: 2160,
                },
                PersistentTier {
                    coded_width: 1920,
                    coded_height: 1104,
                    target_width: 1920,
                    target_height: 1088,
                },
            ]
        );

        // When hardware caps prevent adding +16 coded height headroom, target_height trims by 8 px
        // so output and crop scratch buffers still both pre-allocate without upward resize.
        let capped_h = NvdecCapabilities {
            max_height: 2160,
            ..typical_caps()
        };
        let tiers_capped =
            compute_persistent_tiers(capped_h, &PersistentNvdecConfig::default()).unwrap();
        assert_eq!(
            tiers_capped[0],
            PersistentTier {
                coded_width: 4096,
                coded_height: 2160,
                target_width: 4096,
                target_height: 2152,
            }
        );

        // Warmup fails closed when driver min_width/min_height exceeds 64x64 warmup clip.
        let high_min = NvdecCapabilities {
            min_width: 80,
            ..typical_caps()
        };
        assert!(compute_persistent_tiers(high_min, &PersistentNvdecConfig::default()).is_err());

        // Invalid hardware range fails closed.
        let too_small = NvdecCapabilities {
            max_width: 32,
            max_height: 32,
            ..typical_caps()
        };
        assert!(compute_persistent_tiers(too_small, &PersistentNvdecConfig::default()).is_err());
    }

    #[test]
    fn sequence_surfaces_clamps_floor_and_rejects_above_pool() {
        assert_eq!(
            validate_sequence_surfaces(1, DEFAULT_PERSISTENT_DECODE_SURFACES).unwrap(),
            4
        );
        assert_eq!(
            validate_sequence_surfaces(16, DEFAULT_PERSISTENT_DECODE_SURFACES).unwrap(),
            16
        );
        assert_eq!(
            validate_sequence_surfaces(21, DEFAULT_PERSISTENT_DECODE_SURFACES).unwrap(),
            21
        );
        let err = validate_sequence_surfaces(22, DEFAULT_PERSISTENT_DECODE_SURFACES).unwrap_err();
        assert!(err.contains("22") && err.contains("21"), "unexpected error: {err}");
    }

    #[test]
    fn sequence_geometry_handles_crop_and_guards_overflow() {
        let cropped = validate_sequence_geometry(
            640,
            368,
            RectInt {
                left: 0,
                top: 0,
                right: 640,
                bottom: 360,
            },
            4096,
            2176,
            4096,
            2160,
        )
        .unwrap();
        assert_eq!(cropped.target_width, 640);
        assert_eq!(cropped.target_height, 360);
        assert_eq!(cropped.display_area.bottom, 360);

        // Full 4096x2160 fits cleanly within 4096x2176 coded / 4096x2160 target.
        let uhd = validate_sequence_geometry(
            4096,
            2160,
            RectInt {
                left: 0,
                top: 0,
                right: 4096,
                bottom: 2160,
            },
            4096,
            2176,
            4096,
            2160,
        )
        .unwrap();
        assert_eq!((uhd.target_width, uhd.target_height), (4096, 2160));

        // u32::MAX must not overflow `(width + 1) & !1` in debug builds.
        assert!(
            validate_sequence_geometry(
                u32::MAX,
                u32::MAX,
                RectInt::default(),
                4096,
                2176,
                4096,
                2160,
            )
            .is_err()
        );
    }

    #[test]
    fn teardown_sync_failure_unconditionally_overrides_prior_drained_error() {
        let prior = Error::InvalidInput("unsupported profile".to_owned());
        assert!(prior.is_drained());
        let merged = merge_teardown_sync_error(Some(prior), None, 700);
        assert!(!merged.is_drained());
        let msg = merged.to_string();
        assert!(msg.contains("CUresult 700"), "missing sync error: {msg}");
        assert!(msg.contains("unsupported profile"), "missing prior context: {msg}");

        let feed_only = merge_teardown_sync_error(
            None,
            Some(Error::InvalidBitstream("truncated NAL".to_owned())),
            719,
        );
        assert!(!feed_only.is_drained());
        assert!(feed_only.to_string().contains("truncated NAL"));
    }

    #[test]
    fn warmup_h264_mp4_demuxes_as_single_64x64_keyframe() {
        let mp4 = warmup_h264_mp4().expect("mux 64x64 warmup MP4");
        let limits = DemuxLimits {
            max_samples: 4,
            max_width: WARMUP_H264_WIDTH,
            max_height: WARMUP_H264_HEIGHT,
            max_pixels: u64::from(WARMUP_H264_WIDTH) * u64::from(WARMUP_H264_HEIGHT),
        };
        let track = demux_h264_mp4(&mp4, &limits).expect("demux warmup MP4");
        assert_eq!((track.width, track.height), (64, 64));
        assert_eq!(track.samples.len(), 1);
        assert!(track.samples[0].keyframe);
    }
}
