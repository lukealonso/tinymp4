mod cuda;
mod sys;

use std::ffi::{c_int, c_ulong, c_ulonglong, c_void};

use libloading::Library;

use crate::demux::DemuxedH264Track;
use crate::error::{Error, Result};
use cuda::CudaDriver;
use sys::*;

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

/// Bounds applied to an NVDEC H.264 decode session.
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

struct CuvidFns {
    get_decoder_caps: CuvidGetDecoderCaps,
    ctx_lock_create: CuvidCtxLockCreate,
    ctx_lock_destroy: CuvidCtxLockDestroy,
    create_video_parser: CuvidCreateVideoParser,
    parse_video_data: CuvidParseVideoData,
    destroy_video_parser: CuvidDestroyVideoParser,
    create_decoder: CuvidCreateDecoder,
    destroy_decoder: CuvidDestroyDecoder,
    decode_picture: CuvidDecodePicture,
    map_video_frame: CuvidMapVideoFrame64,
    unmap_video_frame: CuvidUnmapVideoFrame64,
}

/// Dynamically loaded NVDEC (`libnvcuvid` / `nvcuvid.dll`) and CUDA driver entry points.
pub struct NvdecLibrary {
    _cuvid_lib: Library,
    cuda: CudaDriver,
    fns: CuvidFns,
}

// SAFETY: Loaded driver function tables are process-global and thread-safe.
unsafe impl Send for NvdecLibrary {}
unsafe impl Sync for NvdecLibrary {}

impl NvdecLibrary {
    /// Dynamically load `libnvcuvid` (or `nvcuvid.dll` on Windows) and `libcuda`.
    pub fn load() -> Result<Self> {
        let cuda = CudaDriver::load()?;

        #[cfg(target_os = "windows")]
        let lib_name = "nvcuvid.dll";
        #[cfg(not(target_os = "windows"))]
        let lib_name = "libnvcuvid.so.1";

        let cuvid_lib = unsafe { Library::new(lib_name) }.map_err(|e| {
            Error::NvdecUnavailable(format!(
                "failed to load {lib_name} (ensure an NVDEC-capable GPU and, in containers, NVIDIA 'video' capability): {e}"
            ))
        })?;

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
            destroy_decoder: load_sym!("cuvidDestroyDecoder", CuvidDestroyDecoder),
            decode_picture: load_sym!("cuvidDecodePicture", CuvidDecodePicture),
            map_video_frame: load_sym!("cuvidMapVideoFrame64", CuvidMapVideoFrame64),
            unmap_video_frame: load_sym!("cuvidUnmapVideoFrame64", CuvidUnmapVideoFrame64),
        };

        Ok(Self {
            _cuvid_lib: cuvid_lib,
            cuda,
            fns,
        })
    }

    /// Query NVDEC H.264 4:2:0 8-bit NV12 decode capabilities on `cuda_ctx`.
    ///
    /// # Safety
    /// `cuda_ctx` must be a valid, live `CUcontext`.
    pub unsafe fn probe_h264_nv12(&self, cuda_ctx: *mut c_void) -> Result<NvdecCapabilities> {
        let _ctx_guard = unsafe { self.cuda.push_context(cuda_ctx)? };
        let mut caps = CUVIDDECODECAPS {
            eCodecType: CUDA_VIDEO_CODEC_H264,
            eChromaFormat: CUDA_VIDEO_CHROMA_FORMAT_420,
            nBitDepthMinus8: 0,
            ..Default::default()
        };
        let rc = unsafe { (self.fns.get_decoder_caps)(&mut caps) };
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
            ulMaxNumDecodeSurfaces: 20,
            ulClockRate: track.timescale.max(1),
            ulErrorThreshold: 0,
            ulMaxDisplayDelay: 4,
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
            let rc = unsafe { (self.fns.parse_video_data)(parser, &mut packet) };
            if rc != CUDA_SUCCESS && state.error.is_none() {
                feed_err = Some(Error::NvdecDecode {
                    drained: state.drained,
                    message: format!("cuvidParseVideoData failed on sample {idx}: CUresult {rc}"),
                });
                break;
            }
        }

        if feed_err.is_none() && state.error.is_none() && !state.stopped {
            let mut eos = CUVIDSOURCEDATAPACKET {
                flags: CUVID_PKT_ENDOFSTREAM,
                payload_size: 0,
                payload: std::ptr::null(),
                timestamp: 0,
            };
            let rc = unsafe { (self.fns.parse_video_data)(parser, &mut eos) };
            if rc != CUDA_SUCCESS && state.error.is_none() {
                feed_err = Some(Error::NvdecDecode {
                    drained: state.drained,
                    message: format!("cuvidParseVideoData EOS flush failed: CUresult {rc}"),
                });
            }
        }

        // Confirm stream drain before destroying NVDEC/CUDA resources.
        if state.drained {
            if let Err(rc) = unsafe { self.cuda.stream_synchronize(stream) } {
                state.drained = false;
                if state.error.is_none() {
                    state.error = Some(Error::NvdecDecode {
                        drained: false,
                        message: format!("cuStreamSynchronize failed during NVDEC teardown: CUresult {rc}"),
                    });
                }
            }
        }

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

struct DecodeState<'a, F> {
    lib: &'a NvdecLibrary,
    stream: *mut c_void,
    ctx_lock: CUvideoctxlock,
    decoder: CUvideodecoder,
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

    let disp_w = fmt
        .display_area
        .right
        .saturating_sub(fmt.display_area.left)
        .max(0) as u32;
    let disp_h = fmt
        .display_area
        .bottom
        .saturating_sub(fmt.display_area.top)
        .max(0) as u32;
    let width = if disp_w > 0 { disp_w } else { fmt.coded_width };
    let height = if disp_h > 0 { disp_h } else { fmt.coded_height };
    let target_width = (width + 1) & !1;
    let target_height = (height + 1) & !1;

    if width == 0
        || height == 0
        || target_width > state.config.max_width
        || target_height > state.config.max_height
    {
        state.error = Some(Error::InvalidInput(format!(
            "decoded H.264 dimensions {width}x{height} exceed limit {}x{}",
            state.config.max_width, state.config.max_height
        )));
        return 0;
    }

    let num_surfaces = u32::from(fmt.min_num_decode_surfaces).max(4);

    if !state.decoder.is_null() {
        if let Err(rc) = unsafe { state.lib.cuda.stream_synchronize(state.stream) } {
            state.drained = false;
            state.error = Some(Error::NvdecDecode {
                drained: false,
                message: format!("cuStreamSynchronize failed before decoder recreate: CUresult {rc}"),
            });
            return 0;
        }
        unsafe {
            let _ = (state.lib.fns.destroy_decoder)(state.decoder);
        }
        state.decoder = std::ptr::null_mut();
    }

    let display_area = if disp_w > 0 && disp_h > 0 {
        RectShort {
            left: fmt.display_area.left as i16,
            top: fmt.display_area.top as i16,
            right: fmt.display_area.right as i16,
            bottom: fmt.display_area.bottom as i16,
        }
    } else {
        RectShort {
            left: 0,
            top: 0,
            right: width as i16,
            bottom: height as i16,
        }
    };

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
        display_area,
        OutputFormat: CUDA_VIDEO_SURFACE_FORMAT_NV12,
        DeinterlaceMode: CUDA_VIDEO_DEINTERLACE_MODE_WEAVE,
        ulTargetWidth: target_width as c_ulong,
        ulTargetHeight: target_height as c_ulong,
        ulNumOutputSurfaces: 2,
        vidLock: state.ctx_lock,
        target_rect: RectShort {
            left: 0,
            top: 0,
            right: target_width as i16,
            bottom: target_height as i16,
        },
        enableHistogram: 0,
        enableDecodeFeatures: 0,
        Reserved2: [0; 3],
    };

    let rc = unsafe { (state.lib.fns.create_decoder)(&mut state.decoder, &mut create_info) };
    if rc != CUDA_SUCCESS || state.decoder.is_null() {
        state.error = Some(Error::NvdecSessionOpen(format!(
            "cuvidCreateDecoder failed for {target_width}x{target_height}: CUresult {rc}"
        )));
        return 0;
    }

    state.target_width = target_width;
    state.target_height = target_height;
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
    let mut y_plane = vec![0u8; w * h];
    let mut uv_plane = vec![0u8; w * (h / 2)];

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
