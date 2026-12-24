#![cfg(all(feature = "nvenc", feature = "nvdec"))]

use std::ffi::{c_int, c_uint, c_void};

use libloading::Library;
use tinymp4::{
    DecodeConfig, DemuxLimits, H264EncodeConfig, KeepAction, Nv12ClipInput, NvdecLibrary,
    PersistentNvdecConfig,
    NvencLibrary, demux_h264_mp4, mux_mp4,
};

struct TestCuda {
    _lib: Library,
    ctx: *mut c_void,
    stream: *mut c_void,
    dev: c_int,
    mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> c_int,
    mem_free: unsafe extern "system" fn(u64) -> c_int,
    memcpy_htod: unsafe extern "system" fn(u64, *const c_void, usize) -> c_int,
    stream_destroy: unsafe extern "system" fn(*mut c_void) -> c_int,
    primary_ctx_release: unsafe extern "system" fn(c_int) -> c_int,
}

impl TestCuda {
    fn open(device: c_int) -> Self {
        #[cfg(target_os = "windows")]
        let name = "nvcuda.dll";
        #[cfg(not(target_os = "windows"))]
        let name = "libcuda.so.1";

        let lib = unsafe { Library::new(name) }.expect("load libcuda");
        unsafe {
            let cu_init = *lib
                .get::<unsafe extern "system" fn(c_uint) -> c_int>(b"cuInit\0")
                .unwrap();
            let retain = *lib
                .get::<unsafe extern "system" fn(*mut *mut c_void, c_int) -> c_int>(
                    b"cuDevicePrimaryCtxRetain\0",
                )
                .unwrap();
            let set_ctx = *lib
                .get::<unsafe extern "system" fn(*mut c_void) -> c_int>(b"cuCtxSetCurrent\0")
                .unwrap();
            let stream_create = *lib
                .get::<unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int>(
                    b"cuStreamCreate\0",
                )
                .unwrap();
            let mem_alloc = *lib
                .get::<unsafe extern "system" fn(*mut u64, usize) -> c_int>(b"cuMemAlloc_v2\0")
                .unwrap();
            let mem_free = *lib
                .get::<unsafe extern "system" fn(u64) -> c_int>(b"cuMemFree_v2\0")
                .unwrap();
            let memcpy_htod = *lib
                .get::<unsafe extern "system" fn(u64, *const c_void, usize) -> c_int>(
                    b"cuMemcpyHtoD_v2\0",
                )
                .unwrap();
            let stream_destroy = *lib
                .get::<unsafe extern "system" fn(*mut c_void) -> c_int>(b"cuStreamDestroy_v2\0")
                .unwrap();
            let primary_ctx_release = *lib
                .get::<unsafe extern "system" fn(c_int) -> c_int>(b"cuDevicePrimaryCtxRelease_v2\0")
                .unwrap();

            assert_eq!(cu_init(0), 0, "cuInit failed");
            let mut ctx = std::ptr::null_mut();
            assert_eq!(retain(&mut ctx, device), 0, "cuDevicePrimaryCtxRetain failed");
            assert_eq!(set_ctx(ctx), 0, "cuCtxSetCurrent failed");
            let mut stream = std::ptr::null_mut();
            assert_eq!(stream_create(&mut stream, 1), 0, "cuStreamCreate failed");

            Self {
                _lib: lib,
                ctx,
                stream,
                dev: device,
                mem_alloc,
                mem_free,
                memcpy_htod,
                stream_destroy,
                primary_ctx_release,
            }
        }
    }

    fn upload(&self, data: &[u8]) -> u64 {
        let mut ptr = 0u64;
        unsafe {
            assert_eq!((self.mem_alloc)(&mut ptr, data.len()), 0, "cuMemAlloc_v2 failed");
            assert_eq!(
                (self.memcpy_htod)(ptr, data.as_ptr().cast(), data.len()),
                0,
                "cuMemcpyHtoD_v2 failed"
            );
        }
        ptr
    }

    fn free(&self, ptr: u64) {
        unsafe {
            assert_eq!((self.mem_free)(ptr), 0, "cuMemFree_v2 failed");
        }
    }
}

impl Drop for TestCuda {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.stream_destroy)(self.stream);
            let _ = (self.primary_ctx_release)(self.dev);
        }
    }
}

fn synthetic_nv12_clip(width: u32, height: u32, luma_per_frame: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let frame_bytes = w * h * 3 / 2;
    let mut out = Vec::with_capacity(frame_bytes * luma_per_frame.len());
    for &y_val in luma_per_frame {
        out.extend(std::iter::repeat_n(y_val, w * h));
        out.extend(std::iter::repeat_n(128u8, w * (h / 2)));
    }
    out
}


fn encode_nv12_mp4_fixture(
    cuda: &TestCuda,
    nvenc: Option<&NvencLibrary>,
    width: u32,
    height: u32,
    raw_nv12: &[u8],
    frame_count: usize,
    fps: u32,
    gop_length: u32,
) -> Vec<u8> {
    if let Some(nvenc) = nvenc {
        let dptr = cuda.upload(raw_nv12);
        let res = unsafe {
            nvenc.encode_nv12_clip(
                cuda.ctx,
                cuda.stream,
                &Nv12ClipInput {
                    device_ptr: dptr,
                    width,
                    height,
                    frame_count,
                    fps,
                },
                &H264EncodeConfig {
                    target_quality: 16,
                    gop_length,
                },
            )
        };
        cuda.free(dptr);
        match res {
            Ok(clip) => return mux_mp4(&clip, None).expect("mux NVENC fixture MP4"),
            Err(tinymp4::Error::NvencUnavailable(_) | tinymp4::Error::NvencSessionOpen(_)) => {
                // NVDEC-only GPUs (such as SM103 / datacenter GPUs without NVENC) fall back to
                // CPU libx264 via ffmpeg for synthesizing H.264 test fixtures.
            }
            Err(err) => panic!("NVENC encode fixture failed: {err}"),
        }
    }

    use std::io::Write;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let out_path = std::env::temp_dir().join(format!(
        "tinymp4-nvdec-fixture-{}-{}-{width}x{height}.mp4",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-g",
            &gop_length.to_string(),
            "-keyint_min",
            &gop_length.to_string(),
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-video_track_timescale",
            &fps.to_string(),
            "-movflags",
            "+faststart",
        ])
        .arg(&out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg libx264 fallback (GPU lacks NVENC)");
    child
        .stdin
        .take()
        .expect("ffmpeg stdin")
        .write_all(raw_nv12)
        .expect("write raw NV12 to ffmpeg");
    let output = child.wait_with_output().expect("wait for ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg libx264 fixture encode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out_path).expect("read ffmpeg MP4 fixture");
    let _ = std::fs::remove_file(&out_path);
    bytes
}

#[test]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn nvenc_mux_demux_nvdec_roundtrip_and_early_stop() {
    let cuda = TestCuda::open(0);
    let nvenc = NvencLibrary::load().ok();
    let nvdec = NvdecLibrary::load().expect("load NVDEC");

    let caps = unsafe { nvdec.probe_h264_nv12(cuda.ctx) }.expect("probe NVDEC H.264 NV12");
    assert!(caps.max_width >= 1920);
    assert!(caps.max_height >= 1080);

    let (width, height) = (256u32, 192u32);
    let lumas = [32u8, 64, 96, 128, 160, 192, 210, 224];
    let raw = synthetic_nv12_clip(width, height, &lumas);
    let mp4 = encode_nv12_mp4_fixture(&cuda, nvenc.as_ref(), width, height, &raw, lumas.len(), 4, 4);
    let track = demux_h264_mp4(&mp4, &DemuxLimits::default()).expect("demux MP4");
    assert_eq!(track.width, width);
    assert_eq!(track.height, height);
    assert_eq!(track.samples.len(), lumas.len());

    // 1. Decode every even frame (0, 2, 4, 6) and check luma accuracy.
    let kept = unsafe {
        nvdec.decode_h264_track(cuda.ctx, &track, &DecodeConfig::default(), |idx, _| {
            if idx % 2 == 0 {
                KeepAction::Keep
            } else {
                KeepAction::Skip
            }
        })
    }
    .expect("NVDEC decode");
    assert_eq!(kept.len(), 4);
    for (slot, frame) in kept.iter().enumerate() {
        let src_idx = slot * 2;
        assert_eq!(frame.width, width);
        assert_eq!(frame.height, height);
        assert_eq!(frame.timestamp, src_idx as i64);
        assert_eq!(frame.y_plane.len(), (width * height) as usize);
        assert_eq!(frame.uv_plane.len(), (width * height / 2) as usize);
        let mean_y: f64 =
            frame.y_plane.iter().map(|&v| f64::from(v)).sum::<f64>() / frame.y_plane.len() as f64;
        assert!(
            (mean_y - f64::from(lumas[src_idx])).abs() < 6.0,
            "frame {src_idx} mean Y {mean_y:.1} diverged from {}",
            lumas[src_idx]
        );
    }

    // 2. Verify KeepAction::Stop terminates early after 2 frames.
    let mut seen = 0usize;
    let early = unsafe {
        nvdec.decode_h264_track(cuda.ctx, &track, &DecodeConfig::default(), |idx, _| {
            seen += 1;
            if idx < 2 {
                KeepAction::Keep
            } else {
                KeepAction::Stop
            }
        })
    }
    .expect("NVDEC early stop");
    assert_eq!(early.len(), 2);
    assert!(seen <= 4, "expected early stop before decoding full clip, saw {seen}");
}

#[test]
#[ignore = "requires an NVIDIA GPU with NVDEC"]
fn persistent_nvdec_session_reconfigures_cropped_chroma_and_4k() {
    let cuda = TestCuda::open(0);
    let nvenc = NvencLibrary::load().ok();
    let nvdec = NvdecLibrary::load().expect("load NVDEC");

    let mem_get_info = unsafe {
        *cuda
            ._lib
            .get::<unsafe extern "system" fn(*mut usize, *mut usize) -> c_int>(b"cuMemGetInfo_v2\0")
            .expect("load cuMemGetInfo_v2")
    };
    let free_bytes = || -> usize {
        let mut free = 0usize;
        let mut total = 0usize;
        assert_eq!(unsafe { mem_get_info(&mut free, &mut total) }, 0, "cuMemGetInfo_v2 failed");
        free
    };
    let free_before_open = free_bytes();
    let mut session = unsafe {
        nvdec.open_persistent_h264_session(cuda.ctx, &PersistentNvdecConfig::default())
    }
    .expect("open persistent NVDEC session");
    let free_after_open = free_bytes();
    println!(
        "VRAM_PROBE open_persistent_h264_session: coded={}x{} target={}x{} surfaces={} used_fallback={} delta_bytes={} ({:.2} MiB)",
        session.max_coded_width(),
        session.max_coded_height(),
        session.max_width(),
        session.max_height(),
        session.num_decode_surfaces(),
        session.used_fallback(),
        free_before_open.saturating_sub(free_after_open),
        free_before_open.saturating_sub(free_after_open) as f64 / (1024.0 * 1024.0),
    );
    assert!(!session.is_undrained());
    assert!(session.max_width() >= 1920);
    assert!(session.max_height() >= 1080);

    let encode_and_demux = |w: u32, h: u32, raw: &[u8], count: usize| {
        encode_nv12_mp4_fixture(&cuda, nvenc.as_ref(), w, h, raw, count, 4, 4)
    };

    // 1. Non-16-aligned cropped clip (256x180 -> coded_height=192) with saturated chroma bands:
    // top half red (Y=63, U=102, V=240), bottom half blue (Y=32, U=240, V=118).
    let (cw, ch) = (256u32, 180u32);
    let mut crop_nv12 = Vec::with_capacity((cw * ch * 3 / 2) as usize * 4);
    for _ in 0..4 {
        crop_nv12.extend(std::iter::repeat_n(63u8, (cw * 90) as usize));
        crop_nv12.extend(std::iter::repeat_n(32u8, (cw * 90) as usize));
        for _ in 0..((cw / 2) * 45) {
            crop_nv12.push(102);
            crop_nv12.push(240);
        }
        for _ in 0..((cw / 2) * 45) {
            crop_nv12.push(240);
            crop_nv12.push(118);
        }
    }
    let crop_mp4 = encode_and_demux(cw, ch, &crop_nv12, 4);
    let crop_track = demux_h264_mp4(&crop_mp4, &DemuxLimits::default()).expect("demux 256x180");
    let crop_frames = unsafe {
        session.decode_h264_track(&crop_track, &DecodeConfig::default(), |_, _| KeepAction::Keep)
    }
    .expect("decode 256x180");
    assert_eq!(crop_frames.len(), 4);
    assert_eq!((crop_frames[0].width, crop_frames[0].height), (256, 180));
    // Verify UV values at top (chroma row 20) and near bottom edge (chroma row 86 of 90).
    let top_uv = 20 * (cw as usize) + 128;
    let bot_uv = 86 * (cw as usize) + 128;
    assert!(crop_frames[0].uv_plane[top_uv + 1] > 200, "expected high V (red) in top half");
    assert!(crop_frames[0].uv_plane[bot_uv] > 200, "expected high U (blue) near bottom edge");

    // 2. Full active tier clip (4096x2160 on 4K GPUs) without upward reallocation.
    let (tw, th) = (session.max_width(), session.max_height());
    let mut tier_nv12 = Vec::with_capacity((tw * th * 3 / 2) as usize * 2);
    for _ in 0..2 {
        tier_nv12.extend(std::iter::repeat_n(173u8, (tw * th) as usize));
        for _ in 0..((tw / 2) * (th / 2)) {
            tier_nv12.push(42);
            tier_nv12.push(26);
        }
    }
    let tier_mp4 = encode_and_demux(tw, th, &tier_nv12, 2);
    let tier_limits = DemuxLimits {
        max_width: tw,
        max_height: th,
        max_pixels: u64::from(tw) * u64::from(th),
        ..DemuxLimits::default()
    };
    let tier_track = demux_h264_mp4(&tier_mp4, &tier_limits).expect("demux full-tier");
    let tier_frames = unsafe {
        session.decode_h264_track(&tier_track, &DecodeConfig::default(), |_, _| KeepAction::Keep)
    }
    .expect("decode full-tier");
    assert_eq!(tier_frames.len(), 2);
    assert_eq!((tier_frames[0].width, tier_frames[0].height), (tw, th));
    let free_after_4k = free_bytes();
    assert!(!session.is_undrained());
    session.close();
    let free_after_close = free_bytes();
    println!(
        "VRAM_PROBE post_4k_delta_mib={:.2} post_close_delta_mib={:.2}",
        free_before_open.saturating_sub(free_after_4k) as f64 / (1024.0 * 1024.0),
        free_before_open.saturating_sub(free_after_close) as f64 / (1024.0 * 1024.0),
    );
}
