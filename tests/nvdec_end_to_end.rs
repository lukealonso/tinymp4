#![cfg(all(feature = "nvenc", feature = "nvdec"))]

use std::ffi::{c_int, c_uint, c_void};

use libloading::Library;
use tinymp4::{
    DecodeConfig, DemuxLimits, H264EncodeConfig, KeepAction, Nv12ClipInput, NvdecLibrary,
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

#[test]
#[ignore = "requires an NVIDIA GPU with NVENC and NVDEC"]
fn nvenc_mux_demux_nvdec_roundtrip_and_early_stop() {
    let cuda = TestCuda::open(0);
    let nvenc = NvencLibrary::load().expect("load NVENC");
    let nvdec = NvdecLibrary::load().expect("load NVDEC");

    let caps = unsafe { nvdec.probe_h264_nv12(cuda.ctx) }.expect("probe NVDEC H.264 NV12");
    assert!(caps.max_width >= 1920);
    assert!(caps.max_height >= 1080);

    let (width, height) = (256u32, 192u32);
    let lumas = [32u8, 64, 96, 128, 160, 192, 210, 224];
    let raw = synthetic_nv12_clip(width, height, &lumas);
    let dptr = cuda.upload(&raw);
    let clip = unsafe {
        nvenc.encode_nv12_clip(
            cuda.ctx,
            cuda.stream,
            &Nv12ClipInput {
                device_ptr: dptr,
                width,
                height,
                frame_count: lumas.len(),
                fps: 4,
            },
            &H264EncodeConfig {
                target_quality: 16,
                gop_length: 4,
            },
        )
    }
    .expect("NVENC encode");
    cuda.free(dptr);

    let mp4 = mux_mp4(&clip, None).expect("mux MP4");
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
