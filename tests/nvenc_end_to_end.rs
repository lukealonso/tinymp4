#![cfg(feature = "nvenc")]

use std::ffi::{c_int, c_uint, c_void};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use libloading::Library;
use tinymp4::isom::{FTYP, MDAT, MOOV, read_all_boxes};
use tinymp4::{
    AudioPcmF32, H264EncodeConfig, Nv12ClipInput, NvencLibrary, mux_mp4, mux_mp4_pcm,
};

fn cuda_device_count() -> c_int {
    #[cfg(target_os = "windows")]
    let name = "nvcuda.dll";
    #[cfg(not(target_os = "windows"))]
    let name = "libcuda.so.1";
    let lib = unsafe { Library::new(name) }.expect("load libcuda");
    unsafe {
        let cu_init = *lib
            .get::<unsafe extern "system" fn(c_uint) -> c_int>(b"cuInit\0")
            .unwrap();
        let get_count = *lib
            .get::<unsafe extern "system" fn(*mut c_int) -> c_int>(b"cuDeviceGetCount\0")
            .unwrap();
        assert_eq!(cu_init(0), 0, "cuInit failed");
        let mut count = 0;
        assert_eq!(get_count(&mut count), 0, "cuDeviceGetCount failed");
        count
    }
}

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
            assert_eq!(stream_create(&mut stream, 1), 0, "cuStreamCreate failed"); // CU_STREAM_NON_BLOCKING.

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

/// Synthesize `frame_count` contiguous BT.709 limited-range NV12 frames with moving color bars.
fn synthesize_nv12_bars(width: usize, height: usize, frame_count: usize) -> Vec<u8> {
    // BT.709 limited-range (Y, Cb, Cr) for 8 classic SMPTE-style color bars.
    const BARS: [(u8, u8, u8); 8] = [
        (235, 128, 128), // White.
        (219, 16, 138),  // Yellow.
        (188, 154, 16),  // Cyan.
        (173, 42, 26),   // Green.
        (78, 214, 230),  // Magenta.
        (63, 102, 240),  // Red.
        (32, 240, 118),  // Blue.
        (16, 128, 128),  // Black.
    ];
    let frame_size = width * (height * 3 / 2);
    let mut buf = vec![0u8; frame_size * frame_count];
    for t in 0..frame_count {
        let shift = (t * 8) % width;
        let frame = &mut buf[t * frame_size..(t + 1) * frame_size];
        let (y_plane, uv_plane) = frame.split_at_mut(width * height);
        for row in 0..height {
            let y_row = &mut y_plane[row * width..(row + 1) * width];
            for (col, px) in y_row.iter_mut().enumerate() {
                let x = (col + shift) % width;
                let bar = (x * BARS.len()) / width;
                *px = BARS[bar].0;
            }
        }
        for row in 0..(height / 2) {
            let uv_row = &mut uv_plane[row * width..(row + 1) * width];
            for col in (0..width).step_by(2) {
                let x = (col + shift) % width;
                let bar = (x * BARS.len()) / width;
                uv_row[col] = BARS[bar].1;
                uv_row[col + 1] = BARS[bar].2;
            }
        }
    }
    buf
}

fn synthesize_stereo_tone(sample_rate: u32, duration_secs: usize) -> Vec<f32> {
    let n = (sample_rate as usize) * duration_secs;
    let mut planar = vec![0.0f32; n * 2];
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        planar[i] = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        planar[n + i] = 0.25 * (2.0 * std::f32::consts::PI * 554.37 * t).sin();
    }
    planar
}

#[test]
fn nvenc_h264_plus_verbatim_flac_mp4_end_to_end() {
    if std::env::var("TINYMP4_RUN_CUDA_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU test (set TINYMP4_RUN_CUDA_TESTS=1 to run)");
        return;
    }

    let cuda = TestCuda::open(0);
    let nvenc = NvencLibrary::load().expect("load NVENC");
    let caps = unsafe { nvenc.probe_h264_nv12(cuda.ctx, 1920, 1080) }.expect("probe H.264 NV12");
    assert!(caps.max_width >= 1920 && caps.max_height >= 1080);

    // Test both 640x360 (with audio) and non-256-aligned 832x480 (silent video) across
    // back-to-back sessions to verify pitch handling and zero state leakage.
    let width = 640usize;
    let height = 360usize;
    let fps = 24u32;
    let frame_count = 72usize;
    let nv12 = synthesize_nv12_bars(width, height, frame_count);
    let dev_ptr = cuda.upload(&nv12);

    let t0 = Instant::now();
    let clip = unsafe {
        nvenc.encode_nv12_clip(
            cuda.ctx,
            cuda.stream,
            &Nv12ClipInput {
                device_ptr: dev_ptr,
                width: width as u32,
                height: height as u32,
                frame_count,
                fps,
            },
            &H264EncodeConfig::default(),
        )
    }
    .expect("encode 640x360 NV12 clip");
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    cuda.free(dev_ptr);

    assert_eq!(clip.frames.len(), frame_count);
    assert!(clip.frames[0].keyframe);
    assert!(clip.frames[48].keyframe); // gop_length = 2 * 24 = 48.
    assert!(!clip.sps.is_empty() && !clip.pps.is_empty());

    let pcm = synthesize_stereo_tone(48_000, 3);
    let t_mux = Instant::now();
    let mp4 = mux_mp4_pcm(
        &clip,
        Some(AudioPcmF32 {
            sample_rate: 48_000,
            channels: 2,
            planar: &pcm,
        }),
    )
    .expect("mux AV MP4");
    let mux_ms = t_mux.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "640x360x72 + 48kHz stereo: nvenc={encode_ms:.2}ms, flac+mux={mux_ms:.2}ms, mp4={} bytes",
        mp4.len()
    );

    let top = read_all_boxes(&mp4).expect("parse output MP4 boxes");
    assert_eq!(top.len(), 3);
    assert_eq!(top[0].fourcc(), FTYP);
    assert_eq!(top[1].fourcc(), MOOV);
    assert_eq!(top[2].fourcc(), MDAT);

    // Second back-to-back clip at non-256-aligned width (832x480), silent video-only.
    let w2 = 832usize;
    let h2 = 480usize;
    let f2 = 24usize;
    let nv12_2 = synthesize_nv12_bars(w2, h2, f2);
    let dev_ptr_2 = cuda.upload(&nv12_2);
    let clip2 = unsafe {
        nvenc.encode_nv12_clip(
            cuda.ctx,
            cuda.stream,
            &Nv12ClipInput {
                device_ptr: dev_ptr_2,
                width: w2 as u32,
                height: h2 as u32,
                frame_count: f2,
                fps: 24,
            },
            &H264EncodeConfig::default(),
        )
    }
    .expect("encode 832x480 NV12 clip");
    cuda.free(dev_ptr_2);
    let mp4_silent = mux_mp4(&clip2, None).expect("mux silent MP4");
    assert_eq!(clip2.frames.len(), f2);

    // If ffmpeg/ffprobe are available, verify full decode, stream metadata, decoded
    // video pixel fidelity, and lossless audio round-trip.
    if Command::new("ffprobe").arg("-version").output().is_ok() {
        let out_dir = std::env::var_os("TINYMP4_DUMP_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let keep_files = std::env::var_os("TINYMP4_DUMP_DIR").is_some();
        let av_path = out_dir.join("tinymp4_av.mp4");
        let silent_path = out_dir.join("tinymp4_silent_832x480.mp4");
        std::fs::write(&av_path, &mp4).unwrap();
        std::fs::write(&silent_path, &mp4_silent).unwrap();

        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,codec_tag_string,width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer,nb_frames,sample_rate,channels",
                "-of",
                "compact",
            ])
            .arg(&av_path)
            .output()
            .expect("run ffprobe");
        assert!(probe.status.success(), "ffprobe failed");
        let stdout = String::from_utf8_lossy(&probe.stdout);
        eprintln!("ffprobe output:\n{stdout}");
        assert!(stdout.contains("codec_name=h264"), "missing h264: {stdout}");
        assert!(stdout.contains("codec_tag_string=avc1"), "missing avc1: {stdout}");
        assert!(stdout.contains("width=640|height=360"), "wrong dims: {stdout}");
        assert!(stdout.contains("pix_fmt=yuv420p"), "wrong pix_fmt: {stdout}");
        assert!(stdout.contains("color_range=tv"), "wrong color_range: {stdout}");
        assert!(stdout.contains("color_space=bt709"), "wrong color_space: {stdout}");
        assert!(stdout.contains("color_primaries=bt709"), "wrong primaries: {stdout}");
        assert!(stdout.contains("color_transfer=bt709"), "wrong transfer: {stdout}");
        assert!(stdout.contains("nb_frames=72"), "wrong frame count: {stdout}");
        assert!(stdout.contains("codec_name=flac"), "missing flac: {stdout}");
        assert!(stdout.contains("codec_tag_string=fLaC"), "missing fLaC: {stdout}");
        assert!(stdout.contains("sample_rate=48000|channels=2"), "wrong audio: {stdout}");

        for path in [&av_path, &silent_path] {
            let dec = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(path)
                .args(["-f", "null", "-"])
                .output()
                .expect("run ffmpeg decode check");
            assert!(
                dec.status.success() && dec.stderr.is_empty(),
                "ffmpeg decode failed for {}: {}",
                path.display(),
                String::from_utf8_lossy(&dec.stderr)
            );
        }

        // Decode frame 0 of both clips back to raw NV12 and verify every color bar's
        // center Y/Cb/Cr values match the synthesized BT.709 ground truth (catching
        // pitch skew, plane offset bugs, or chroma swap).
        const BARS: [(u8, u8, u8); 8] = [
            (235, 128, 128),
            (219, 16, 138),
            (188, 154, 16),
            (173, 42, 26),
            (78, 214, 230),
            (63, 102, 240),
            (32, 240, 118),
            (16, 128, 128),
        ];
        for (path, w, h) in [(&av_path, width, height), (&silent_path, w2, h2)] {
            let raw = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(path)
                .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "nv12", "-"])
                .output()
                .expect("decode frame 0 to nv12");
            assert!(raw.status.success(), "raw nv12 decode failed");
            let frame = raw.stdout;
            assert_eq!(frame.len(), w * (h * 3 / 2));
            let (y_plane, uv_plane) = frame.split_at(w * h);
            let mid_y = h / 2;
            let mid_uv = mid_y / 2;
            for (bar_idx, &(exp_y, exp_u, exp_v)) in BARS.iter().enumerate() {
                let col = (bar_idx * w + w / 2) / BARS.len();
                let col_even = col & !1;
                let got_y = y_plane[mid_y * w + col_even];
                let got_u = uv_plane[mid_uv * w + col_even];
                let got_v = uv_plane[mid_uv * w + col_even + 1];
                assert!(
                    got_y.abs_diff(exp_y) <= 8
                        && got_u.abs_diff(exp_u) <= 8
                        && got_v.abs_diff(exp_v) <= 8,
                    "{} bar {bar_idx}: got ({got_y},{got_u},{got_v}), expected ({exp_y},{exp_u},{exp_v})",
                    path.display()
                );
            }
        }

        // Decode audio track back to interleaved s16le and verify bit-exact lossless round-trip.
        let dec_audio = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&av_path)
            .args(["-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-"])
            .output()
            .expect("decode flac audio to s16le");
        assert!(dec_audio.status.success());
        let samples_per_ch = pcm.len() / 2;
        assert_eq!(dec_audio.stdout.len(), samples_per_ch * 2 * 2);
        for i in 0..samples_per_ch {
            let exp_l = (pcm[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let exp_r = (pcm[samples_per_ch + i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let got_l = i16::from_le_bytes([dec_audio.stdout[i * 4], dec_audio.stdout[i * 4 + 1]]);
            let got_r = i16::from_le_bytes([dec_audio.stdout[i * 4 + 2], dec_audio.stdout[i * 4 + 3]]);
            assert_eq!((got_l, got_r), (exp_l, exp_r), "audio mismatch at sample {i}");
        }

        if !keep_files {
            let _ = std::fs::remove_file(&av_path);
            let _ = std::fs::remove_file(&silent_path);
        }
    }
}

#[test]
fn nvenc_hd_720p_and_1080p_121_frames() {
    if std::env::var("TINYMP4_RUN_CUDA_TESTS").as_deref() != Ok("1") {
        return;
    }

    let cuda = TestCuda::open(0);
    let nvenc = NvencLibrary::load().expect("load NVENC");

    for (width, height, sr) in [(1280usize, 720usize, 24_000u32), (1920usize, 1080usize, 48_000u32)]
    {
        let fps = 24u32;
        let frame_count = 121usize;
        let nv12 = synthesize_nv12_bars(width, height, frame_count);
        let dev_ptr = cuda.upload(&nv12);

        let t0 = Instant::now();
        let clip = unsafe {
            nvenc.encode_nv12_clip(
                cuda.ctx,
                cuda.stream,
                &Nv12ClipInput {
                    device_ptr: dev_ptr,
                    width: width as u32,
                    height: height as u32,
                    frame_count,
                    fps,
                },
                &H264EncodeConfig::default(),
            )
        }
        .expect("encode HD clip");
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        cuda.free(dev_ptr);

        assert_eq!(clip.frames.len(), frame_count);
        assert!(clip.frames[0].keyframe);
        assert!(clip.frames[48].keyframe);
        assert!(clip.frames[96].keyframe);

        // 5.0417 s video paired with exact 5.0 s audio (verifies unequal A/V track duration).
        let pcm = synthesize_stereo_tone(sr, 5);
        let t_mux = Instant::now();
        let mp4 = mux_mp4_pcm(
            &clip,
            Some(AudioPcmF32 {
                sample_rate: sr,
                channels: 2,
                planar: &pcm,
            }),
        )
        .expect("mux HD AV MP4");
        let mux_ms = t_mux.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "{width}x{height}x{frame_count} + {sr}Hz stereo (5.0s): nvenc={enc_ms:.2}ms, flac+mux={mux_ms:.2}ms, mp4={} KiB",
            mp4.len() / 1024
        );

        if Command::new("ffmpeg").arg("-version").output().is_ok() {
            let out_dir = std::env::var_os("TINYMP4_DUMP_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let keep_files = std::env::var_os("TINYMP4_DUMP_DIR").is_some();
            let path = out_dir.join(format!("tinymp4_hd_{width}x{height}.mp4"));
            std::fs::write(&path, &mp4).unwrap();
            let dec = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&path)
                .args(["-f", "null", "-"])
                .output()
                .expect("run ffmpeg decode");
            assert!(
                dec.status.success() && dec.stderr.is_empty(),
                "ffmpeg decode failed for {width}x{height}: {}",
                String::from_utf8_lossy(&dec.stderr)
            );
            if !keep_files {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

#[test]
fn nvenc_multi_gpu_and_concurrent_sessions() {
    if std::env::var("TINYMP4_RUN_CUDA_TESTS").as_deref() != Ok("1") {
        return;
    }

    let device_count = cuda_device_count();
    assert!(device_count >= 1);
    let nvenc = Arc::new(NvencLibrary::load().expect("load NVENC"));

    // Run 1 session per visible GPU in parallel, plus a second concurrent session on GPU 0.
    let mut jobs: Vec<(c_int, usize, usize, usize)> = (0..device_count)
        .map(|dev| {
            let (w, h) = if dev % 2 == 0 { (640, 360) } else { (832, 480) };
            (dev, w, h, (dev as usize) + 1)
        })
        .collect();
    jobs.push((0, 1280, 720, 99));

    let t0 = Instant::now();
    let handles: Vec<_> = jobs
        .into_iter()
        .map(|(dev, width, height, tag)| {
            let nvenc = Arc::clone(&nvenc);
            std::thread::spawn(move || {
                let cuda = TestCuda::open(dev);
                let caps = unsafe { nvenc.probe_h264_nv12(cuda.ctx, width as u32, height as u32) }
                    .expect("probe GPU");
                assert!(caps.max_width >= width as u32);

                let frame_count = 48usize;
                let nv12 = synthesize_nv12_bars(width, height, frame_count);
                let dev_ptr = cuda.upload(&nv12);

                let clip = unsafe {
                    nvenc.encode_nv12_clip(
                        cuda.ctx,
                        cuda.stream,
                        &Nv12ClipInput {
                            device_ptr: dev_ptr,
                            width: width as u32,
                            height: height as u32,
                            frame_count,
                            fps: 24,
                        },
                        &H264EncodeConfig::default(),
                    )
                }
                .unwrap_or_else(|e| panic!("encode failed on GPU {dev} (tag {tag}): {e}"));
                cuda.free(dev_ptr);

                assert_eq!(clip.frames.len(), frame_count);
                let pcm = synthesize_stereo_tone(24_000, 2);
                let mp4 = mux_mp4_pcm(
                    &clip,
                    Some(AudioPcmF32 {
                        sample_rate: 24_000,
                        channels: 2,
                        planar: &pcm,
                    }),
                )
                .expect("mux");

                if Command::new("ffmpeg").arg("-version").output().is_ok() {
                    let path = std::env::temp_dir().join(format!("tinymp4_gpu{dev}_tag{tag}.mp4"));
                    std::fs::write(&path, &mp4).unwrap();
                    let dec = Command::new("ffmpeg")
                        .args(["-v", "error", "-i"])
                        .arg(&path)
                        .args(["-f", "null", "-"])
                        .output()
                        .expect("ffmpeg decode");
                    assert!(
                        dec.status.success() && dec.stderr.is_empty(),
                        "ffmpeg decode failed for GPU {dev} tag {tag}: {}",
                        String::from_utf8_lossy(&dec.stderr)
                    );
                    let _ = std::fs::remove_file(&path);
                }

                (dev, width, height, mp4.len())
            })
        })
        .collect();

    let results: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().expect("worker panicked"))
        .collect();
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "multi-GPU concurrent run: {} parallel sessions across {} GPUs finished in {wall_ms:.1}ms",
        results.len(),
        device_count
    );
}
