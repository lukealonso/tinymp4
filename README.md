# tinymp4

Minimal Rust media crate providing:

- **NVENC H.264 encoder** (`tinymp4::nvenc`, feature `nvenc`, enabled by default): dynamically loads `libnvidia-encode.so.1` / `nvEncodeAPI64.dll` (pinned to NVENC API 12.0) and `libcuda.so.1` / `nvcuda.dll` at run time without CUDA toolkit or Video Codec SDK build headers. Encodes contiguous device-resident BT.709 limited-range NV12 clips (`[T, H * 3 / 2, W]`, `uint8`) using per-clip RAII sessions, 2-slot ping-pong staging (`cuMemAllocPitch` + `cuMemcpy2DAsync`), and IPPP (`frameIntervalP = 1`, no B-frames) H.264 High 4:2:0 into 4-byte length-prefixed AVCC frames.
- **Pure-Rust verbatim FLAC encoder** (`tinymp4::flac`): encodes planar `f32` PCM (`[C, S]`, 1–8 channels, any RFC 9639 sample rate up to 655,350 Hz) into 16-bit RFC 9639 `SUBFRAME_VERBATIM` FLAC frames and `STREAMINFO` metadata, with optional standalone `.flac` output.
- **Fast-start ISOBMFF MP4 muxer** (`tinymp4::isom`, `tinymp4::mux`): typed ISO-BMFF box tree with two-pass size computation, emitting single-pass fast-start (`ftyp` -> `moov` -> `mdat`) MP4 files carrying `avc1`/`avcC`/`colr` (`nclx` BT.709 limited) and optional `fLaC`/`dfLa` audio tracks.

## Build and test

```sh
# CPU unit tests (no GPU or NVIDIA driver required):
cargo test --no-default-features
cargo test

# Live GPU end-to-end NVENC + verbatim FLAC + MP4 test (verifies decode via ffmpeg/ffprobe if present):
TINYMP4_RUN_CUDA_TESTS=1 cargo test --test nvenc_end_to_end -- --nocapture
```
