use crate::error::{Error, Result};

const DEFAULT_BLOCK_SIZE: usize = 4096;
const MIN_STREAM_SAMPLES: usize = 16;
const MAX_SAMPLE_RATE: u32 = 655_350;

/// Planar `f32` PCM audio matching `[C, S]` layout with nominal `[-1.0, 1.0]` samples.
#[derive(Clone, Copy, Debug)]
pub struct AudioPcmF32<'a> {
    pub sample_rate: u32,
    pub channels: u8,
    pub planar: &'a [f32],
}

impl<'a> AudioPcmF32<'a> {
    pub fn samples_per_channel(&self) -> Result<usize> {
        if self.channels == 0 || self.channels > 8 {
            return Err(Error::InvalidInput(format!(
                "audio channels must be in 1..=8, got {}",
                self.channels
            )));
        }
        if self.sample_rate == 0 || self.sample_rate > MAX_SAMPLE_RATE {
            return Err(Error::InvalidInput(format!(
                "audio sample_rate must be in 1..={MAX_SAMPLE_RATE}, got {}",
                self.sample_rate
            )));
        }
        let ch = usize::from(self.channels);
        if !self.planar.len().is_multiple_of(ch) {
            return Err(Error::InvalidInput(format!(
                "planar audio length {} is not divisible by channel count {}",
                self.planar.len(),
                self.channels
            )));
        }
        let samples = self.planar.len() / ch;
        if samples < MIN_STREAM_SAMPLES {
            return Err(Error::InvalidInput(format!(
                "audio must contain at least {MIN_STREAM_SAMPLES} samples per channel, got {samples}"
            )));
        }
        Ok(samples)
    }
}

/// One encoded RFC 9639 FLAC frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlacFrame {
    pub sample_count: u32,
    pub data: Vec<u8>,
}

/// Complete RFC 9639 FLAC stream ready for MP4 (`fLaC`/`dfLa`) or standalone `.flac` output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedFlacClip {
    pub sample_rate: u32,
    pub channels: u8,
    pub bits_per_sample: u8,
    pub total_samples: u64,
    /// Raw 34-byte STREAMINFO payload (without the 4-byte metadata block header).
    pub streaminfo: [u8; 34],
    pub frames: Vec<FlacFrame>,
}

impl EncodedFlacClip {
    /// Emit a standalone `.flac` file (`fLaC` marker + STREAMINFO + frames).
    pub fn to_standalone_flac(&self) -> Vec<u8> {
        let frames_len: usize = self.frames.iter().map(|f| f.data.len()).sum();
        let mut out = Vec::with_capacity(4 + 4 + 34 + frames_len);
        out.extend_from_slice(b"fLaC");
        out.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
        out.extend_from_slice(&self.streaminfo);
        for frame in &self.frames {
            out.extend_from_slice(&frame.data);
        }
        out
    }
}

/// Encode planar `f32` PCM into 16-bit RFC 9639 `SUBFRAME_VERBATIM` FLAC frames.
pub fn encode_verbatim_flac(audio: AudioPcmF32<'_>) -> Result<EncodedFlacClip> {
    let total_samples = audio.samples_per_channel()?;
    let channels = usize::from(audio.channels);
    let block_size = DEFAULT_BLOCK_SIZE.min(total_samples);
    let num_frames = total_samples.div_ceil(block_size);

    let mut frames = Vec::with_capacity(num_frames);
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;

    let (sr_code, extra_sr) = encode_sample_rate(audio.sample_rate);
    let ch_assign = audio.channels - 1; // RFC 9639 independent channels 0..=7.
    let bps_code = 0x04u8; // 16 bits per sample.

    let mut pos = 0usize;
    for frame_idx in 0..num_frames {
        let n = block_size.min(total_samples - pos);
        let (bs_code, extra_bs) = encode_block_size(n);

        // Header (~16 bytes) + channels * (1 byte subframe tag + 2*n PCM bytes) + 2 byte CRC-16.
        let mut frame = Vec::with_capacity(18 + channels * (1 + n * 2));
        frame.push(0xFF);
        frame.push(0xF8); // Sync code + fixed blocksize strategy (0).
        frame.push((bs_code << 4) | sr_code);
        frame.push((ch_assign << 4) | (bps_code << 1));
        encode_utf8_number(frame_idx as u64, &mut frame)?;

        match extra_bs {
            ExtraBlockSize::None => {}
            ExtraBlockSize::U8(v) => frame.push(v),
            ExtraBlockSize::U16(v) => frame.extend_from_slice(&v.to_be_bytes()),
        }
        match extra_sr {
            ExtraSampleRate::None => {}
            ExtraSampleRate::U16(v) => frame.extend_from_slice(&v.to_be_bytes()),
        }

        let header_crc = crc8(&frame);
        frame.push(header_crc);

        for ch in 0..channels {
            let ch_offset = ch * total_samples + pos;
            let samples = &audio.planar[ch_offset..ch_offset + n];
            // Subframe header: 0 (pad) | 000001 (SUBFRAME_VERBATIM) | 0 (no wasted bits).
            frame.push(0x02);
            for &s in samples {
                let q = f32_to_i16(s);
                frame.extend_from_slice(&q.to_be_bytes());
            }
        }

        let frame_crc = crc16(&frame);
        frame.extend_from_slice(&frame_crc.to_be_bytes());

        let frame_len = u32::try_from(frame.len()).map_err(|_| {
            Error::InvalidInput("encoded FLAC frame exceeds u32 length".to_owned())
        })?;
        min_frame_size = min_frame_size.min(frame_len);
        max_frame_size = max_frame_size.max(frame_len);

        frames.push(FlacFrame {
            sample_count: n as u32,
            data: frame,
        });
        pos += n;
    }

    let min_fs = if min_frame_size <= 0xFF_FFFF {
        min_frame_size
    } else {
        0
    };
    let max_fs = if max_frame_size <= 0xFF_FFFF {
        max_frame_size
    } else {
        0
    };
    let streaminfo = build_streaminfo(
        block_size as u16,
        block_size as u16,
        min_fs,
        max_fs,
        audio.sample_rate,
        audio.channels,
        16,
        total_samples as u64,
    )?;

    Ok(EncodedFlacClip {
        sample_rate: audio.sample_rate,
        channels: audio.channels,
        bits_per_sample: 16,
        total_samples: total_samples as u64,
        streaminfo,
        frames,
    })
}

/// Streaming RFC 9639 verbatim 16-bit FLAC encoder using variable-blocksize framing.
///
/// Emits a standard `fLaC` + `STREAMINFO` header (`total_samples = 0` per RFC 9639 §8.2)
/// followed by one or more `SUBFRAME_VERBATIM` frames per pushed planar `f32` chunk.
pub struct FlacStreamEncoder {
    sample_rate: u32,
    channels: u8,
    samples_emitted: u64,
}

impl FlacStreamEncoder {
    /// Validate stream geometry and construct a streaming FLAC encoder.
    pub fn new(sample_rate: u32, channels: u8) -> Result<Self> {
        if channels == 0 || channels > 8 {
            return Err(Error::InvalidInput(format!(
                "audio channels must be in 1..=8, got {channels}"
            )));
        }
        if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
            return Err(Error::InvalidInput(format!(
                "audio sample_rate must be in 1..={MAX_SAMPLE_RATE}, got {sample_rate}"
            )));
        }
        Ok(Self {
            sample_rate,
            channels,
            samples_emitted: 0,
        })
    }

    /// Emit the 42-byte `fLaC` stream marker and `STREAMINFO` metadata block.
    pub fn header(&self) -> Result<Vec<u8>> {
        let streaminfo = build_streaminfo(
            16,
            DEFAULT_BLOCK_SIZE as u16,
            0,
            0,
            self.sample_rate,
            self.channels,
            16,
            0,
        )?;
        let mut out = Vec::with_capacity(4 + 4 + 34);
        out.extend_from_slice(b"fLaC");
        out.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
        out.extend_from_slice(&streaminfo);
        Ok(out)
    }

    /// Encode one planar `f32` chunk (`[C, S]`) into variable-blocksize FLAC frame bytes.
    /// Returns an empty `Vec` if `planar` is empty.
    pub fn push_chunk(&mut self, planar: &[f32]) -> Result<Vec<u8>> {
        if planar.is_empty() {
            return Ok(Vec::new());
        }
        let channels = usize::from(self.channels);
        if !planar.len().is_multiple_of(channels) {
            return Err(Error::InvalidInput(format!(
                "planar audio length {} is not divisible by channel count {}",
                planar.len(),
                self.channels
            )));
        }
        let chunk_samples = planar.len() / channels;
        let (sr_code, extra_sr) = encode_sample_rate(self.sample_rate);
        let ch_assign = self.channels - 1;
        let bps_code = 0x04u8;

        let mut out = Vec::with_capacity(
            chunk_samples.div_ceil(DEFAULT_BLOCK_SIZE) * 18 + channels * (1 + chunk_samples * 2),
        );
        let mut pos = 0usize;
        while pos < chunk_samples {
            let n = DEFAULT_BLOCK_SIZE.min(chunk_samples - pos);
            let (bs_code, extra_bs) = encode_block_size(n);
            let frame_start = out.len();
            out.push(0xFF);
            out.push(0xF9); // Sync code + variable blocksize strategy (1).
            out.push((bs_code << 4) | sr_code);
            out.push((ch_assign << 4) | (bps_code << 1));
            encode_utf8_number(self.samples_emitted, &mut out)?;
            match extra_bs {
                ExtraBlockSize::None => {}
                ExtraBlockSize::U8(v) => out.push(v),
                ExtraBlockSize::U16(v) => out.extend_from_slice(&v.to_be_bytes()),
            }
            match extra_sr {
                ExtraSampleRate::None => {}
                ExtraSampleRate::U16(v) => out.extend_from_slice(&v.to_be_bytes()),
            }
            let header_crc = crc8(&out[frame_start..]);
            out.push(header_crc);

            for ch in 0..channels {
                let ch_offset = ch * chunk_samples + pos;
                let samples = &planar[ch_offset..ch_offset + n];
                out.push(0x02);
                for &s in samples {
                    let q = f32_to_i16(s);
                    out.extend_from_slice(&q.to_be_bytes());
                }
            }
            let frame_crc = crc16(&out[frame_start..]);
            out.extend_from_slice(&frame_crc.to_be_bytes());

            self.samples_emitted = self.samples_emitted.checked_add(n as u64).ok_or_else(|| {
                Error::InvalidInput("streaming FLAC sample count overflow".to_owned())
            })?;
            pos += n;
        }
        Ok(out)
    }

    pub fn samples_emitted(&self) -> u64 {
        self.samples_emitted
    }
}

#[inline]
pub(crate) fn f32_to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0, 1.0);
    (clamped * 32767.0).round() as i16
}

enum ExtraBlockSize {
    None,
    U8(u8),
    U16(u16),
}

fn encode_block_size(n: usize) -> (u8, ExtraBlockSize) {
    match n {
        192 => (0x01, ExtraBlockSize::None),
        576 => (0x02, ExtraBlockSize::None),
        1152 => (0x03, ExtraBlockSize::None),
        2304 => (0x04, ExtraBlockSize::None),
        4608 => (0x05, ExtraBlockSize::None),
        256 => (0x08, ExtraBlockSize::None),
        512 => (0x09, ExtraBlockSize::None),
        1024 => (0x0A, ExtraBlockSize::None),
        2048 => (0x0B, ExtraBlockSize::None),
        4096 => (0x0C, ExtraBlockSize::None),
        8192 => (0x0D, ExtraBlockSize::None),
        16384 => (0x0E, ExtraBlockSize::None),
        32768 => (0x0F, ExtraBlockSize::None),
        1..=256 => (0x06, ExtraBlockSize::U8((n - 1) as u8)),
        _ => (0x07, ExtraBlockSize::U16((n - 1) as u16)),
    }
}

enum ExtraSampleRate {
    None,
    U16(u16),
}

fn encode_sample_rate(rate: u32) -> (u8, ExtraSampleRate) {
    match rate {
        88_200 => (0x01, ExtraSampleRate::None),
        176_400 => (0x02, ExtraSampleRate::None),
        192_000 => (0x03, ExtraSampleRate::None),
        8_000 => (0x04, ExtraSampleRate::None),
        16_000 => (0x05, ExtraSampleRate::None),
        22_050 => (0x06, ExtraSampleRate::None),
        24_000 => (0x07, ExtraSampleRate::None),
        32_000 => (0x08, ExtraSampleRate::None),
        44_100 => (0x09, ExtraSampleRate::None),
        48_000 => (0x0A, ExtraSampleRate::None),
        96_000 => (0x0B, ExtraSampleRate::None),
        1..=65_535 => (0x0D, ExtraSampleRate::U16(rate as u16)),
        _ => (0x00, ExtraSampleRate::None), // Read from STREAMINFO.
    }
}

fn encode_utf8_number(val: u64, out: &mut Vec<u8>) -> Result<()> {
    if val < 0x80 {
        out.push(val as u8);
    } else if val < 0x800 {
        out.push(0xC0 | ((val >> 6) as u8));
        out.push(0x80 | ((val & 0x3F) as u8));
    } else if val < 0x1_0000 {
        out.push(0xE0 | ((val >> 12) as u8));
        out.push(0x80 | (((val >> 6) & 0x3F) as u8));
        out.push(0x80 | ((val & 0x3F) as u8));
    } else if val < 0x20_0000 {
        out.push(0xF0 | ((val >> 18) as u8));
        out.push(0x80 | (((val >> 12) & 0x3F) as u8));
        out.push(0x80 | (((val >> 6) & 0x3F) as u8));
        out.push(0x80 | ((val & 0x3F) as u8));
    } else if val < 0x400_0000 {
        out.push(0xF8 | ((val >> 24) as u8));
        out.push(0x80 | (((val >> 18) & 0x3F) as u8));
        out.push(0x80 | (((val >> 12) & 0x3F) as u8));
        out.push(0x80 | (((val >> 6) & 0x3F) as u8));
        out.push(0x80 | ((val & 0x3F) as u8));
    } else if val < 0x8000_0000 {
        out.push(0xFC | ((val >> 30) as u8));
        out.push(0x80 | (((val >> 24) & 0x3F) as u8));
        out.push(0x80 | (((val >> 18) & 0x3F) as u8));
        out.push(0x80 | (((val >> 12) & 0x3F) as u8));
        out.push(0x80 | (((val >> 6) & 0x3F) as u8));
        out.push(0x80 | ((val & 0x3F) as u8));
    } else if val < (1u64 << 36) {
        out.push(0xFE);
        out.push(0x80 | (((val >> 30) & 0x3F) as u8));
        out.push(0x80 | (((val >> 24) & 0x3F) as u8));
        out.push(0x80 | (((val >> 18) & 0x3F) as u8));
        out.push(0x80 | (((val >> 12) & 0x3F) as u8));
        out.push(0x80 | (((val >> 6) & 0x3F) as u8));
        out.push(0x80 | ((val & 0x3F) as u8));
    } else {
        return Err(Error::InvalidInput(
            "FLAC coded number exceeds 36-bit RFC 9639 limit".to_owned(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_streaminfo(
    min_block_size: u16,
    max_block_size: u16,
    min_frame_size: u32,
    max_frame_size: u32,
    sample_rate: u32,
    channels: u8,
    bits_per_sample: u8,
    total_samples: u64,
) -> Result<[u8; 34]> {
    if total_samples >= (1u64 << 36) {
        return Err(Error::InvalidInput(
            "audio sample count exceeds 36-bit FLAC STREAMINFO limit".to_owned(),
        ));
    }
    let mut buf = [0u8; 34];
    buf[0..2].copy_from_slice(&min_block_size.to_be_bytes());
    buf[2..4].copy_from_slice(&max_block_size.to_be_bytes());
    buf[4] = ((min_frame_size >> 16) & 0xFF) as u8;
    buf[5] = ((min_frame_size >> 8) & 0xFF) as u8;
    buf[6] = (min_frame_size & 0xFF) as u8;
    buf[7] = ((max_frame_size >> 16) & 0xFF) as u8;
    buf[8] = ((max_frame_size >> 8) & 0xFF) as u8;
    buf[9] = (max_frame_size & 0xFF) as u8;

    let packed: u64 = (u64::from(sample_rate) << 44)
        | (u64::from(channels - 1) << 41)
        | (u64::from(bits_per_sample - 1) << 36)
        | total_samples;
    buf[10..18].copy_from_slice(&packed.to_be_bytes());
    // Bytes 18..34 remain zero (MD5 uncomputed, permitted by RFC 9639).
    Ok(buf)
}

const CRC8_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u8;
        let mut b = 0;
        while b < 8 {
            c = if (c & 0x80) != 0 {
                (c << 1) ^ 0x07
            } else {
                c << 1
            };
            b += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

const CRC16_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut b = 0;
        while b < 8 {
            c = if (c & 0x8000) != 0 {
                (c << 1) ^ 0x8005
            } else {
                c << 1
            };
            b += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc8(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in data {
        c = CRC8_TABLE[(c ^ b) as usize];
    }
    c
}

fn crc16(data: &[u8]) -> u16 {
    let mut c = 0u16;
    for &b in data {
        c = (c << 8) ^ CRC16_TABLE[((c >> 8) as u8 ^ b) as usize];
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_stereo_and_short_tail_frame() {
        let sr = 24_000u32;
        let samples = 4096 * 2 + 137;
        let mut planar = vec![0.0f32; samples * 2];
        for i in 0..samples {
            planar[i] = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.5;
            planar[samples + i] =
                (2.0 * std::f32::consts::PI * 660.0 * i as f32 / sr as f32).sin() * 0.25;
        }
        let clip = encode_verbatim_flac(AudioPcmF32 {
            sample_rate: sr,
            channels: 2,
            planar: &planar,
        })
        .unwrap();
        assert_eq!(clip.frames.len(), 3);
        assert_eq!(clip.frames[0].sample_count, 4096);
        assert_eq!(clip.frames[1].sample_count, 4096);
        assert_eq!(clip.frames[2].sample_count, 137);
        assert_eq!(clip.total_samples, samples as u64);

        let raw = clip.to_standalone_flac();
        assert_eq!(&raw[0..4], b"fLaC");
        assert_eq!(&raw[4..8], &[0x80, 0x00, 0x00, 34]);
    }

    #[test]
    fn sanitizes_non_finite_and_out_of_range_samples() {
        let planar = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2.0,
            -2.0,
            0.0,
            0.5,
            -0.5,
            0.1,
            -0.1,
            0.2,
            -0.2,
            0.3,
            -0.3,
            0.4,
            -0.4,
        ];
        let clip = encode_verbatim_flac(AudioPcmF32 {
            sample_rate: 48_000,
            channels: 1,
            planar: &planar,
        })
        .unwrap();
        assert_eq!(clip.frames.len(), 1);
        assert_eq!(clip.frames[0].sample_count, 16);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let ok = vec![0.0f32; 32];
        assert!(encode_verbatim_flac(AudioPcmF32 {
            sample_rate: 48_000,
            channels: 0,
            planar: &ok,
        })
        .is_err());
        assert!(encode_verbatim_flac(AudioPcmF32 {
            sample_rate: 0,
            channels: 1,
            planar: &ok,
        })
        .is_err());
        assert!(encode_verbatim_flac(AudioPcmF32 {
            sample_rate: 48_000,
            channels: 2,
            planar: &[0.0; 31],
        })
        .is_err());
        assert!(encode_verbatim_flac(AudioPcmF32 {
            sample_rate: 48_000,
            channels: 1,
            planar: &[0.0; 15],
        })
        .is_err());
    }

    #[test]
    fn streams_variable_blocksize_flac_chunks() {
        let mut enc = FlacStreamEncoder::new(24_000, 1).unwrap();
        let mut stream = enc.header().unwrap();
        assert_eq!(&stream[0..4], b"fLaC");
        let chunk1: Vec<f32> = (0..1920)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin() * 0.4)
            .collect();
        let chunk2: Vec<f32> = (1920..2500)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin() * 0.4)
            .collect();
        stream.extend_from_slice(&enc.push_chunk(&chunk1).unwrap());
        stream.extend_from_slice(&enc.push_chunk(&chunk2).unwrap());
        assert_eq!(enc.samples_emitted(), 2500);

        if let Ok(status) = std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            && status.success()
        {
            use std::io::Write;
            let mut child = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-f", "flac", "-i", "pipe:0", "-f", "s16le", "pipe:1"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(&stream).unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success(), "ffmpeg failed decoding streaming FLAC");
            assert_eq!(output.stdout.len(), 2500 * 2);
            for (idx, s) in chunk1.iter().chain(chunk2.iter()).enumerate() {
                let decoded = i16::from_le_bytes([output.stdout[idx * 2], output.stdout[idx * 2 + 1]]);
                assert_eq!(decoded, f32_to_i16(*s));
            }
        }
    }
}
