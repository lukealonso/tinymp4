use crate::error::{Error, Result};
use crate::flac::{AudioPcmF32, f32_to_i16};

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Decoded planar `f32` PCM audio extracted from a RIFF/WAVE payload.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWav {
    pub sample_rate: u32,
    pub channels: u8,
    pub planar: Vec<f32>,
}

/// Encode planar `f32` PCM into interleaved signed 16-bit little-endian PCM bytes (`s16le`).
pub fn encode_pcm_s16le(sample_rate: u32, channels: u8, planar: &[f32]) -> Result<Vec<u8>> {
    validate_pcm_geometry(sample_rate, channels, planar.len())?;
    let ch = usize::from(channels);
    let samples = planar.len() / ch;
    let mut out = Vec::with_capacity(samples * ch * 2);
    for i in 0..samples {
        for c in 0..ch {
            let q = f32_to_i16(planar[c * samples + i]);
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    Ok(out)
}

/// Build a 44-byte RIFF/WAVE header for 16-bit signed little-endian PCM.
///
/// Pass `Some(data_bytes)` for a finite WAV file or `None` for a streaming WAV header
/// using `0xFFFF_FFFF` unknown chunk lengths.
pub fn encode_wav_header(
    sample_rate: u32,
    channels: u8,
    data_bytes: Option<u32>,
) -> Result<[u8; 44]> {
    if channels == 0 || channels > 8 {
        return Err(Error::InvalidInput(format!(
            "WAV channels must be in 1..=8, got {channels}"
        )));
    }
    if sample_rate == 0 {
        return Err(Error::InvalidInput(
            "WAV sample_rate must be positive".to_owned(),
        ));
    }
    let block_align = u16::from(channels) * 2;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| Error::InvalidInput("WAV byte_rate overflow".to_owned()))?;
    let (riff_size, data_size) = match data_bytes {
        Some(n) => (
            n.checked_add(36)
                .ok_or_else(|| Error::InvalidInput("WAV exceeds 4 GiB RIFF limit".to_owned()))?,
            n,
        ),
        None => (0xFFFF_FFFF, 0xFFFF_FFFF),
    };
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff_size.to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
    h[22..24].copy_from_slice(&u16::from(channels).to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_size.to_le_bytes());
    Ok(h)
}

/// Encode planar `f32` PCM into a complete 16-bit signed LE RIFF/WAVE file.
pub fn encode_wav(audio: AudioPcmF32<'_>) -> Result<Vec<u8>> {
    validate_pcm_geometry(audio.sample_rate, audio.channels, audio.planar.len())?;
    let pcm = encode_pcm_s16le(audio.sample_rate, audio.channels, audio.planar)?;
    let data_bytes = u32::try_from(pcm.len())
        .map_err(|_| Error::InvalidInput("WAV payload exceeds 4 GiB RIFF limit".to_owned()))?;
    let header = encode_wav_header(audio.sample_rate, audio.channels, Some(data_bytes))?;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&pcm);
    Ok(out)
}

/// Decode a RIFF/WAVE file (PCM 8/16/24/32-bit integer or IEEE 32-bit float) into planar `f32`.
pub fn decode_wav(bytes: &[u8]) -> Result<DecodedWav> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::InvalidInput(
            "audio input is not a RIFF/WAVE file".to_owned(),
        ));
    }
    let mut pos = 12usize;
    let mut fmt_tag: Option<u16> = None;
    let mut channels: u8 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        if body_start > bytes.len() {
            break;
        }
        let body_end = if id == b"data" && size == 0xFFFF_FFFF {
            bytes.len()
        } else {
            body_start
                .checked_add(size)
                .ok_or_else(|| Error::InvalidInput("WAV chunk size overflow".to_owned()))?
                .min(bytes.len())
        };
        let body = &bytes[body_start..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(Error::InvalidInput("truncated WAV fmt chunk".to_owned()));
            }
            let raw_tag = u16::from_le_bytes(body[0..2].try_into().unwrap());
            let ch = u16::from_le_bytes(body[2..4].try_into().unwrap());
            let sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bps = u16::from_le_bytes(body[14..16].try_into().unwrap());
            let resolved_tag = if raw_tag == WAVE_FORMAT_EXTENSIBLE {
                if body.len() < 40 {
                    return Err(Error::InvalidInput(
                        "truncated WAVE_FORMAT_EXTENSIBLE fmt chunk".to_owned(),
                    ));
                }
                u16::from_le_bytes(body[24..26].try_into().unwrap())
            } else {
                raw_tag
            };
            if ch == 0 || ch > 8 {
                return Err(Error::InvalidInput(format!(
                    "unsupported WAV channel count {ch}; expected 1..=8"
                )));
            }
            if sr == 0 {
                return Err(Error::InvalidInput(
                    "WAV sample rate must be positive".to_owned(),
                ));
            }
            fmt_tag = Some(resolved_tag);
            channels = ch as u8;
            sample_rate = sr;
            bits_per_sample = bps;
        } else if id == b"data" {
            data_slice = Some(body);
            break;
        }
        // RIFF chunks are word-aligned (padded by 1 byte when odd-sized).
        let padded = size.saturating_add(size & 1);
        pos = match body_start.checked_add(padded) {
            Some(next) if next > pos => next,
            _ => break,
        };
    }

    let tag = fmt_tag.ok_or_else(|| Error::InvalidInput("WAV missing fmt chunk".to_owned()))?;
    let data = data_slice.ok_or_else(|| Error::InvalidInput("WAV missing data chunk".to_owned()))?;
    let bytes_per_sample = match (tag, bits_per_sample) {
        (WAVE_FORMAT_PCM, 8) => 1usize,
        (WAVE_FORMAT_PCM, 16) => 2usize,
        (WAVE_FORMAT_PCM, 24) => 3usize,
        (WAVE_FORMAT_PCM, 32) => 4usize,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => 4usize,
        _ => {
            return Err(Error::InvalidInput(format!(
                "unsupported WAV encoding format={tag} bits_per_sample={bits_per_sample}"
            )));
        }
    };
    let ch = usize::from(channels);
    let frame_bytes = ch * bytes_per_sample;
    let frames = data.len() / frame_bytes;
    if frames == 0 {
        return Err(Error::InvalidInput("WAV contains zero audio samples".to_owned()));
    }
    let mut planar = vec![0.0f32; ch * frames];
    for f in 0..frames {
        let base = f * frame_bytes;
        for c in 0..ch {
            let off = base + c * bytes_per_sample;
            let sample = match (tag, bits_per_sample) {
                (WAVE_FORMAT_PCM, 8) => (f32::from(data[off]) - 128.0) / 128.0,
                (WAVE_FORMAT_PCM, 16) => {
                    let v = i16::from_le_bytes([data[off], data[off + 1]]);
                    f32::from(v) / 32768.0
                }
                (WAVE_FORMAT_PCM, 24) => {
                    let raw = (i32::from(data[off]))
                        | (i32::from(data[off + 1]) << 8)
                        | (i32::from(data[off + 2] as i8) << 16);
                    (raw as f32) / 8_388_608.0
                }
                (WAVE_FORMAT_PCM, 32) => {
                    let v = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    (v as f64 / 2_147_483_648.0) as f32
                }
                (WAVE_FORMAT_IEEE_FLOAT, 32) => {
                    let v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                }
                _ => unreachable!(),
            };
            planar[c * frames + f] = sample;
        }
    }
    Ok(DecodedWav {
        sample_rate,
        channels,
        planar,
    })
}

/// Convert planar `f32` PCM (`[src_channels, S]`) to `(dst_channels, dst_rate)`.
///
/// Channel conversion averages channels when downmixing to mono or repeats mono when upmixing.
/// Sample-rate conversion uses linear interpolation when `src_rate != dst_rate`.
pub fn resample_planar_f32(
    planar: &[f32],
    src_channels: u8,
    src_rate: u32,
    dst_channels: u8,
    dst_rate: u32,
) -> Result<Vec<f32>> {
    validate_pcm_geometry(src_rate, src_channels, planar.len())?;
    if dst_channels == 0 || dst_channels > 8 {
        return Err(Error::InvalidInput(format!(
            "target audio channels must be in 1..=8, got {dst_channels}"
        )));
    }
    if dst_rate == 0 {
        return Err(Error::InvalidInput(
            "target audio sample_rate must be positive".to_owned(),
        ));
    }
    let src_ch = usize::from(src_channels);
    let dst_ch = usize::from(dst_channels);
    let src_frames = planar.len() / src_ch;
    if src_frames == 0 {
        return Ok(Vec::new());
    }

    // Channel layout adaptation.
    let mixed: Vec<f32> = if src_ch == dst_ch {
        planar.to_vec()
    } else if dst_ch == 1 {
        let inv = 1.0 / (src_ch as f32);
        let mut out = vec![0.0f32; src_frames];
        for i in 0..src_frames {
            let mut sum = 0.0f32;
            for c in 0..src_ch {
                sum += planar[c * src_frames + i];
            }
            out[i] = sum * inv;
        }
        out
    } else if src_ch == 1 {
        let mut out = Vec::with_capacity(dst_ch * src_frames);
        for _ in 0..dst_ch {
            out.extend_from_slice(&planar[..src_frames]);
        }
        out
    } else {
        return Err(Error::InvalidInput(format!(
            "cannot convert {src_ch} audio channels to {dst_ch} channels"
        )));
    };

    if src_rate == dst_rate {
        return Ok(mixed);
    }

    let dst_frames = (((src_frames as u64) * u64::from(dst_rate))
        .div_ceil(u64::from(src_rate)))
    .max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let mut out = vec![0.0f32; dst_ch * dst_frames];
    for c in 0..dst_ch {
        let src_plane = &mixed[c * src_frames..(c + 1) * src_frames];
        let dst_plane = &mut out[c * dst_frames..(c + 1) * dst_frames];
        for (i, slot) in dst_plane.iter_mut().enumerate() {
            let pos = (i as f64) * ratio;
            let idx = (pos.floor() as usize).min(src_frames - 1);
            let next = (idx + 1).min(src_frames - 1);
            let frac = (pos - idx as f64) as f32;
            *slot = src_plane[idx] * (1.0 - frac) + src_plane[next] * frac;
        }
    }
    Ok(out)
}

fn validate_pcm_geometry(sample_rate: u32, channels: u8, planar_len: usize) -> Result<()> {
    if channels == 0 || channels > 8 {
        return Err(Error::InvalidInput(format!(
            "audio channels must be in 1..=8, got {channels}"
        )));
    }
    if sample_rate == 0 {
        return Err(Error::InvalidInput(
            "audio sample_rate must be positive".to_owned(),
        ));
    }
    if !planar_len.is_multiple_of(usize::from(channels)) {
        return Err(Error::InvalidInput(format!(
            "planar audio length {planar_len} is not divisible by channel count {channels}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_wav_16bit_stereo_and_resamples_to_mono() {
        let sr = 48_000u32;
        let frames = 480usize;
        let mut planar = vec![0.0f32; frames * 2];
        for i in 0..frames {
            let s = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.5;
            planar[i] = s;
            planar[frames + i] = s;
        }
        let wav = encode_wav(AudioPcmF32 {
            sample_rate: sr,
            channels: 2,
            planar: &planar,
        })
        .unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + frames * 2 * 2);

        let decoded = decode_wav(&wav).unwrap();
        assert_eq!(decoded.sample_rate, sr);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.planar.len(), frames * 2);
        for (a, b) in planar.iter().zip(decoded.planar.iter()) {
            assert!((a - b).abs() < 1e-4, "expected {a}, got {b}");
        }

        let mono_24k = resample_planar_f32(&decoded.planar, 2, 48_000, 1, 24_000).unwrap();
        assert_eq!(mono_24k.len(), 240);
        for (i, &s) in mono_24k.iter().enumerate() {
            let expected = (2.0 * std::f32::consts::PI * 440.0 * (i * 2) as f32 / sr as f32).sin() * 0.5;
            assert!((s - expected).abs() < 1e-3, "at {i}: expected {expected}, got {s}");
        }
    }

    #[test]
    fn decodes_ieee_float32_wav_and_streaming_header() {
        let mut hdr = encode_wav_header(24_000, 1, None).unwrap();
        assert_eq!(&hdr[4..8], &0xFFFF_FFFFu32.to_le_bytes());
        assert_eq!(&hdr[40..44], &0xFFFF_FFFFu32.to_le_bytes());

        // Construct a 32-bit IEEE float mono WAV.
        let samples = [0.0f32, 0.25, -0.5, 0.75];
        hdr[20..22].copy_from_slice(&WAVE_FORMAT_IEEE_FLOAT.to_le_bytes());
        hdr[32..34].copy_from_slice(&4u16.to_le_bytes());
        hdr[34..36].copy_from_slice(&32u16.to_le_bytes());
        hdr[40..44].copy_from_slice(&16u32.to_le_bytes());
        let mut wav = hdr.to_vec();
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let decoded = decode_wav(&wav).unwrap();
        assert_eq!(decoded.sample_rate, 24_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.planar, samples);
    }
}
