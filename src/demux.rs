use crate::error::{Error, Result};
use crate::isom::{
    AVC1, AVCC, AvcConfigurationBox, CO64, COLR, ColorInfoBox, HANDLER_VIDEO, HDLR, HandlerBox,
    MDAT, MDHD, MDIA, MINF, MOOV, MediaHeaderBox, STBL, STCO, STSC, STSD, STSS, STSZ, STTS,
    TRAK, VisualSampleEntryBox,
};

const AVC3: [u8; 4] = *b"avc3";
const CTTS: [u8; 4] = *b"ctts";
const MAX_BOX_DEPTH: usize = 16;
const MAX_BOX_COUNT: usize = 8_192;

/// Bounds enforced while demuxing untrusted MP4 inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DemuxLimits {
    pub max_samples: usize,
    pub max_width: u32,
    pub max_height: u32,
    pub max_pixels: u64,
}

impl Default for DemuxLimits {
    fn default() -> Self {
        Self {
            max_samples: 100_000,
            max_width: 4096,
            max_height: 4096,
            max_pixels: 16_777_216,
        }
    }
}

/// Video color metadata from the MP4 `colr` (`nclx`) box, defaulting to BT.709 limited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorSpace {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

impl Default for ColorSpace {
    fn default() -> Self {
        Self {
            primaries: 1,
            transfer: 1,
            matrix: 1,
            full_range: false,
        }
    }
}

/// One demuxed video access unit referencing a slice inside the input MP4 buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DemuxedSample {
    pub offset: usize,
    pub size: usize,
    pub dts: u64,
    pub pts: i64,
    pub duration: u32,
    pub keyframe: bool,
}

/// Zero-copy demuxed H.264 video track from an ISO-BMFF MP4 container.
#[derive(Clone, Debug)]
pub struct DemuxedH264Track<'a> {
    data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration: u64,
    pub length_size: u8,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
    pub color: ColorSpace,
    pub samples: Vec<DemuxedSample>,
    min_pts: i64,
}

impl<'a> DemuxedH264Track<'a> {
    /// Raw AVCC length-prefixed payload bytes for `index`.
    pub fn sample_data(&self, index: usize) -> Option<&'a [u8]> {
        let s = self.samples.get(index)?;
        self.data.get(s.offset..s.offset + s.size)
    }

    /// Presentation timestamp in seconds relative to the earliest sample PTS.
    pub fn pts_secs(&self, index: usize) -> Option<f64> {
        let s = self.samples.get(index)?;
        Some((s.pts - self.min_pts) as f64 / f64::from(self.timescale))
    }

    /// Presentation timestamp in seconds from a raw `pts` value in track timescale units.
    pub fn raw_pts_to_secs(&self, pts: i64) -> f64 {
        (pts - self.min_pts).max(0) as f64 / f64::from(self.timescale)
    }

    /// Total track duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.duration as f64 / f64::from(self.timescale)
    }

    /// Nominal frames per second (`samples / duration_secs`).
    pub fn fps(&self) -> f64 {
        let dur = self.duration_secs();
        if dur > 0.0 && !self.samples.is_empty() {
            self.samples.len() as f64 / dur
        } else {
            0.0
        }
    }

    /// Convert sample `index` from AVCC length-prefixed NALUs into Annex-B (`00 00 00 01`)
    /// format, appending into `out`. When `prepend_headers` is true, SPS and PPS from `avcC`
    /// are emitted before the sample's NAL units.
    pub fn write_sample_annexb(
        &self,
        index: usize,
        prepend_headers: bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let payload = self
            .sample_data(index)
            .ok_or_else(|| Error::InvalidInput(format!("sample index {index} out of range")))?;
        if prepend_headers {
            for sps in &self.sps {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(sps);
            }
            for pps in &self.pps {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(pps);
            }
        }
        let len_size = usize::from(self.length_size);
        let mut cursor = payload;
        while !cursor.is_empty() {
            if cursor.len() < len_size {
                return Err(Error::InvalidBitstream(
                    "truncated AVCC NALU length prefix in MP4 sample".to_owned(),
                ));
            }
            let nalu_len = match len_size {
                1 => usize::from(cursor[0]),
                2 => usize::from(u16::from_be_bytes([cursor[0], cursor[1]])),
                3 => {
                    (usize::from(cursor[0]) << 16)
                        | (usize::from(cursor[1]) << 8)
                        | usize::from(cursor[2])
                }
                4 => u32::from_be_bytes([cursor[0], cursor[1], cursor[2], cursor[3]]) as usize,
                _ => {
                    return Err(Error::InvalidBitstream(format!(
                        "unsupported avcC length_size {len_size}"
                    )));
                }
            };
            cursor = &cursor[len_size..];
            if nalu_len > cursor.len() {
                return Err(Error::InvalidBitstream(format!(
                    "AVCC NALU length {nalu_len} exceeds remaining sample bytes ({})",
                    cursor.len()
                )));
            }
            if nalu_len > 0 {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&cursor[..nalu_len]);
            }
            cursor = &cursor[nalu_len..];
        }
        Ok(())
    }
}

/// Demux the first H.264 (`avc1`/`avc3`) video track from an ISO-BMFF MP4 byte slice.
pub fn demux_h264_mp4<'a>(data: &'a [u8], limits: &DemuxLimits) -> Result<DemuxedH264Track<'a>> {
    if data.len() < 8 {
        return Err(Error::Isom("MP4 input shorter than a box header".to_owned()));
    }
    let mut box_budget = MAX_BOX_COUNT;
    let mut moov_payload: Option<&'a [u8]> = None;
    let mut has_mdat = false;

    for raw in RawBoxIter::new(data) {
        let b = raw?;
        consume_box_budget(&mut box_budget)?;
        if b.fourcc == MOOV && moov_payload.is_none() {
            moov_payload = Some(b.payload);
        } else if b.fourcc == MDAT {
            has_mdat = true;
        }
    }

    let moov = moov_payload.ok_or_else(|| Error::Isom("MP4 missing moov box".to_owned()))?;
    if !has_mdat {
        return Err(Error::Isom("MP4 missing mdat box".to_owned()));
    }

    let mut found_video_non_h264 = false;
    for raw in RawBoxIter::new(moov) {
        let b = raw?;
        consume_box_budget(&mut box_budget)?;
        if b.fourcc != TRAK {
            continue;
        }
        match parse_video_track(data, b.payload, limits, &mut box_budget, 1)? {
            TrackResult::Matched(track) => return Ok(track),
            TrackResult::NonVideo => {}
            TrackResult::UnsupportedVideoCodec => found_video_non_h264 = true,
        }
    }

    if found_video_non_h264 {
        Err(Error::InvalidInput(
            "MP4 video track is not H.264 (avc1/avc3); only H.264 MP4 is supported".to_owned(),
        ))
    } else {
        Err(Error::Isom("MP4 contains no H.264 video track".to_owned()))
    }
}

enum TrackResult<'a> {
    Matched(DemuxedH264Track<'a>),
    NonVideo,
    UnsupportedVideoCodec,
}

fn parse_video_track<'a>(
    full_file: &'a [u8],
    trak: &'a [u8],
    limits: &DemuxLimits,
    box_budget: &mut usize,
    depth: usize,
) -> Result<TrackResult<'a>> {
    check_depth(depth)?;
    let mut mdia_payload = None;
    for raw in RawBoxIter::new(trak) {
        let b = raw?;
        consume_box_budget(box_budget)?;
        if b.fourcc == MDIA {
            mdia_payload = Some(b.payload);
        }
    }
    let Some(mdia) = mdia_payload else {
        return Ok(TrackResult::NonVideo);
    };

    let mut mdhd: Option<MediaHeaderBox> = None;
    let mut is_video = false;
    let mut minf_payload = None;
    for raw in RawBoxIter::new(mdia) {
        let b = raw?;
        consume_box_budget(box_budget)?;
        match b.fourcc {
            MDHD => mdhd = Some(MediaHeaderBox::read_payload(b.payload)?),
            HDLR => {
                let hdlr = HandlerBox::read_payload(b.payload)?;
                if hdlr.handler_type == HANDLER_VIDEO {
                    is_video = true;
                }
            }
            MINF => minf_payload = Some(b.payload),
            _ => {}
        }
    }
    if !is_video {
        return Ok(TrackResult::NonVideo);
    }
    let mdhd = mdhd.ok_or_else(|| Error::Isom("video track missing mdhd box".to_owned()))?;
    if mdhd.timescale == 0 {
        return Err(Error::Isom("video track mdhd timescale is zero".to_owned()));
    }
    let minf = minf_payload.ok_or_else(|| Error::Isom("video track missing minf box".to_owned()))?;

    let mut stbl_payload = None;
    for raw in RawBoxIter::new(minf) {
        let b = raw?;
        consume_box_budget(box_budget)?;
        if b.fourcc == STBL {
            stbl_payload = Some(b.payload);
        }
    }
    let stbl = stbl_payload.ok_or_else(|| Error::Isom("video track missing stbl box".to_owned()))?;

    let mut stsd_payload = None;
    let mut stts_payload = None;
    let mut ctts_payload = None;
    let mut stss_payload = None;
    let mut stsc_payload = None;
    let mut stsz_payload = None;
    let mut stco_payload = None;
    let mut co64_payload = None;

    for raw in RawBoxIter::new(stbl) {
        let b = raw?;
        consume_box_budget(box_budget)?;
        match b.fourcc {
            STSD => stsd_payload = Some(b.payload),
            STTS => stts_payload = Some(b.payload),
            CTTS => ctts_payload = Some(b.payload),
            STSS => stss_payload = Some(b.payload),
            STSC => stsc_payload = Some(b.payload),
            STSZ => stsz_payload = Some(b.payload),
            STCO => stco_payload = Some(b.payload),
            CO64 => co64_payload = Some(b.payload),
            _ => {}
        }
    }

    let stsd = stsd_payload.ok_or_else(|| Error::Isom("video stbl missing stsd".to_owned()))?;
    let Some((width, height, avcc, color)) = parse_h264_stsd(stsd, box_budget, depth + 2)? else {
        return Ok(TrackResult::UnsupportedVideoCodec);
    };

    if width == 0 || height == 0 {
        return Err(Error::Isom("video sample entry has zero dimension".to_owned()));
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(Error::InvalidInput(format!(
            "video dimensions {width}x{height} exceed limit {}x{}",
            limits.max_width, limits.max_height
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > limits.max_pixels {
        return Err(Error::InvalidInput(format!(
            "video frame area {pixels} exceeds pixel limit {}",
            limits.max_pixels
        )));
    }
    if avcc.sps.is_empty() || avcc.pps.is_empty() {
        return Err(Error::InvalidBitstream(
            "avcC box missing SPS or PPS parameter sets".to_owned(),
        ));
    }
    if !(1..=4).contains(&avcc.length_size) {
        return Err(Error::InvalidBitstream(format!(
            "invalid avcC length_size {}",
            avcc.length_size
        )));
    }

    let sizes = parse_stsz(
        stsz_payload.ok_or_else(|| Error::Isom("video stbl missing stsz".to_owned()))?,
        limits.max_samples,
    )?;
    let sample_count = sizes.len();
    if sample_count == 0 {
        return Err(Error::Isom("video track has zero samples".to_owned()));
    }

    let chunk_offsets = match (stco_payload, co64_payload) {
        (Some(stco), None) => parse_stco(stco)?,
        (None, Some(co64)) => parse_co64(co64)?,
        (Some(_), Some(_)) => {
            return Err(Error::Isom(
                "video stbl cannot declare both stco and co64".to_owned(),
            ));
        }
        (None, None) => {
            return Err(Error::Isom("video stbl missing stco/co64".to_owned()));
        }
    };
    if chunk_offsets.is_empty() {
        return Err(Error::Isom("video track has zero chunk offsets".to_owned()));
    }

    let stsc = parse_stsc(
        stsc_payload.ok_or_else(|| Error::Isom("video stbl missing stsc".to_owned()))?,
    )?;
    if stsc.is_empty() {
        return Err(Error::Isom("video stsc table is empty".to_owned()));
    }

    let stts = parse_stts(
        stts_payload.ok_or_else(|| Error::Isom("video stbl missing stts".to_owned()))?,
    )?;
    let ctts = ctts_payload.map(parse_ctts).transpose()?;
    let sync_samples = stss_payload.map(parse_stss).transpose()?;

    // Validate stts sample count matches stsz before allocating the sample table.
    let stts_total: u64 = stts
        .iter()
        .try_fold(0u64, |acc, &(count, _)| acc.checked_add(u64::from(count)))
        .ok_or_else(|| Error::Isom("stts sample count overflow".to_owned()))?;
    if stts_total != sample_count as u64 {
        return Err(Error::Isom(format!(
            "stts sample count ({stts_total}) does not match stsz sample count ({sample_count})"
        )));
    }
    if let Some(ref entries) = ctts {
        let ctts_total: u64 = entries
            .iter()
            .try_fold(0u64, |acc, &(count, _)| acc.checked_add(u64::from(count)))
            .ok_or_else(|| Error::Isom("ctts sample count overflow".to_owned()))?;
        if ctts_total < sample_count as u64 {
            return Err(Error::Isom(format!(
                "ctts sample count ({ctts_total}) is smaller than stsz sample count ({sample_count})"
            )));
        }
    }

    // Build sample offsets from stsc + stco/co64 + stsz without materializing uniform stsz.
    let mut samples = Vec::with_capacity(sample_count);
    let mut sample_idx = 0usize;
    let total_chunks = chunk_offsets.len();
    for (entry_idx, &(first_chunk, samples_per_chunk)) in stsc.iter().enumerate() {
        if first_chunk == 0 || (first_chunk as usize) > total_chunks {
            return Err(Error::Isom(format!(
                "stsc first_chunk {first_chunk} out of range (1..={total_chunks})"
            )));
        }
        let next_first_chunk = if entry_idx + 1 < stsc.len() {
            let next = stsc[entry_idx + 1].0;
            if next <= first_chunk || (next as usize) > total_chunks + 1 {
                return Err(Error::Isom(
                    "stsc first_chunk values must be strictly increasing".to_owned(),
                ));
            }
            next as usize
        } else {
            total_chunks + 1
        };

        for chunk_1based in (first_chunk as usize)..next_first_chunk {
            let mut offset = chunk_offsets[chunk_1based - 1];
            for _ in 0..samples_per_chunk {
                if sample_idx >= sample_count {
                    break;
                }
                let size = u64::from(sizes.get(sample_idx));
                let end = offset
                    .checked_add(size)
                    .ok_or_else(|| Error::Isom("sample file offset overflow".to_owned()))?;
                if end > full_file.len() as u64 {
                    return Err(Error::Isom(format!(
                        "sample {sample_idx} range {offset}..{end} exceeds MP4 size {}",
                        full_file.len()
                    )));
                }
                samples.push(DemuxedSample {
                    offset: offset as usize,
                    size: size as usize,
                    dts: 0,
                    pts: 0,
                    duration: 0,
                    keyframe: false,
                });
                offset = end;
                sample_idx += 1;
            }
            if sample_idx >= sample_count {
                break;
            }
        }
        if sample_idx >= sample_count {
            break;
        }
    }
    if sample_idx != sample_count {
        return Err(Error::Isom(format!(
            "stsc/chunk table mapped {sample_idx} samples but stsz declares {sample_count}"
        )));
    }

    // Fill DTS and duration from stts.
    let mut dts = 0u64;
    let mut idx = 0usize;
    for &(count, delta) in &stts {
        for _ in 0..count {
            let s = &mut samples[idx];
            s.dts = dts;
            s.duration = delta;
            s.pts = i64::try_from(dts)
                .map_err(|_| Error::Isom("sample DTS exceeds i64".to_owned()))?;
            dts = dts
                .checked_add(u64::from(delta))
                .ok_or_else(|| Error::Isom("cumulative DTS overflow".to_owned()))?;
            idx += 1;
        }
    }

    // Apply optional composition time offsets (ctts).
    if let Some(entries) = ctts {
        let mut idx = 0usize;
        for (count, cto) in entries {
            for _ in 0..count {
                if idx >= sample_count {
                    break;
                }
                samples[idx].pts = samples[idx]
                    .pts
                    .checked_add(i64::from(cto))
                    .ok_or_else(|| Error::Isom("sample PTS overflow".to_owned()))?;
                idx += 1;
            }
        }
    }

    // Mark keyframes (absence of stss means every sample is a sync sample per ISO 14496-12).
    match sync_samples {
        None => {
            for s in &mut samples {
                s.keyframe = true;
            }
        }
        Some(sync) => {
            for num in sync {
                if num == 0 || (num as usize) > sample_count {
                    return Err(Error::Isom(format!(
                        "stss sync sample {num} out of range (1..={sample_count})"
                    )));
                }
                samples[(num - 1) as usize].keyframe = true;
            }
        }
    }

    let min_pts = samples.iter().map(|s| s.pts).min().unwrap_or(0);
    let duration = if dts > 0 { dts } else { mdhd.duration };

    Ok(TrackResult::Matched(DemuxedH264Track {
        data: full_file,
        width,
        height,
        timescale: mdhd.timescale,
        duration,
        length_size: avcc.length_size,
        sps: avcc.sps,
        pps: avcc.pps,
        color,
        samples,
        min_pts,
    }))
}

fn parse_h264_stsd(
    data: &[u8],
    box_budget: &mut usize,
    depth: usize,
) -> Result<Option<(u32, u32, AvcConfigurationBox, ColorSpace)>> {
    check_depth(depth)?;
    if data.len() < 8 {
        return Err(Error::Isom("truncated stsd box".to_owned()));
    }
    let entry_count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if entry_count == 0 {
        return Err(Error::Isom("stsd has zero sample entries".to_owned()));
    }
    let mut rest = &data[8..];
    for _ in 0..entry_count {
        if rest.is_empty() {
            return Err(Error::Isom("stsd truncated before declared entry_count".to_owned()));
        }
        let (entry, next) = read_raw_box(rest)?;
        consume_box_budget(box_budget)?;
        rest = next;
        if entry.fourcc != AVC1 && entry.fourcc != AVC3 {
            continue;
        }
        let visual = VisualSampleEntryBox::read_payload(entry.payload)?;
        let mut avcc = None;
        let mut color = ColorSpace::default();
        // Inspect child boxes inside visual entry payload (VisualSampleEntryBox header is 78 bytes).
        if entry.payload.len() >= 78 {
            for child in RawBoxIter::new(&entry.payload[78..]) {
                let child = child?;
                consume_box_budget(box_budget)?;
                if child.fourcc == AVCC {
                    avcc = Some(AvcConfigurationBox::read_payload(child.payload)?);
                } else if child.fourcc == COLR {
                    if let Ok(colr) = ColorInfoBox::read_payload(child.payload) {
                        color = ColorSpace {
                            primaries: colr.primaries,
                            transfer: colr.transfer,
                            matrix: colr.matrix,
                            full_range: colr.full_range,
                        };
                    }
                }
            }
        }
        if let Some(avcc) = avcc {
            return Ok(Some((
                u32::from(visual.width),
                u32::from(visual.height),
                avcc,
                color,
            )));
        }
    }
    Ok(None)
}

enum SampleSizes {
    Uniform { size: u32, count: usize },
    Variable(Vec<u32>),
}

impl SampleSizes {
    fn len(&self) -> usize {
        match self {
            Self::Uniform { count, .. } => *count,
            Self::Variable(v) => v.len(),
        }
    }

    fn get(&self, index: usize) -> u32 {
        match self {
            Self::Uniform { size, .. } => *size,
            Self::Variable(v) => v[index],
        }
    }
}

fn parse_stsz(data: &[u8], max_samples: usize) -> Result<SampleSizes> {
    if data.len() < 12 {
        return Err(Error::Isom("truncated stsz box".to_owned()));
    }
    let constant_size = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let count = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
    if count > max_samples {
        return Err(Error::InvalidInput(format!(
            "video sample count {count} exceeds limit {max_samples}"
        )));
    }
    if constant_size != 0 {
        return Ok(SampleSizes::Uniform {
            size: constant_size,
            count,
        });
    }
    let tail = &data[12..];
    if count > tail.len() / 4 {
        return Err(Error::Isom(format!(
            "stsz entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut sizes = Vec::with_capacity(count);
    for chunk in tail[..count * 4].chunks_exact(4) {
        sizes.push(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(SampleSizes::Variable(sizes))
}

fn parse_stco(data: &[u8]) -> Result<Vec<u64>> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated stco box".to_owned()));
    }
    let count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let tail = &data[8..];
    if count > tail.len() / 4 {
        return Err(Error::Isom(format!(
            "stco entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut offsets = Vec::with_capacity(count);
    for chunk in tail[..count * 4].chunks_exact(4) {
        offsets.push(u64::from(u32::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
        ])));
    }
    Ok(offsets)
}

fn parse_co64(data: &[u8]) -> Result<Vec<u64>> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated co64 box".to_owned()));
    }
    let count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let tail = &data[8..];
    if count > tail.len() / 8 {
        return Err(Error::Isom(format!(
            "co64 entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut offsets = Vec::with_capacity(count);
    for chunk in tail[..count * 8].chunks_exact(8) {
        offsets.push(u64::from_be_bytes(chunk.try_into().unwrap()));
    }
    Ok(offsets)
}

fn parse_stsc(data: &[u8]) -> Result<Vec<(u32, u32)>> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated stsc box".to_owned()));
    }
    let count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let tail = &data[8..];
    if count > tail.len() / 12 {
        return Err(Error::Isom(format!(
            "stsc entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut entries = Vec::with_capacity(count);
    for chunk in tail[..count * 12].chunks_exact(12) {
        let first_chunk = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let samples_per_chunk = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        entries.push((first_chunk, samples_per_chunk));
    }
    Ok(entries)
}

fn parse_stts(data: &[u8]) -> Result<Vec<(u32, u32)>> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated stts box".to_owned()));
    }
    let count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let tail = &data[8..];
    if count > tail.len() / 8 {
        return Err(Error::Isom(format!(
            "stts entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut entries = Vec::with_capacity(count);
    for chunk in tail[..count * 8].chunks_exact(8) {
        let sample_count = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let delta = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        entries.push((sample_count, delta));
    }
    Ok(entries)
}

fn parse_ctts(data: &[u8]) -> Result<Vec<(u32, i32)>> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated ctts box".to_owned()));
    }
    let version = data[0];
    if version > 1 {
        return Err(Error::Isom(format!("unsupported ctts version {version}")));
    }
    let count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let tail = &data[8..];
    if count > tail.len() / 8 {
        return Err(Error::Isom(format!(
            "ctts entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut entries = Vec::with_capacity(count);
    for chunk in tail[..count * 8].chunks_exact(8) {
        let sample_count = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let raw = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let offset = if version == 0 {
            i32::try_from(raw).unwrap_or(i32::MAX)
        } else {
            raw as i32
        };
        entries.push((sample_count, offset));
    }
    Ok(entries)
}

fn parse_stss(data: &[u8]) -> Result<Vec<u32>> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated stss box".to_owned()));
    }
    let count = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let tail = &data[8..];
    if count > tail.len() / 4 {
        return Err(Error::Isom(format!(
            "stss entry count {count} exceeds payload ({} bytes)",
            tail.len()
        )));
    }
    let mut numbers = Vec::with_capacity(count);
    for chunk in tail[..count * 4].chunks_exact(4) {
        numbers.push(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(numbers)
}

struct RawBox<'a> {
    fourcc: [u8; 4],
    payload: &'a [u8],
}

fn read_raw_box(data: &[u8]) -> Result<(RawBox<'_>, &[u8])> {
    if data.len() < 8 {
        return Err(Error::Isom("truncated box header".to_owned()));
    }
    let size32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let fourcc = [data[4], data[5], data[6], data[7]];
    let (total_size, header_len) = match size32 {
        0 => (data.len() as u64, 8usize),
        1 => {
            if data.len() < 16 {
                return Err(Error::Isom("truncated 64-bit box header".to_owned()));
            }
            let size64 = u64::from_be_bytes(data[8..16].try_into().unwrap());
            if size64 < 16 {
                return Err(Error::Isom("invalid 64-bit box size".to_owned()));
            }
            (size64, 16usize)
        }
        s if s < 8 => return Err(Error::Isom(format!("invalid box size {s}"))),
        s => (u64::from(s), 8usize),
    };
    let total = usize::try_from(total_size)
        .map_err(|_| Error::Isom("box size exceeds addressable memory".to_owned()))?;
    if total > data.len() {
        return Err(Error::Isom(format!(
            "box {} declares {total} bytes but only {} remain",
            String::from_utf8_lossy(&fourcc),
            data.len()
        )));
    }
    Ok((
        RawBox {
            fourcc,
            payload: &data[header_len..total],
        },
        &data[total..],
    ))
}

struct RawBoxIter<'a> {
    rest: &'a [u8],
}

impl<'a> RawBoxIter<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { rest: data }
    }
}

impl<'a> Iterator for RawBoxIter<'a> {
    type Item = Result<RawBox<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        match read_raw_box(self.rest) {
            Ok((b, next)) => {
                self.rest = next;
                Some(Ok(b))
            }
            Err(e) => {
                self.rest = &[];
                Some(Err(e))
            }
        }
    }
}

fn consume_box_budget(budget: &mut usize) -> Result<()> {
    if *budget == 0 {
        return Err(Error::Isom("MP4 exceeds maximum box count".to_owned()));
    }
    *budget -= 1;
    Ok(())
}

fn check_depth(depth: usize) -> Result<()> {
    if depth > MAX_BOX_DEPTH {
        return Err(Error::Isom("MP4 container nesting exceeds limit".to_owned()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::{EncodedH264Clip, EncodedVideoFrame, mux_mp4};

    fn avcc_sample(nalus: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for nalu in nalus {
            out.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
            out.extend_from_slice(nalu);
        }
        out
    }

    fn sample_clip() -> EncodedH264Clip {
        EncodedH264Clip {
            width: 320,
            height: 240,
            fps: 8,
            sps: vec![0x67, 0x64, 0x00, 0x1E, 0xAC, 0xD9],
            pps: vec![0x68, 0xEE, 0x3C, 0x80],
            frames: vec![
                EncodedVideoFrame {
                    data: avcc_sample(&[&[0x65, 0x88, 0x84, 0x01]]),
                    keyframe: true,
                },
                EncodedVideoFrame {
                    data: avcc_sample(&[&[0x41, 0x9A, 0x02]]),
                    keyframe: false,
                },
                EncodedVideoFrame {
                    data: avcc_sample(&[&[0x41, 0x9A, 0x03], &[0x06, 0x05]]),
                    keyframe: false,
                },
            ],
        }
    }

    #[test]
    fn roundtrip_demux_muxed_mp4_and_annexb_conversion() {
        let clip = sample_clip();
        let mp4 = mux_mp4(&clip, None).unwrap();
        let track = demux_h264_mp4(&mp4, &DemuxLimits::default()).unwrap();
        assert_eq!(track.width, 320);
        assert_eq!(track.height, 240);
        assert_eq!(track.timescale, 8);
        assert_eq!(track.samples.len(), 3);
        assert_eq!(track.sps, vec![clip.sps.clone()]);
        assert_eq!(track.pps, vec![clip.pps.clone()]);
        assert!(track.samples[0].keyframe);
        assert!(!track.samples[1].keyframe);
        assert!(!track.samples[2].keyframe);
        assert!((track.fps() - 8.0).abs() < 1e-6);
        assert!((track.pts_secs(0).unwrap() - 0.0).abs() < 1e-6);
        assert!((track.pts_secs(1).unwrap() - 0.125).abs() < 1e-6);
        assert!((track.pts_secs(2).unwrap() - 0.25).abs() < 1e-6);

        let mut annexb = Vec::new();
        track.write_sample_annexb(0, true, &mut annexb).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(&clip.sps);
        expected.extend_from_slice(&[0, 0, 0, 1]);
        expected.extend_from_slice(&clip.pps);
        expected.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x01]);
        assert_eq!(annexb, expected);

        annexb.clear();
        track.write_sample_annexb(2, false, &mut annexb).unwrap();
        assert_eq!(annexb, &[0, 0, 0, 1, 0x41, 0x9A, 0x03, 0, 0, 0, 1, 0x06, 0x05]);
    }

    #[test]
    fn rejects_hostile_sample_table_counts_without_oom() {
        // Malicious stsz declaring u32::MAX entries in a tiny box.
        let mut hostile_stsz = Vec::new();
        hostile_stsz.extend_from_slice(&0u32.to_be_bytes()); // fullbox
        hostile_stsz.extend_from_slice(&0u32.to_be_bytes()); // variable
        hostile_stsz.extend_from_slice(&u32::MAX.to_be_bytes());
        assert!(parse_stsz(&hostile_stsz, 100_000).is_err());

        // Malicious uniform stsz declaring huge sample count exceeding limit.
        let mut uniform_stsz = Vec::new();
        uniform_stsz.extend_from_slice(&0u32.to_be_bytes());
        uniform_stsz.extend_from_slice(&16u32.to_be_bytes());
        uniform_stsz.extend_from_slice(&500_000u32.to_be_bytes());
        assert!(parse_stsz(&uniform_stsz, 100_000).is_err());

        // Valid uniform stsz does not materialize a Vec.
        let mut ok_uniform = Vec::new();
        ok_uniform.extend_from_slice(&0u32.to_be_bytes());
        ok_uniform.extend_from_slice(&16u32.to_be_bytes());
        ok_uniform.extend_from_slice(&1000u32.to_be_bytes());
        let parsed = parse_stsz(&ok_uniform, 100_000).unwrap();
        assert_eq!(parsed.len(), 1000);
        assert_eq!(parsed.get(999), 16);

        // Malicious stts / stco / co64 / stsc / stss / ctts.
        let mut tiny_huge = Vec::new();
        tiny_huge.extend_from_slice(&0u32.to_be_bytes());
        tiny_huge.extend_from_slice(&u32::MAX.to_be_bytes());
        assert!(parse_stts(&tiny_huge).is_err());
        assert!(parse_ctts(&tiny_huge).is_err());
        assert!(parse_stco(&tiny_huge).is_err());
        assert!(parse_co64(&tiny_huge).is_err());
        assert!(parse_stsc(&tiny_huge).is_err());
        assert!(parse_stss(&tiny_huge).is_err());
    }

    #[test]
    fn enforces_dimension_and_sample_limits() {
        let clip = sample_clip();
        let mp4 = mux_mp4(&clip, None).unwrap();
        let err = demux_h264_mp4(
            &mp4,
            &DemuxLimits {
                max_width: 160,
                ..DemuxLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let err = demux_h264_mp4(
            &mp4,
            &DemuxLimits {
                max_samples: 2,
                ..DemuxLimits::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn demuxes_mdat_before_moov_and_non_h264_rejects() {
        let clip = sample_clip();
        let faststart = mux_mp4(&clip, None).unwrap();
        // Reorder ftyp -> mdat -> moov and adjust stco offset accordingly.
        let boxes = crate::isom::read_all_boxes(&faststart).unwrap();
        assert_eq!(boxes.len(), 3);
        let ftyp_size = boxes[0].total_size();
        let mdat_size = boxes[2].total_size();
        let mdat_payload_offset = (ftyp_size + 8) as u32;
        let mut moov = boxes[1].clone();
        // Patch stco inside moov to point at the moved mdat payload.
        fn patch_stco(b: &mut crate::isom::IsomBox, new_offset: u32) {
            match b {
                crate::isom::IsomBox::Container { children, .. } => {
                    for c in children {
                        patch_stco(c, new_offset);
                    }
                }
                crate::isom::IsomBox::ChunkOffset(stco) => {
                    for off in &mut stco.offsets {
                        *off = new_offset;
                    }
                }
                _ => {}
            }
        }
        patch_stco(&mut moov, mdat_payload_offset);
        let mut reordered = Vec::new();
        boxes[0].write(&mut reordered);
        boxes[2].write(&mut reordered);
        moov.write(&mut reordered);
        assert_eq!(
            reordered.len() as u64,
            ftyp_size + mdat_size + moov.total_size()
        );

        let track = demux_h264_mp4(&reordered, &DemuxLimits::default()).unwrap();
        assert_eq!(track.samples.len(), 3);
        assert_eq!(track.sample_data(0).unwrap(), clip.frames[0].data.as_slice());
        assert_eq!(track.sample_data(2).unwrap(), clip.frames[2].data.as_slice());
    }

    #[test]
    fn parses_ctts_v0_and_v1_composition_offsets() {
        // v0 unsigned: 2 samples at +1, 1 sample at +0
        let mut v0 = Vec::new();
        v0.extend_from_slice(&0u32.to_be_bytes());
        v0.extend_from_slice(&2u32.to_be_bytes());
        v0.extend_from_slice(&2u32.to_be_bytes());
        v0.extend_from_slice(&1u32.to_be_bytes());
        v0.extend_from_slice(&1u32.to_be_bytes());
        v0.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(parse_ctts(&v0).unwrap(), vec![(2, 1), (1, 0)]);

        // v1 signed: 1 sample at -2
        let mut v1 = Vec::new();
        v1.extend_from_slice(&(1u32 << 24).to_be_bytes());
        v1.extend_from_slice(&1u32.to_be_bytes());
        v1.extend_from_slice(&1u32.to_be_bytes());
        v1.extend_from_slice(&(-2i32).to_be_bytes());
        assert_eq!(parse_ctts(&v1).unwrap(), vec![(1, -2)]);
    }
}
