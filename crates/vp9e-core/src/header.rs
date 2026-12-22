//! The uncompressed frame header (specification 6.2): what a decoder reads before the compressed
//! header, written as plain bits.
//!
//! The model is explicit: each field the bitstream carries is a field here, and the writer writes
//! exactly what it is given, in libvpx's order (`write_uncompressed_header` in
//! vp9/encoder/vp9_bitstream.c). Deciding the values -- which slots to refresh, which loop filter
//! deltas changed since the previous frame -- belongs to the frame planner above.

use crate::bits::BitWriter;
use crate::{WriteError, check};

/// Reference slots the decoder keeps.
pub const NUM_REF_FRAMES: usize = 8;
/// References an inter frame predicts from: LAST, GOLDEN, ALTREF.
pub const REFS_PER_FRAME: usize = 3;
/// Segments a frame can be divided into.
pub const MAX_SEGMENTS: usize = 8;

const FRAME_MARKER: u32 = 2;
const SYNC_CODE: u32 = 0x49_8342;

/// The bitstream profile; 4:4:4 profiles are not produced (decision D4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// 8-bit 4:2:0.
    Zero,
    /// 10-bit 4:2:0. The profile's 12-bit samples are not produced.
    Two,
}

impl Profile {
    /// The bits of a sample: the specification's `BitDepth`.
    pub const fn bit_depth(self) -> u32 {
        match self {
            Self::Zero => 8,
            Self::Two => 10,
        }
    }
}

/// The colour matrix signalled in the bitstream. sRGB exists only in 4:4:4 profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    Unknown = 0,
    Bt601 = 1,
    Bt709 = 2,
    Smpte170 = 3,
    Smpte240 = 4,
    Bt2020 = 5,
}

/// Colour signalling, written on key frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorConfig {
    pub space: ColorSpace,
    /// Full range (0..=255 at 8 bits) rather than studio range.
    pub full_range: bool,
}

/// A reference an inter frame predicts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefSlot {
    /// Which of the decoder's slots holds the reference, 0..8.
    pub slot: u8,
    /// Whether the reference is displayed after this frame. Compound prediction needs two
    /// references with different signs.
    pub sign_bias: bool,
}

/// The interpolation filter of an inter frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpFilter {
    Regular,
    Smooth,
    Sharp,
    Bilinear,
    /// Chosen per block.
    Switchable,
}

/// What the frame is coded from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    /// Coded on its own. Refreshes every slot and resets every probability context.
    Key,
    /// Predicted from references.
    Inter(InterParams),
}

/// The fields only inter frames carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterParams {
    /// Bitmask of the slots this frame is stored into.
    pub refresh: u8,
    /// LAST, GOLDEN and ALTREF.
    pub refs: [RefSlot; REFS_PER_FRAME],
    /// The first reference, in LAST, GOLDEN, ALTREF order, whose frame size equals this frame's,
    /// so the size is taken from it rather than written. `None` writes the size.
    pub size_from_ref: Option<u8>,
    /// Motion vectors at 1/8 pel rather than 1/4.
    pub allow_high_precision_mv: bool,
    pub interp_filter: InterpFilter,
}

/// Loop filter strength and its optional per-reference and per-mode adjustments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopFilter {
    /// 0..=63; 0 disables the filter.
    pub level: u8,
    /// 0..=7.
    pub sharpness: u8,
    /// `None` disables the adjustments.
    pub deltas: Option<LoopFilterDeltas>,
}

/// Loop filter adjustments. The decoder keeps them between frames; each `Some` changes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoopFilterDeltas {
    /// For INTRA, LAST, GOLDEN and ALTREF blocks, -63..=63.
    pub ref_deltas: [Option<i8>; 4],
    /// For ZEROMV blocks and other inter blocks, -63..=63.
    pub mode_deltas: [Option<i8>; 2],
}

/// The quantizer: a base index and adjustments for the DC coefficients and the chroma planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantization {
    /// 0..=255.
    pub base_q_idx: u8,
    /// Each -15..=15.
    pub delta_q_y_dc: i8,
    pub delta_q_uv_dc: i8,
    pub delta_q_uv_ac: i8,
}

impl Quantization {
    /// Whether the frame is lossless: 4x4 Walsh-Hadamard transforms, no quantization, no loop
    /// filter.
    pub fn lossless(&self) -> bool {
        self.base_q_idx == 0
            && self.delta_q_y_dc == 0
            && self.delta_q_uv_dc == 0
            && self.delta_q_uv_ac == 0
    }

    /// The quantization of the blocks in segment `segment_id` under `seg`: the frame's, at the
    /// segment's quantizer index (libvpx's `vp9_get_qindex`).
    #[must_use]
    pub fn of_segment(&self, seg: &Segmentation, segment_id: u8) -> Self {
        let alt_q = seg.data.filter(|_| seg.enabled).and_then(|data| {
            let feature = data.features.get(usize::from(segment_id))?;
            Some((data.absolute, feature.alt_q?))
        });
        let base_q_idx = match alt_q {
            Some((true, q)) => q,
            Some((false, delta)) => i16::from(self.base_q_idx) + delta,
            None => return *self,
        };
        Self {
            base_q_idx: u8::try_from(base_q_idx.clamp(0, 255)).unwrap_or(u8::MAX),
            ..*self
        }
    }
}

/// Segmentation: up to eight groups of blocks, each with its own quantizer, loop filter,
/// reference or skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Segmentation {
    pub enabled: bool,
    /// A new segment map is coded with this frame.
    pub map: Option<SegmentMapUpdate>,
    /// New segment features.
    pub data: Option<SegmentData>,
}

/// How this frame's segment map is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentMapUpdate {
    /// The segment id tree's probabilities; 255 is sent as "not coded".
    pub tree_probs: [u8; 7],
    /// Predicting ids from the previous map, with these probabilities; 255 as above.
    pub temporal: Option<[u8; 3]>,
}

/// Segment features, replacing the decoder's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentData {
    /// Values are absolute rather than deltas from the frame's.
    pub absolute: bool,
    pub features: [SegmentFeatures; MAX_SEGMENTS],
}

/// One segment's features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SegmentFeatures {
    /// Quantizer index or delta, -255..=255.
    pub alt_q: Option<i16>,
    /// Loop filter level or delta, -63..=63.
    pub alt_lf: Option<i8>,
    /// The only reference allowed: 0 intra, 1 LAST, 2 GOLDEN, 3 ALTREF.
    pub ref_frame: Option<u8>,
    /// Blocks carry no residual (and, on inter frames, use ZEROMV).
    pub skip: bool,
}

/// Tile columns and rows, as base-2 logarithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TileLayout {
    pub log2_cols: u8,
    /// 0..=2.
    pub log2_rows: u8,
}

/// The base-2 logarithms of the fewest and most tile columns a frame `width` pixels wide allows:
/// every tile column must be 4 to 64 superblocks wide.
pub fn tile_cols_log2_range(width: u32) -> (u8, u8) {
    let mi_cols = width.div_ceil(8);
    let sb64_cols = mi_cols.div_ceil(8);
    let mut min = 0u8;
    while (64u32 << min) < sb64_cols {
        min += 1;
    }
    let mut max = 1u8;
    while (sb64_cols >> max) >= 4 {
        max += 1;
    }
    (min, (max - 1).max(min))
}

/// Everything the uncompressed header carries, for a frame that is coded rather than repeated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub profile: Profile,
    pub frame_type: FrameType,
    pub show_frame: bool,
    /// The frame depends on nothing a lost frame could have changed: no previous motion vectors,
    /// default probabilities, no context refresh.
    pub error_resilient: bool,
    /// Written on key frames only.
    pub color: ColorConfig,
    /// 1..=65536.
    pub width: u32,
    pub height: u32,
    /// The size to display at, when it differs from the coded size.
    pub render_size: Option<(u32, u32)>,
    /// 0..=3; written only on inter frames without error resilience.
    pub reset_frame_context: u8,
    /// Store this frame's adapted probabilities. False under error resilience.
    pub refresh_frame_context: bool,
    /// No backward adaptation: decoders may start the next frame before this one ends. True under
    /// error resilience.
    pub frame_parallel_decoding: bool,
    /// Which of the four stored probability contexts the frame uses, 0..=3.
    pub frame_context_idx: u8,
    pub loop_filter: LoopFilter,
    pub quantization: Quantization,
    pub segmentation: Segmentation,
    pub tiles: TileLayout,
}

fn write_profile(w: &mut BitWriter<'_>, profile: Profile) {
    // profile_low_bit, then profile_high_bit: profile 2 is the literal 1.
    w.write_literal(
        match profile {
            Profile::Zero => 0,
            Profile::Two => 1,
        },
        2,
    );
}

/// Where the fields that follow the quantizer sit in a written uncompressed header, in bits from
/// its start, most significant bit first: the loop filter level, 6 bits, and `base_q_idx`, 8. A
/// coder that chooses the quantizer after the header is written writes them there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizerBits {
    pub loop_filter_level: usize,
    pub base_q_idx: usize,
}

/// Writes the header of a frame that only shows the frame in `slot` again, which ends the frame.
pub fn write_show_existing(
    w: &mut BitWriter<'_>,
    profile: Profile,
    slot: u8,
) -> Result<(), WriteError> {
    check(
        usize::from(slot) < NUM_REF_FRAMES,
        WriteError::OutOfRange("frame_to_show"),
    )?;
    w.write_literal(FRAME_MARKER, 2);
    write_profile(w, profile);
    w.write_bit(true);
    w.write_literal(u32::from(slot), 3);
    Ok(())
}

impl FrameHeader {
    /// Writes the header, ending with the compressed header's size, and says where its quantizer
    /// fields went. The caller then calls `BitWriter::finish`, which pads to the byte boundary the
    /// compressed header starts at.
    pub fn write(
        &self,
        w: &mut BitWriter<'_>,
        compressed_header_size: u16,
    ) -> Result<QuantizerBits, WriteError> {
        self.validate()?;
        w.write_literal(FRAME_MARKER, 2);
        write_profile(w, self.profile);
        w.write_bit(false); // show_existing_frame
        w.write_bit(matches!(self.frame_type, FrameType::Inter(_)));
        w.write_bit(self.show_frame);
        w.write_bit(self.error_resilient);

        match self.frame_type {
            FrameType::Key => {
                w.write_literal(SYNC_CODE, 24);
                self.write_color(w);
                self.write_frame_size(w);
            }
            FrameType::Inter(inter) => {
                // intra_only is read only when the frame is hidden; this model has no intra-only
                // frames, so a hidden inter frame says 0.
                if !self.show_frame {
                    w.write_bit(false);
                }
                if !self.error_resilient {
                    w.write_literal(u32::from(self.reset_frame_context), 2);
                }
                w.write_literal(u32::from(inter.refresh), 8);
                for reference in inter.refs {
                    w.write_literal(u32::from(reference.slot), 3);
                    w.write_bit(reference.sign_bias);
                }
                self.write_frame_size_with_refs(w, inter.size_from_ref);
                w.write_bit(inter.allow_high_precision_mv);
                w.write_bit(inter.interp_filter == InterpFilter::Switchable);
                let literal = match inter.interp_filter {
                    InterpFilter::Smooth => Some(0),
                    InterpFilter::Regular => Some(1),
                    InterpFilter::Sharp => Some(2),
                    InterpFilter::Bilinear => Some(3),
                    InterpFilter::Switchable => None,
                };
                if let Some(literal) = literal {
                    w.write_literal(literal, 2);
                }
            }
        }

        if !self.error_resilient {
            w.write_bit(self.refresh_frame_context);
            w.write_bit(self.frame_parallel_decoding);
        }
        w.write_literal(u32::from(self.frame_context_idx), 2);
        let loop_filter_level = w.bit_position();
        self.write_loop_filter(w);
        let base_q_idx = w.bit_position();
        self.write_quantization(w);
        self.write_segmentation(w);
        self.write_tiles(w);
        w.write_literal(u32::from(compressed_header_size), 16);
        Ok(QuantizerBits {
            loop_filter_level,
            base_q_idx,
        })
    }

    fn validate(&self) -> Result<(), WriteError> {
        use WriteError::{Inconsistent, OutOfRange};
        check((1..=65536).contains(&self.width), OutOfRange("width"))?;
        check((1..=65536).contains(&self.height), OutOfRange("height"))?;
        if let Some((w, h)) = self.render_size {
            check(
                (1..=65536).contains(&w) && (1..=65536).contains(&h),
                OutOfRange("render_size"),
            )?;
        }
        check(
            self.reset_frame_context <= 3,
            OutOfRange("reset_frame_context"),
        )?;
        check(self.frame_context_idx <= 3, OutOfRange("frame_context_idx"))?;
        if self.error_resilient {
            check(
                !self.refresh_frame_context && self.frame_parallel_decoding,
                Inconsistent("error resilience implies no context refresh and parallel decoding"),
            )?;
        }
        match self.frame_type {
            FrameType::Key => check(
                self.reset_frame_context == 0,
                Inconsistent("key frames reset every context without signalling it"),
            )?,
            FrameType::Inter(inter) => {
                check(
                    inter
                        .refs
                        .iter()
                        .all(|r| usize::from(r.slot) < NUM_REF_FRAMES),
                    OutOfRange("ref_frame_idx"),
                )?;
                check(
                    inter
                        .size_from_ref
                        .is_none_or(|i| usize::from(i) < REFS_PER_FRAME),
                    OutOfRange("size_from_ref"),
                )?;
                if self.error_resilient {
                    check(
                        self.reset_frame_context == 0,
                        Inconsistent("reset under error resilience"),
                    )?;
                }
            }
        }
        let lf = &self.loop_filter;
        check(lf.level <= 63, OutOfRange("loop_filter_level"))?;
        check(lf.sharpness <= 7, OutOfRange("loop_filter_sharpness"))?;
        if let Some(deltas) = &lf.deltas {
            let in_range = |d: &Option<i8>| d.is_none_or(|v| (-63..=63).contains(&v));
            check(
                deltas.ref_deltas.iter().all(in_range) && deltas.mode_deltas.iter().all(in_range),
                OutOfRange("loop_filter_delta"),
            )?;
        }
        let q = &self.quantization;
        check(
            [q.delta_q_y_dc, q.delta_q_uv_dc, q.delta_q_uv_ac]
                .iter()
                .all(|d| (-15..=15).contains(d)),
            OutOfRange("delta_q"),
        )?;
        let seg = &self.segmentation;
        if !seg.enabled {
            check(
                seg.map.is_none() && seg.data.is_none(),
                Inconsistent("segmentation is disabled"),
            )?;
        }
        if let Some(data) = &seg.data {
            for f in &data.features {
                check(
                    f.alt_q.is_none_or(|v| (-255..=255).contains(&v)),
                    OutOfRange("alt_q"),
                )?;
                check(
                    f.alt_lf.is_none_or(|v| (-63..=63).contains(&v)),
                    OutOfRange("alt_lf"),
                )?;
                check(
                    f.ref_frame.is_none_or(|v| v <= 3),
                    OutOfRange("segment ref_frame"),
                )?;
            }
        }
        let (min, max) = tile_cols_log2_range(self.width);
        check(
            (min..=max).contains(&self.tiles.log2_cols),
            OutOfRange("tile_cols_log2"),
        )?;
        check(self.tiles.log2_rows <= 2, OutOfRange("tile_rows_log2"))?;
        Ok(())
    }

    fn write_color(&self, w: &mut BitWriter<'_>) {
        if self.profile == Profile::Two {
            w.write_bit(false); // ten_or_twelve_bit
        }
        w.write_literal(self.color.space as u32, 3);
        // Not sRGB: the range follows, and profiles 0 and 2 imply 4:2:0 with no further bits.
        w.write_bit(self.color.full_range);
    }

    fn write_frame_size(&self, w: &mut BitWriter<'_>) {
        w.write_literal(self.width - 1, 16);
        w.write_literal(self.height - 1, 16);
        self.write_render_size(w);
    }

    fn write_frame_size_with_refs(&self, w: &mut BitWriter<'_>, size_from_ref: Option<u8>) {
        for i in 0..REFS_PER_FRAME {
            let found = size_from_ref.is_some_and(|r| usize::from(r) == i);
            w.write_bit(found);
            if found {
                self.write_render_size(w);
                return;
            }
        }
        self.write_frame_size(w);
    }

    fn write_render_size(&self, w: &mut BitWriter<'_>) {
        w.write_bit(self.render_size.is_some());
        if let Some((width, height)) = self.render_size {
            w.write_literal(width - 1, 16);
            w.write_literal(height - 1, 16);
        }
    }

    fn write_loop_filter(&self, w: &mut BitWriter<'_>) {
        let lf = &self.loop_filter;
        w.write_literal(u32::from(lf.level), 6);
        w.write_literal(u32::from(lf.sharpness), 3);
        w.write_bit(lf.deltas.is_some());
        let Some(deltas) = &lf.deltas else { return };
        let update = deltas
            .ref_deltas
            .iter()
            .chain(&deltas.mode_deltas)
            .any(Option::is_some);
        w.write_bit(update);
        if update {
            for delta in deltas.ref_deltas.iter().chain(&deltas.mode_deltas) {
                w.write_bit(delta.is_some());
                if let Some(value) = delta {
                    w.write_signed(i32::from(*value), 6);
                }
            }
        }
    }

    fn write_quantization(&self, w: &mut BitWriter<'_>) {
        let q = &self.quantization;
        w.write_literal(u32::from(q.base_q_idx), 8);
        for delta in [q.delta_q_y_dc, q.delta_q_uv_dc, q.delta_q_uv_ac] {
            w.write_bit(delta != 0);
            if delta != 0 {
                w.write_signed(i32::from(delta), 4);
            }
        }
    }

    fn write_segmentation(&self, w: &mut BitWriter<'_>) {
        let seg = &self.segmentation;
        w.write_bit(seg.enabled);
        if !seg.enabled {
            return;
        }
        let write_probs = |w: &mut BitWriter<'_>, probs: &[u8]| {
            for &prob in probs {
                w.write_bit(prob != 255);
                if prob != 255 {
                    w.write_literal(u32::from(prob), 8);
                }
            }
        };
        w.write_bit(seg.map.is_some());
        if let Some(map) = &seg.map {
            write_probs(w, &map.tree_probs);
            w.write_bit(map.temporal.is_some());
            if let Some(temporal) = &map.temporal {
                write_probs(w, temporal);
            }
        }
        w.write_bit(seg.data.is_some());
        if let Some(data) = &seg.data {
            w.write_bit(data.absolute);
            for f in &data.features {
                w.write_bit(f.alt_q.is_some());
                if let Some(q) = f.alt_q {
                    w.write_signed(i32::from(q), 8);
                }
                w.write_bit(f.alt_lf.is_some());
                if let Some(lf) = f.alt_lf {
                    w.write_signed(i32::from(lf), 6);
                }
                w.write_bit(f.ref_frame.is_some());
                if let Some(r) = f.ref_frame {
                    w.write_literal(u32::from(r), 2);
                }
                // The skip feature carries no value.
                w.write_bit(f.skip);
            }
        }
    }

    fn write_tiles(&self, w: &mut BitWriter<'_>) {
        let (min, max) = tile_cols_log2_range(self.width);
        for _ in min..self.tiles.log2_cols {
            w.write_bit(true);
        }
        if self.tiles.log2_cols < max {
            w.write_bit(false);
        }
        w.write_bit(self.tiles.log2_rows != 0);
        if self.tiles.log2_rows != 0 {
            w.write_bit(self.tiles.log2_rows != 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty_vp9::{BitReader, parse_uncompressed_header};

    fn key(width: u32, height: u32) -> FrameHeader {
        FrameHeader {
            profile: Profile::Zero,
            frame_type: FrameType::Key,
            show_frame: true,
            error_resilient: false,
            color: ColorConfig {
                space: ColorSpace::Bt709,
                full_range: false,
            },
            width,
            height,
            render_size: None,
            reset_frame_context: 0,
            refresh_frame_context: true,
            frame_parallel_decoding: true,
            frame_context_idx: 0,
            loop_filter: LoopFilter {
                level: 0,
                sharpness: 0,
                deltas: None,
            },
            quantization: Quantization {
                base_q_idx: 60,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            },
            segmentation: Segmentation::default(),
            tiles: TileLayout::default(),
        }
    }

    fn inter(width: u32, height: u32) -> FrameHeader {
        FrameHeader {
            frame_type: FrameType::Inter(InterParams {
                refresh: 0b0000_0001,
                refs: [
                    RefSlot {
                        slot: 0,
                        sign_bias: false,
                    },
                    RefSlot {
                        slot: 1,
                        sign_bias: false,
                    },
                    RefSlot {
                        slot: 2,
                        sign_bias: false,
                    },
                ],
                size_from_ref: Some(0),
                allow_high_precision_mv: true,
                interp_filter: InterpFilter::Regular,
            }),
            ..key(width, height)
        }
    }

    fn roundtrip(h: &FrameHeader, size: u16) -> rusty_vp9::FrameHeader {
        let mut buf = [0u8; 128];
        let mut w = BitWriter::new(&mut buf);
        h.write(&mut w, size).unwrap();
        let len = w.finish().unwrap();
        let dims = [(h.width, h.height); NUM_REF_FRAMES];
        let parsed = parse_uncompressed_header(&mut BitReader::new(&buf[..len]), &dims).unwrap();
        assert_eq!(
            parsed.uncompressed_bytes, len,
            "the header ends where the writer padded"
        );
        parsed
    }

    #[test]
    fn key_frames_parse_back() {
        for (w, h) in [
            (1, 1),
            (64, 64),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (65536, 2),
        ] {
            let mut header = key(w, h);
            header.tiles.log2_cols = tile_cols_log2_range(w).1;
            header.tiles.log2_rows = 1;
            let p = roundtrip(&header, 0x1234);
            assert!(p.key_frame && p.show_frame && !p.error_resilient);
            assert_eq!((p.profile, p.width, p.height, p.bit_depth), (0, w, h, 8));
            assert_eq!((p.color_space, p.subsampling_x, p.subsampling_y), (2, 1, 1));
            assert_eq!((p.base_q_idx, p.header_size), (60, 0x1234));
            assert_eq!(p.tile_cols_log2, u32::from(header.tiles.log2_cols));
            assert_eq!(p.tile_rows_log2, 1);
        }
    }

    #[test]
    fn inter_frames_parse_back() {
        let mut header = inter(1280, 720);
        header.loop_filter = LoopFilter {
            level: 36,
            sharpness: 3,
            deltas: Some(LoopFilterDeltas {
                ref_deltas: [Some(1), None, Some(-1), Some(-63)],
                mode_deltas: [None, Some(63)],
            }),
        };
        header.quantization = Quantization {
            base_q_idx: 255,
            delta_q_y_dc: -15,
            delta_q_uv_dc: 15,
            delta_q_uv_ac: -1,
        };
        let p = roundtrip(&header, 7);
        assert!(!p.key_frame && !p.intra_only);
        assert_eq!((p.width, p.height), (1280, 720));
        assert_eq!(p.refresh_frame_flags, 1);
        assert_eq!(p.ref_frame_idx, [0, 1, 2]);
        assert!(p.allow_high_precision_mv);
        assert_eq!(p.interp_filter, 0, "EIGHTTAP is the decoder's 0");
        assert_eq!((p.loop_filter_level, p.loop_filter_sharpness), (36, 3));
        assert!(p.lf_delta_enabled);
        assert_eq!(p.lf_ref_delta_updated, [true, false, true, true]);
        assert_eq!(
            (p.lf_ref_deltas[0], p.lf_ref_deltas[2], p.lf_ref_deltas[3]),
            (1, -1, -63)
        );
        assert_eq!(p.lf_mode_delta_updated, [false, true]);
        assert_eq!(p.lf_mode_deltas[1], 63);
        assert_eq!(
            (
                p.base_q_idx,
                p.delta_q_y_dc,
                p.delta_q_uv_dc,
                p.delta_q_uv_ac
            ),
            (255, -15, 15, -1)
        );
    }

    #[test]
    fn hidden_error_resilient_inter_frames_with_explicit_size_parse_back() {
        let mut header = inter(352, 288);
        header.show_frame = false;
        header.error_resilient = true;
        header.refresh_frame_context = false;
        header.frame_parallel_decoding = true;
        if let FrameType::Inter(inter) = &mut header.frame_type {
            inter.size_from_ref = None;
            inter.interp_filter = InterpFilter::Switchable;
            inter.refs[1].sign_bias = true;
        }
        let p = roundtrip(&header, 1);
        assert!(!p.show_frame && p.error_resilient && !p.intra_only);
        assert_eq!((p.width, p.height), (352, 288));
        assert_eq!(p.interp_filter, 4);
        assert_eq!(p.ref_sign_bias, [false, true, false]);
        assert!(!p.refresh_frame_context && p.frame_parallel_decoding_mode);
    }

    #[test]
    fn segments_take_their_quantizers_as_libvpx() {
        // vp9_get_qindex: the frame's index plus the segment's delta, or its absolute value,
        // clamped; the frame's where the segment has none or segmentation is off.
        let frame = Quantization {
            base_q_idx: 100,
            delta_q_y_dc: -3,
            delta_q_uv_dc: 2,
            delta_q_uv_ac: 1,
        };
        let mut features = [SegmentFeatures::default(); MAX_SEGMENTS];
        features[1].alt_q = Some(-40);
        features[2].alt_q = Some(-200);
        features[3].alt_q = Some(200);
        features[4].alt_lf = Some(-63);
        let mut seg = Segmentation {
            enabled: true,
            map: None,
            data: Some(SegmentData {
                absolute: false,
                features,
            }),
        };
        let index = |seg: &Segmentation, id: u8| frame.of_segment(seg, id).base_q_idx;
        assert_eq!(
            [0, 1, 2, 3, 4].map(|id| index(&seg, id)),
            [100, 60, 0, 255, 100]
        );
        assert_eq!(frame.of_segment(&seg, 1).delta_q_y_dc, -3);
        if let Some(data) = seg.data.as_mut() {
            data.absolute = true;
        }
        assert_eq!([0, 1, 3].map(|id| index(&seg, id)), [100, 0, 200]);
        seg.enabled = false;
        assert_eq!(index(&seg, 1), 100);
    }

    #[test]
    fn segmentation_parses_back() {
        let mut header = key(640, 480);
        let mut features = [SegmentFeatures::default(); MAX_SEGMENTS];
        features[1] = SegmentFeatures {
            alt_q: Some(-40),
            alt_lf: Some(-63),
            ref_frame: None,
            skip: false,
        };
        features[7] = SegmentFeatures {
            alt_q: None,
            alt_lf: None,
            ref_frame: Some(1),
            skip: true,
        };
        header.segmentation = Segmentation {
            enabled: true,
            map: Some(SegmentMapUpdate {
                tree_probs: [128, 255, 64, 255, 255, 1, 200],
                temporal: None,
            }),
            data: Some(SegmentData {
                absolute: false,
                features,
            }),
        };
        let p = roundtrip(&header, 3);
        assert!(p.seg_enabled && p.seg_update_map && p.seg_update_data && !p.seg_abs_delta);
        assert_eq!(p.seg_tree_probs, [128, 255, 64, 255, 255, 1, 200]);
        assert_eq!(p.seg_feature_enabled[1], [true, true, false, false]);
        assert_eq!(
            (p.seg_feature_data[1][0], p.seg_feature_data[1][1]),
            (-40, -63)
        );
        assert_eq!(p.seg_feature_enabled[7], [false, false, true, true]);
        assert_eq!(p.seg_feature_data[7][2], 1);
    }

    #[test]
    fn profile_two_parses_back() {
        let mut header = key(1920, 1080);
        header.profile = Profile::Two;
        header.color = ColorConfig {
            space: ColorSpace::Bt2020,
            full_range: false,
        };
        let p = roundtrip(&header, 9);
        assert_eq!((p.profile, p.bit_depth, p.color_space), (2, 10, 5));
    }

    #[test]
    fn tile_column_limits_follow_the_superblock_width() {
        // 4 to 64 superblocks per tile column.
        assert_eq!(tile_cols_log2_range(255), (0, 0));
        assert_eq!(tile_cols_log2_range(1920), (0, 2));
        assert_eq!(tile_cols_log2_range(2560), (0, 3));
        assert_eq!(tile_cols_log2_range(3840), (0, 3));
        assert_eq!(tile_cols_log2_range(8192), (1, 5));
    }

    #[test]
    fn contradictions_are_rejected() {
        let mut header = inter(64, 64);
        header.error_resilient = true;
        let mut buf = [0u8; 64];
        let err = header.write(&mut BitWriter::new(&mut buf), 0).unwrap_err();
        assert!(matches!(err, WriteError::Inconsistent(_)), "{err:?}");
        let mut header = key(1920, 1080);
        header.tiles.log2_cols = 3;
        let err = header.write(&mut BitWriter::new(&mut buf), 0).unwrap_err();
        assert_eq!(err, WriteError::OutOfRange("tile_cols_log2"));
    }
}
