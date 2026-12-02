//! The loop filter's levels (specification 8.8.1): what strength each block's edges are filtered
//! at, from the frame's level, the decoder's adjustments by reference and mode, which persist from
//! frame to frame, and the segment features.

use crate::header::{LoopFilter, SegmentData};

/// MAX_LOOP_FILTER.
const MAX_LEVEL: i32 = 63;

/// The decoder's loop filter adjustments by reference and by mode, which persist from frame to
/// frame: `setup_past_independence` sets them, and a frame's header may change them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deltas {
    /// For intra, LAST, GOLDEN and ALTREF blocks.
    pub ref_deltas: [i8; 4],
    /// For ZEROMV and intra blocks, and for the other inter blocks.
    pub mode_deltas: [i8; 2],
}

impl Deltas {
    /// What `setup_past_independence` sets, as key frames do.
    pub const DEFAULT: Self = Self {
        ref_deltas: [1, 0, -1, -1],
        mode_deltas: [0, 0],
    };

    /// Takes the changes a frame's header makes.
    pub fn update(&mut self, lf: &LoopFilter) {
        let Some(changes) = lf.deltas else { return };
        for (delta, change) in self.ref_deltas.iter_mut().zip(changes.ref_deltas) {
            *delta = change.unwrap_or(*delta);
        }
        for (delta, change) in self.mode_deltas.iter_mut().zip(changes.mode_deltas) {
            *delta = change.unwrap_or(*delta);
        }
    }
}

/// The filter level of each segment, reference (intra, LAST, GOLDEN, ALTREF) and mode type (0
/// for intra modes and ZEROMV, 1 for the other inter modes): the specification's LvlLookup.
pub type Levels = [[[u8; 2]; 4]; 8];

/// The frame's [`Levels`] (8.8.1), from its header's loop filter, the adjustments in force after
/// that header ([`Deltas::update`]), and, when segmentation is on, the segment features in force.
/// A frame level of 0 turns the filter off, whatever the adjustments.
pub fn levels(lf: &LoopFilter, deltas: &Deltas, segments: Option<&SegmentData>) -> Levels {
    let mut out = [[[0u8; 2]; 4]; 8];
    if lf.level == 0 {
        return out;
    }
    let level = i32::from(lf.level);
    let shift = level >> 5;
    let clip = |v: i32| u8::try_from(v.clamp(0, MAX_LEVEL)).unwrap_or(0);
    for (segment, lookup) in out.iter_mut().enumerate() {
        let alt = segments.and_then(|s| Some((s.absolute, s.features.get(segment)?.alt_lf?)));
        let lvl_seg = match alt {
            Some((true, value)) => i32::from(value).clamp(0, MAX_LEVEL),
            Some((false, delta)) => (level + i32::from(delta)).clamp(0, MAX_LEVEL),
            None => level,
        };
        *lookup = [[clip(lvl_seg); 2]; 4];
        if lf.deltas.is_none() {
            continue;
        }
        // Intra blocks take their reference's adjustment only; inter blocks also their mode's.
        for (r, (by_mode, &ref_delta)) in lookup.iter_mut().zip(&deltas.ref_deltas).enumerate() {
            let ref_delta = i32::from(ref_delta) << shift;
            for (m, (lvl, &mode_delta)) in by_mode.iter_mut().zip(&deltas.mode_deltas).enumerate() {
                if r > 0 {
                    *lvl = clip(lvl_seg + ref_delta + (i32::from(mode_delta) << shift));
                } else if m == 0 {
                    *lvl = clip(lvl_seg + ref_delta);
                }
            }
        }
    }
    out
}
