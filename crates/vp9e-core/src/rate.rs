//! Rate control: libvpx's one-pass CBR, ported from libvpx v1.17.0 (`vp9/encoder/vp9_ratectrl.c`,
//! `adjust_frame_rate` in `vp9/encoder/vp9_encoder.c`, `vp9_cyclic_refresh_limit_q` in
//! `vp9/encoder/vp9_aq_cyclicrefresh.c` and `vp9_model_rd_from_var_lapndz` in
//! `vp9/encoder/vp9_rd.c`; BSD licence, see `THIRD_PARTY_NOTICES`) as its realtime
//! wrapper (`vp9/ratectrl_rtc.cc`) drives it for one layer: no golden frames or frame dropping,
//! and of cyclic refresh only its limit on how far the quantizer drops. From libvpx's encoder,
//! which the wrapper leaves out, it takes scene detection for screen content (D156).
//!
//! It departs from libvpx where an encoder that records a frame before coding it needs to:
//!
//! - The last step of the quantizer choice, `vp9_rc_regulate_q`, is [`pick_q`]: a pure function
//!   of a per-quantizer table, the frame's target and the macroblocks the frame codes, which the
//!   GPU runs once it knows which superblocks changed ([`pick_frame`]). The correction factors are
//!   normalized by those macroblocks rather than the whole frame's, and a frame that codes none
//!   leaves them and the quantizer averages alone.
//! - What a P frame's changed content leaves of its target refines unchanged superblocks last
//!   coded at a coarser quantizer (D41, D45), priced by the bits between the two quantizers; a
//!   frame that only refines moves neither the quantizer averages nor the guard against
//!   resonance. While superblocks wait for refinement, the changed content's quantizer comes from
//!   the target less what refinement could spend at it, at most three quarters of the target
//!   (D97), as libvpx's cyclic refresh weighs its refreshed segment into the base quantizer.
//! - A P frame whose changed macroblocks are under 1% of the frame's ([`few_changed`]), a
//!   blinking cursor's or a few typed characters', is planned as one with nothing changed (D165
//!   to D169): it refines at [`refinement_q`] and leaves the correction factor, the last
//!   quantizers and the averages alone. Its changed macroblocks' prediction at that quantizer
//!   comes off refinement's budget first, and the quantizer rises, at most to the configured
//!   worst, until they fit the frame's room. Regulated over their few macroblocks, such frames
//!   took the finest quantizer the limit on its drop allowed: through a still screen with a
//!   blinking cursor the average fell to the floor, the active worst with it, and the next
//!   change, held there, came out 4.4 times a one-frame VBV, where libvpx's came out 2.5 times.
//! - Refinement has a correction factor of its own (D47). A P frame's changed superblocks correct
//!   libvpx's P-frame factor and its refined ones the refinement factor, each by its own bits as
//!   the entropy coder counts them ([`Parts`]); the rest of its bits, headers and static
//!   superblocks, comes off the budgets of the frames after it. The refinement factor learns
//!   only from frames it priced, not from those priced by re-coding superblocks alone (D150).
//! - Each superblock's refinement is priced from its own last coding (D48, [`History`],
//!   [`refinement_cost`]), the refinement factor scaling those prices, and at no less than
//!   libvpx's Laplacian model of the error it codes, its residual against the previous frame's
//!   reconstruction, weighted and outside the factor ([`residual_price`], D159 to D163). A
//!   history from a coding that quantized the content's detail away prices little more than the
//!   re-coding: text refined from such histories came out 5 to 7 times its price, frames of 4 to
//!   5 times a one-frame VBV. The model alone misprices content whose histories are right, the
//!   slides'. The refinement factor learns only from frames whose history part is at least the
//!   model's, and whose refinement it priced at half their target or more (D271): the small last
//!   steps of a refinement came in at half to three quarters of their price and cut the factor by
//!   up to a fifth each, and the next whole screen's refinement then came out a fifth to a third
//!   over.
//! - HDR's sizes start lower (D335). PQ gives the same picture a narrower range of signals, so its
//!   frames take about half of SDR's bits at a quantizer ([`HDR_SIZE`]). Started as SDR is, the
//!   first key frame came out at half of SDR's size, and the frames after it stayed small until
//!   the quantizer averages, which start at the worst, had come down. The correction factors
//!   start at that share, and the averages where it takes what SDR takes at the worst.
//! - Frames may be in flight: a planned frame is charged its target at once, and its size
//!   corrects the buffer when it is known ([`RateControl::update`]).
//! - The buffer is a VBV: a frame's target never exceeds what the buffer holds after its fill.
//!   For screen content it never falls below minus its size, as libvpx's; for games and video,
//!   whose debt libvpx does not bound, it owes up to a second's bits (D273). With that debt
//!   forgiven at one buffer too, a one-frame VBV paid back a frame of five in two, and a game's
//!   stream came out at up to twice its bitrate.
//! - A buffer above its optimal level lowers the highest quantizer a P frame may take, by up to a
//!   third for games and video and an eighth for screen content, as libvpx's does, but for games
//!   and video no further than what the buffer holds above that level pays for by the model
//!   (D273). A one-frame VBV is full after any small frame, and a third took a game's next frame
//!   to quantizer 170 and five to nine times the VBV, whatever the model said.
//! - The buffer's optimal level is libvpx's 5/6 of its size, but a VBV larger than a frame's share
//!   takes it no higher than its size less a frame's share at the frame rate the timestamps give,
//!   so that a slow encoder's fill does not overflow it every frame. A one-frame VBV keeps
//!   libvpx's (D143): its P frames aim near three quarters of the share, leaving room for a frame
//!   larger than predicted.
//! - The frame rate follows the timestamps by `adjust_frame_rate`, each timestamp read as the end
//!   of its frame and the one before as its start.
//! - The chosen quantizer keeps the frame's predicted size within half of a cap on frame size.
//! - A P frame that comes out over one and a half times the VBV may be coded again (D279), at the
//!   finest quantizer at which its changed content fits its target, priced from what it just took
//!   ([`RateControl::next_attempt`]). On 138 such frames the bits fell faster than libvpx's model:
//!   with the square of its bits per macroblock, or, where the frame before was coarser, along a
//!   straight line to that frame's bits at its quantizer. A picture coded finer than its reference
//!   codes the error its reference kept too, and coded as coarse as the reference, next to nothing;
//!   priced by the model, more than half of them came out at under half of their target. Later
//!   attempts follow the line through the last two. Where the last frame was coarser than the
//!   attempt that failed, what an index took between that attempt and the one that stood then
//!   limits how much finer the frames after it go, even where a full buffer lowers the highest
//!   quantizer further (D288): the correction factor learns from the attempt that stood, and alone
//!   would send the next frame back to the quantizer that failed. Each finer frame measures that
//!   cost again, and each frame that does not halves it. Taken from the last frame's bits, which
//!   hold none of what is new in this one, and kept until a finer frame, it came out higher than
//!   any target and let none follow: a scroll stayed at one quantizer for seconds, at 8 to 32% of
//!   its bitrate. libvpx codes a frame again only for a scene change, at the configured worst.
//! - Where the coarsest quantizer still takes more than the bitrate, a stream fell further behind
//!   with every frame, as libvpx's do where it drops none: a fast game at 1080p60 and 2 Mbps by
//!   0.9 s within its first five. So once a frame has taken that quantizer, the further the link is
//!   behind, past the VBV, the more a bit weighs there in the next one's decisions against the
//!   error it saves (D290, [`Weights`]): its blocks merge and share their vectors, then keep less
//!   of their residual, down to a fifth of their bits, and the delay settles where they match the
//!   bitrate. What the link still has to send is counted apart from the buffer, which forgives
//!   screen content its debt. A frame that takes the coarsest quantizer for once, after one far
//!   over its target, stays as it was: made sparser, it left the next one more to code, and the
//!   sizes swung further.
//! - For screen content, a P frame's quantizer index is at most 8 below the last frame's when that
//!   frame coded fresh content (D102): `vp9_cyclic_refresh_limit_q`, which libvpx's `adjust_q_cbr`
//!   applies to screen content with cyclic refresh, there after every frame. On motion, a frame
//!   much finer than the one before codes all the moved content's error again, many times its
//!   prediction, and the frames after it starve. A frame that only refined holds nothing: its
//!   quantizer is not the content's.
//! - For screen content, a P frame that changes at least three quarters of its macroblocks
//!   refreshes moved content as libvpx's cyclic refresh does (D137): a rotating share of the
//!   frame's 8x8 blocks, 10% for 30 frames after a key frame and then 5%, in changed superblocks
//!   last coded coarser than the refresh quantizer ([`refresh_q`]), each superblock whole, its scan
//!   starting where the last frame's stopped ([`pick_frame`]). Bits per macroblock are weighted by
//!   the last frame's refreshed share at that quantizer, and a frame's projection by its own
//!   (`vp9_cyclic_refresh_rc_bits_per_mb`, `vp9_cyclic_refresh_estimate_bits_at_q`). A frame that
//!   changes less, a desktop around a video or a scrolled region, refreshes nothing: there the
//!   refresh lost per bit (D135, D136).
//! - For screen content, a P frame from the third after a key frame whose luma changed throughout
//!   is a scene change, a slide change most often (D156): libvpx's `vp9_scene_detection_onepass`
//!   ([`detect_scene`]), which the GPU runs on change detection's sums. Such a frame is coded at
//!   the finest quantizer at which a bound on its size, measured on the GPU before it is coded,
//!   fits its target, else at the configured worst, as libvpx codes every one ([`change_q`],
//!   [`Pick::scene_change`], D270); and the rate control resets as libvpx's
//!   `vp9_encodedframe_overshoot` resets it, at the frame's quantizer
//!   ([`RateControl::scene_changed`]). A scene change picked as any other frame comes out several
//!   times its target, held at the active worst. It takes
//!   three quarters of the sampled superblocks changed, where libvpx takes a quarter: changes to
//!   part of a screen, an editor's panels, lost up to 16% coded at the worst (D153 to D155). And it
//!   takes the worst whatever quantizer the frame would have had, where libvpx takes it only for
//!   one finer than 7/8 of it (217 of 255): the active worst holds a slide change at 224. Key
//!   frames neither detect nor move the running average, which libvpx's do.
//!
//! Sizes are in bits, as libvpx keeps them. Floating point is libvpx's, on the CPU only: the GPU
//! reads the integer table [`Pick::bits_per_mb`] and [`Pick::refinement_scale`].

use core::f64::consts::{LN_2, LN_10};
use core::fmt;

use crate::cost;
use crate::header::Profile;
use crate::quant::{lookup as step_at, steps};

/// libvpx's floor under a frame's estimated size (`FRAME_OVERHEAD_BITS`).
const FRAME_OVERHEAD_BITS: i64 = 200;
/// Bits per macroblock are kept scaled by 2^9 (`BPER_MB_NORMBITS`).
const BPER_MB_NORMBITS: u32 = 9;
/// The correction factor's range (`MIN_BPB_FACTOR`, `MAX_BPB_FACTOR`).
const MIN_FACTOR: f64 = 0.005;
const MAX_FACTOR: f64 = 50.0;
/// The largest frame target: 250 bits a macroblock, and never under 4 Mbit (`MAX_MB_RATE`,
/// `MAXRATE_1080P`).
const MAX_MB_RATE: i64 = 250;
const MAXRATE_1080P: i64 = 4_000_000;
/// The key frame boost a key frame's best quantizer is read at (`DEFAULT_KF_BOOST`), between the
/// boosts of the low- and high-motion tables (`kf_low`, `kf_high`).
const KF_BOOST: i32 = 2000;
const KF_LOW: i32 = 300;
const KF_HIGH: i32 = 4800;
/// How far a buffer off its optimal level moves a P frame's target, in percent: libvpx's
/// defaults for `rc_undershoot_pct` and `rc_overshoot_pct`.
const UNDERSHOOT_PCT: i64 = 50;
const OVERSHOOT_PCT: i64 = 50;
/// The frames from the first whose ambient quantizer also weighs the key frame's.
const KEY_WEIGHT_FRAMES: u64 = 5;
/// What HDR's frames take of SDR's bits, about, where the correction factors start (D335): with it
/// the first key frames of eight clips came as near their targets in HDR, with SDR white at 240
/// nits, as in 10-bit SDR, and within a third of that at 100 and 480 nits and with highlights near
/// 1000.
const HDR_SIZE: f64 = 0.55;
/// The most a P frame's quantizer index drops below the last frame's, for screen content
/// (`vp9_cyclic_refresh_limit_q`).
const MAX_Q_DROP: u8 = 8;
/// The refresh of moved content (D137): its share of a frame's 8x8 blocks in percent for the
/// first P frames after a key frame and after them, how many frames take the first
/// (`percent_refresh`); the ratio of bits per macroblock its quantizer takes to the frame's
/// (`rate_ratio_qdelta`), and how much finer it may be, in percent (`max_qdelta_perc`).
const REFRESH_PERCENT_START: u64 = 10;
const REFRESH_PERCENT: u64 = 5;
const REFRESH_START_FRAMES: u64 = 30;
const REFRESH_RATE_RATIO: i64 = 2;
const REFRESH_MAX_DELTA_PERCENT: i32 = 60;
/// Scene detection (D156, `vp9_scene_detection_onepass`): a P frame's mean sum of absolute luma
/// differences over the sampled superblocks must exceed this floor, screen content's
/// (`min_thresh`), and this multiple of their running average, a bitrate's (`thresh`); and the
/// frames after a key frame before it detects (`frames_since_key > 1 + number_spatial_layers`).
const SCENE_MIN_SAD: u64 = 20_000;
const SCENE_RATIO: u64 = 8;
const SCENE_START_FRAMES: u64 = 2;
/// How many halves of the VBV a P frame must pass to be coded again (D279): three, one and a half
/// VBVs. Up to about one and a quarter, the link takes no longer over what is past the VBV than
/// the GPU takes over the attempt.
const AGAIN_HALVES: i64 = 3;
/// How much more a bit weighs in a P frame at the coarsest quantizer when the link is behind
/// (D290). Each sixteenth of a frame's share it is behind, up to [`MOST_BEHIND`] of them, adds
/// [`SAD_STEP`] sixteenths of libvpx's `sad_per_bit` there, and each past the first [`SAD_ALONE`]
/// also [`ERROR_STEP`] sixteenths of its `rdmult`. Of 64 pairs of weights tried at quantizer 255
/// on two games, those near these lines lost the least quality for the bits they saved. With
/// steps twice as large or more, frames of half their share and of twice it took turns.
const SAD_STEP: u32 = 4;
const ERROR_STEP: u32 = 1;
const SAD_ALONE: u32 = 11;
const MOST_BEHIND: u32 = 96;

/// How a session's frames get their quantizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Mode {
    /// Every frame at this quantizer index, 1 to 255, unless the size cap needs a coarser one.
    ConstantQ(u8),
    /// A constant bitrate, in bits per second, at most `u32::MAX`.
    Cbr { bitrate: u64 },
}

/// What a session's rate control works to, fixed for its life but for what
/// [`RateControl::reconfigure`] changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub mode: Mode,
    /// The frame size, in pixels.
    pub width: u32,
    pub height: u32,
    /// The frames' profile, whose bit depth sets the quantizers' steps.
    pub profile: Profile,
    /// The frame rate to start from, in frames per second: `frame_rate.0 / frame_rate.1`.
    pub frame_rate: (u32, u32),
    /// Ticks per second of the frames' timestamps, or zero when they carry no time and the frame
    /// rate stays where it started.
    pub ticks_per_second: u64,
    /// The VBV's size, and its fullness when the stream starts, in bits. Unused at constant q.
    pub vbv: u64,
    pub vbv_initial: u64,
    /// The quantizer indices the bitrate may choose from, best first.
    pub q_range: (u8, u8),
    /// Screen content: a full buffer lowers the quantizer less, and a P frame's quantizer drops
    /// at most 8 indices a frame (libvpx's `VP9E_CONTENT_SCREEN`).
    pub screen: bool,
    /// HDR: samples in PQ, whose frames take fewer bits than SDR's at a quantizer.
    pub hdr: bool,
    /// The largest frame, in bytes.
    pub cap: u64,
}

impl Config {
    /// The VBV's size and its fullness at the start, in bits, once the fields they share with the
    /// rate are in range; zeros at constant q.
    fn buffer(&self) -> Result<(i64, i64), ConfigError> {
        if self.frame_rate.0 == 0 || self.frame_rate.1 == 0 {
            return Err(ConfigError("frame_rate"));
        }
        match self.mode {
            Mode::ConstantQ(0) => Err(ConfigError("q")),
            Mode::ConstantQ(_) => Ok((0, 0)),
            Mode::Cbr { bitrate } => {
                if bitrate == 0 || bitrate > u64::from(u32::MAX) {
                    return Err(ConfigError("bitrate"));
                }
                // Far beyond any frame's bits, and room for the arithmetic on it.
                let vbv = i64::try_from(self.vbv)
                    .ok()
                    .filter(|&v| v > 0 && v <= 1 << 40)
                    .ok_or(ConfigError("vbv"))?;
                let initial = i64::try_from(self.vbv_initial)
                    .ok()
                    .filter(|&v| v <= vbv)
                    .ok_or(ConfigError("vbv_initial"))?;
                Ok((vbv, initial))
            }
        }
    }
}

/// A [`Config`] the rate control cannot work to: the field it names is out of range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigError(pub &'static str);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rate control: {} out of range", self.0)
    }
}

impl core::error::Error for ConfigError {}

/// libvpx's guard against resonance (`adjust_q_cbr`): after the last two frames missed their
/// targets on opposite sides, the quantizer stays between theirs, or rises halfway past after an
/// overshoot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub low: u8,
    pub high: u8,
    /// The last frame overshot.
    pub overshot: bool,
}

/// How [`pick_q`] chooses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// libvpx's `vp9_rc_regulate_q`: the first quantizer from `best` to `worst` whose bits per
    /// macroblock meet the target, then the window, then `range`, and no coarser than `worst`
    /// unless `beyond_worst` (the target is at the largest a frame may have).
    Regulate {
        best: u8,
        worst: u8,
        window: Option<Window>,
        range: (u8, u8),
        beyond_worst: bool,
    },
    /// This quantizer.
    Fixed(u8),
}

/// What a P frame's pick does with scene detection (D156, [`detect_scene`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scene {
    /// Nothing: not screen content under a bitrate.
    Off,
    /// Moves the running average only, as the first frames after a key frame do.
    Track,
    /// Moves the average and detects a scene change.
    Detect,
}

/// What a bit weighs in a P frame's decisions: against a sum of absolute differences
/// ([`cost::sad_per_bit`]) and against squared error ([`cost::rdmult`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Weights {
    pub sad_per_bit: u32,
    pub rdmult: u32,
}

/// What choosing a frame's quantizer takes besides the macroblocks the frame codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    /// Bits per macroblock at each quantizer index, scaled by 2^9, at the frame's correction
    /// factor (libvpx's `vp9_rc_bits_per_mb`).
    pub bits_per_mb: [i32; 256],
    /// The refinement factor (D47), 16.16, at which each superblock's refinement is priced from
    /// its own last coding (D48, [`refinement_cost`]).
    pub refinement_scale: u32,
    /// What the frame's coded superblocks may take, in bits: its target, less for a P frame the
    /// bits the last P frame spent outside its superblocks' parts.
    pub target: i64,
    pub choice: Choice,
    /// The largest frame, in bits.
    pub cap: i64,
    /// The 8x8 blocks of changed superblocks a P frame that changes at least three quarters of
    /// its macroblocks refreshes (D137), 0 for none; and the refresh quantizer at each quantizer
    /// index ([`refresh_q`]).
    pub refresh_cells: u32,
    pub refresh_q: [u8; 256],
    pub scene: Scene,
    /// The weights of a P frame under a bitrate at the coarsest quantizer it may take, heavier the
    /// further the link is behind (D290). At every other quantizer they are libvpx's.
    pub coarsest: Weights,
    /// The frame's profile, whose samples [`Superblock::sse`] is of.
    pub profile: Profile,
}

impl Pick {
    /// The pick of a P frame in which scene detection found a scene change (D156): its quantizer
    /// at `q`, [`change_q`]'s, the configured worst where nothing finer fits (as libvpx's
    /// `vp9_encodedframe_overshoot` sets every one), without the window; the size cap may still
    /// raise it. A constant quantizer stays.
    #[must_use]
    pub fn scene_change(self, q: u8) -> Self {
        match self.choice {
            Choice::Regulate {
                range,
                beyond_worst,
                ..
            } => Self {
                choice: Choice::Regulate {
                    best: q,
                    worst: q,
                    window: None,
                    range,
                    beyond_worst,
                },
                ..self
            },
            Choice::Fixed(_) => self,
        }
    }
}

/// Magnitude bins of a scene change's size estimate (D270): the GPU's histogram of transform
/// coefficients over the frame's blocks, four bins an octave (`vp9e::estimate`).
pub const ESTIMATE_BINS: usize = 52;

/// The quantizer of a scene change (D270): the finest index in `range` at which the bound on its
/// size, `histogram` weighted by `weights[q]` and scaled down by 2^8, is at most `target` bits;
/// the range's worst where none is. The GPU's pick makes the same choice on the same integers.
#[must_use]
pub fn change_q(
    histogram: &[u64; ESTIMATE_BINS],
    weights: &[[u32; ESTIMATE_BINS]; 256],
    target: i64,
    range: (u8, u8),
) -> u8 {
    (range.0..=range.1)
        .find(|&q| {
            let bound = weights.get(usize::from(q)).map_or(u64::MAX, |w| {
                histogram.iter().zip(w).fold(0u64, |sum, (&n, &w)| {
                    sum.wrapping_add(n.wrapping_mul(u64::from(w)))
                })
            }) >> 8;
            i64::try_from(bound).is_ok_and(|bound| bound <= target)
        })
        .unwrap_or(range.1)
}

/// A frame's plan: what it is charged, and how its quantizer is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub key: bool,
    /// The bits the frame is charged until its size is known: its target, zero at constant q.
    pub target: i64,
    pub pick: Pick,
}

/// A frame as it came out, for [`RateControl::update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coded {
    pub key: bool,
    pub q: u8,
    /// The macroblocks of fresh content its predicted bits were worth at `q`, in 256ths: all of a
    /// key frame's, a P frame's changed ones ([`FramePick::changed_mbs`]). A P frame with none
    /// only refined: its quantizer is not the content's, so it moves neither the quantizer
    /// averages nor libvpx's guard against resonance (D45). Nor does one with
    /// [`few_changed`] macroblocks, which was planned as one with none (D169).
    pub effective_mbs: u32,
    /// A P frame's superblocks' bits and its refinement's prediction (D47); without them, as for
    /// a key frame, the frame's whole size corrects its kind's factor, as libvpx's does.
    pub parts: Option<Parts>,
    /// The frame's size as coded and as sent, in bytes: they differ when a frame over the cap
    /// was replaced.
    pub coded_bytes: u64,
    pub sent_bytes: u64,
    /// What its plan charged.
    pub target: i64,
}

/// A P frame's bits by superblock as the entropy coder counted them, and what its pick predicted
/// of its refinement (D47).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Parts {
    /// The bits of its changed superblocks, and of its refined ones.
    pub changed_bits: u64,
    pub refined_bits: u64,
    /// [`FramePick::refinement_bits`], [`FramePick::recoded_mbs`] and [`FramePick::model_bits`].
    pub refinement_bits: u32,
    pub recoded_mbs: u32,
    pub model_bits: u32,
}

/// What re-coding a macroblock of an unchanged superblock costs before any residual, scaled by
/// 2^9: its 16x16 block's mode information at the default probabilities, about 5 bits (an
/// all-skip 1080p frame is 5,164 bytes for 8,160 blocks).
pub const RECODE_MB_BITS: i32 = 5 << BPER_MB_NORMBITS;

/// How a superblock's source compares with the previous frame's, as change detection finds it
/// (D30, D31).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Its source changed: the frame codes it afresh.
    Changed,
    /// Unchanged, but a block of it coded residual in the previous frame and it has not been
    /// unchanged for long: re-coding it at its last quantizer may still gain.
    Unsettled,
    /// Unchanged, and settled or unchanged long enough: only a finer quantizer gains.
    Settled,
}

/// What a superblock's last fresh or refinement coding left for pricing its next refinement
/// (D48): its bits, and the quantizer index it refined from, 0 for fresh content (index 0,
/// lossless, is never coded). The GPU keeps it as one word ([`History::word`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct History {
    pub bits: u32,
    pub from_q: u8,
}

impl History {
    /// The most bits a word holds: 24 of them, above the quantizer index.
    pub const MAX_BITS: u32 = (1 << 24) - 1;

    pub fn word(self) -> u32 {
        (self.bits.min(Self::MAX_BITS) << 8) | u32::from(self.from_q)
    }

    pub fn from_word(word: u32) -> Self {
        let [from_q, ..] = word.to_le_bytes();
        Self {
            bits: word >> 8,
            from_q,
        }
    }

    /// The history once a frame has coded the superblock in `bits` bits at quantizer `q`, its last
    /// quantizer having been `from`: fresh if it `changed`, a refinement if `from` was coarser,
    /// and as it was if it settled at its own quantizer.
    #[must_use]
    pub fn coded(self, changed: bool, from: u8, q: u8, bits: u32) -> Self {
        if changed {
            Self { bits, from_q: 0 }
        } else if from > q {
            Self { bits, from_q: from }
        } else {
            self
        }
    }
}

/// A superblock as a P frame's choice sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Superblock {
    pub change: Change,
    /// The quantizer index it was last coded at.
    pub last_q: u8,
    /// Its macroblocks, libvpx's 16x16 blocks of the 8x8 grid rounded up: 1 to 16.
    pub mbs: u32,
    /// Its 8x8 blocks inside the frame: 1 to 64.
    pub cells: u32,
    pub history: History,
    /// The summed squared error of its residual against the previous frame's reconstruction, of
    /// its luma and of each chroma plane over their visible samples: what refining it codes
    /// (D163).
    pub sse: [u32; 3],
}

/// What a P frame's choice comes to ([`pick_frame`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FramePick {
    pub q: u8,
    /// The macroblocks of the superblocks that changed.
    pub changed_mbs: u32,
    /// The refinement's predicted bits before the refinement factor: the [`refinement_bits`] of
    /// each unchanged superblock it codes whose history decides its price, so that the rate
    /// control can price them again at the factor it holds when the frame's size is known.
    pub refinement_bits: u32,
    /// The [`residual_price`] of each it codes whose residual model decides its price (D163).
    pub model_bits: u32,
    /// The macroblocks of the unchanged superblocks it codes, each predicted [`RECODE_MB_BITS`]
    /// more.
    pub recoded_mbs: u32,
    /// The unchanged superblocks it codes, refined or re-coded to settle.
    pub refined: u32,
    /// The superblocks left with something to gain: coded by the frame, so perhaps not settled,
    /// or last coded at a quantizer above the floor refinement stops at.
    pub pending: u32,
    /// The macroblocks of the changed superblocks it refreshes (D137), and their quantizer: the
    /// frame's when it refreshes none.
    pub refreshed_mbs: u32,
    pub refresh_q: u8,
    /// The superblock the next frame's refresh scan starts from.
    pub refresh_next: u32,
    /// Scene detection found a scene change ([`detect_scene`]), and the frame was picked as
    /// [`Pick::scene_change`] describes. The GPU's pick does both; [`pick_frame`] alone does
    /// neither, and leaves it false.
    pub scene: bool,
}

/// One value for key frames and one for P frames.
#[derive(Debug, Clone, Copy)]
struct PerKind<T> {
    key: T,
    inter: T,
}

impl<T: Copy> PerKind<T> {
    fn get(&self, key: bool) -> T {
        if key { self.key } else { self.inter }
    }

    fn set(&mut self, key: bool, value: T) {
        if key {
            self.key = value;
        } else {
            self.inter = value;
        }
    }
}

/// The macroblocks libvpx counts in a frame (`cm->MBs`): 16x16 blocks of its 8x8 grid, rounded
/// up. A superblock of 64x64 holds at most 16 of them.
pub fn macroblocks(width: u32, height: u32) -> u32 {
    let mbs = |pixels: u32| pixels.div_ceil(8).div_ceil(2);
    mbs(width).saturating_mul(mbs(height))
}

/// One pass of libvpx's CBR rate control (see the module's documentation).
#[derive(Debug, Clone)]
pub struct RateControl {
    config: Config,
    mbs: u32,
    kf_low_minq: [u8; 256],
    kf_high_minq: [u8; 256],
    rtc_minq: [u8; 256],
    frame_rate: f64,
    avg_frame_bandwidth: i64,
    max_frame_bandwidth: i64,
    optimal: i64,
    maximum: i64,
    starting: i64,
    /// The buffer's level (libvpx's `bits_off_target`), less the targets of frames in flight.
    bits_off_target: i64,
    /// What the link had still to send, in bits, when the last frame updated came out (D290).
    queue: i64,
    avg_q: PerKind<u8>,
    factors: PerKind<f64>,
    /// libvpx keeps one flag for the first update of every kind (its `rf_level` is 0 in one pass).
    damped: bool,
    /// The factor that prices refinement, and the flag of its first update (D47).
    refinement: f64,
    refinement_damped: bool,
    /// The bits the last P frame spent outside its superblocks' parts: headers, static
    /// superblocks, the tiles' ends.
    overhead: i64,
    q_1: u8,
    q_2: u8,
    rc_1: i8,
    rc_2: i8,
    /// The last frame coded fresh content, and so set `q_1`.
    last_fresh: bool,
    /// The bits the last frame with fresh content spent on it, at `q_1`; the most there are for a
    /// key frame, whose bits say nothing of a P frame's. And what each index finer than the last
    /// frame's costs, in bits, 0 until an attempt fails for it (D279, D288).
    bits_1: i64,
    finer_bits: i64,
    /// The last attempt at the frame to be updated next that was not let stand (D279): its
    /// quantizer and its changed macroblocks' bits.
    attempt: Option<(u8, i64)>,
    /// The refresh quantizer at each quantizer index (D137); the last frame's refreshed share of
    /// its changed macroblocks, which weighs the next frames' bits per macroblock; and the share
    /// and refresh quantizer of the frame being updated, for its projection.
    refresh_q: [u8; 256],
    refresh_share: f64,
    refresh_now: Option<(f64, u8)>,
    frames: u64,
    since_key: u64,
    first_time: Option<u64>,
    last_time: Option<u64>,
    last_duration: Option<u64>,
}

impl RateControl {
    pub fn new(config: Config) -> Result<Self, ConfigError> {
        let (best, worst) = config.q_range;
        if config.width == 0 || config.height == 0 {
            return Err(ConfigError("size"));
        }
        if best == 0 || best > worst {
            return Err(ConfigError("q_range"));
        }
        if config.cap == 0 {
            return Err(ConfigError("cap"));
        }
        let (vbv, vbv_initial) = config.buffer()?;
        let mbs = macroblocks(config.width, config.height);
        // Where frames of HDR's size take what libvpx's model gives the worst; for SDR, the worst.
        let size = if config.hdr { HDR_SIZE } else { 1.0 };
        let per_mb = |q, factor| bits_per_mb(false, q, factor, config.profile);
        let average = (best..=worst)
            .find(|&q| per_mb(q, size) <= per_mb(worst, 1.0))
            .unwrap_or(worst);
        let mut rc = Self {
            config,
            mbs,
            kf_low_minq: minq_table([0.000001, -0.0004, 0.150], config.profile),
            kf_high_minq: minq_table([0.0000021, -0.00125, 0.45], config.profile),
            rtc_minq: minq_table([0.00000271, -0.00113, 0.70], config.profile),
            frame_rate: 0.0,
            avg_frame_bandwidth: 0,
            max_frame_bandwidth: (i64::from(mbs) * MAX_MB_RATE).max(MAXRATE_1080P),
            optimal: 0,
            maximum: vbv,
            starting: vbv_initial,
            bits_off_target: vbv_initial,
            queue: 0,
            avg_q: PerKind {
                key: average,
                inter: average,
            },
            factors: PerKind {
                key: size,
                inter: size,
            },
            damped: false,
            refinement: 1.0,
            refinement_damped: false,
            overhead: 0,
            q_1: 0,
            q_2: 0,
            rc_1: 0,
            rc_2: 0,
            last_fresh: false,
            bits_1: i64::MAX,
            finer_bits: 0,
            attempt: None,
            refresh_q: core::array::from_fn(|q| {
                refresh_q(
                    u8::try_from(q).unwrap_or(u8::MAX),
                    best,
                    worst,
                    config.profile,
                )
            }),
            refresh_share: 0.0,
            refresh_now: None,
            frames: 0,
            // libvpx's "sensible default for first frame".
            since_key: 8,
            first_time: None,
            last_time: None,
            last_duration: None,
        };
        let (num, den) = config.frame_rate;
        rc.set_frame_rate(f64::from(num) / f64::from(den));
        Ok(rc)
    }

    /// Changes the bitrate, the frame rate and the VBV, `vbv` bits, from the next frame planned on
    /// (D281); `vbv_initial` counts only before the first. What the buffer owes for the frames
    /// before, which the link has still to send, it goes on owing, where libvpx forgives it after
    /// a large change. The averages and factors stay, and the record of the last frames' misses
    /// is cleared. The same settings again change nothing.
    pub fn reconfigure(
        &mut self,
        bitrate: u64,
        frame_rate: (u32, u32),
        vbv: u64,
        vbv_initial: u64,
    ) -> Result<(), ConfigError> {
        let config = Config {
            mode: Mode::Cbr { bitrate },
            frame_rate,
            vbv,
            vbv_initial,
            ..self.config
        };
        let (vbv, vbv_initial) = config.buffer()?;
        if config == self.config {
            return Ok(());
        }
        // The rate the timestamps gave stays until they give another.
        let rate = if frame_rate == self.config.frame_rate {
            self.frame_rate
        } else {
            f64::from(frame_rate.0) / f64::from(frame_rate.1)
        };
        let owed = self.maximum - self.bits_off_target;
        self.config = config;
        self.maximum = vbv;
        self.starting = vbv_initial;
        self.bits_off_target = if self.frames == 0 {
            vbv_initial
        } else {
            (vbv - owed).clamp(-self.debt(), vbv)
        };
        self.set_frame_rate(rate);
        self.rc_1 = 0;
        self.rc_2 = 0;
        Ok(())
    }

    /// The frame rate the bitrate is shared out by, in frames per second.
    pub fn frame_rate(&self) -> f64 {
        self.frame_rate
    }

    /// The buffer's level in bits, less the targets of frames planned and not yet updated.
    pub fn buffer_level(&self) -> i64 {
        self.bits_off_target
    }

    /// The macroblocks in a frame of the session.
    pub fn mbs(&self) -> u32 {
        self.mbs
    }

    /// Plans the next frame, coded at `timestamp`: libvpx's `ComputeQP` up to the quantizer,
    /// which [`pick_q`] chooses from the plan. The frame is charged its target until
    /// [`RateControl::update`] has its size.
    pub fn plan(&mut self, key: bool, timestamp: u64) -> Plan {
        self.follow(timestamp);
        let mut bits_per_mb = table(key, self.factor(key), self.config.profile);
        // vp9_cyclic_refresh_rc_bits_per_mb: the last frame's refreshed share at the refresh
        // quantizer (D137).
        if !key && self.refresh_share > 0.0 {
            let w = self.refresh_share;
            let plain = bits_per_mb;
            for (bits, &rq) in bits_per_mb.iter_mut().zip(&self.refresh_q) {
                let at = f64::from(lookup_i32(&plain, rq));
                *bits = saturate_i32(round((1.0 - w) * f64::from(*bits) + w * at));
            }
        }
        let refresh_cells = if key { 0 } else { self.refresh_cells() };
        // Scene detection (D156): screen content under a bitrate, P frames; it detects from the
        // third frame after a key frame, and moves the average on every one.
        let scene = match self.config.mode {
            Mode::Cbr { .. } if !key && self.config.screen => {
                if self.since_key > SCENE_START_FRAMES {
                    Scene::Detect
                } else {
                    Scene::Track
                }
            }
            _ => Scene::Off,
        };
        let (target, choice) = match self.config.mode {
            Mode::ConstantQ(q) => (0, Choice::Fixed(q)),
            Mode::Cbr { .. } => {
                let target = if key {
                    self.iframe_target()
                } else {
                    self.pframe_target()
                };
                // vp9_update_buffer_level_preencode.
                self.bits_off_target =
                    (self.bits_off_target + self.avg_frame_bandwidth).min(self.maximum);
                let level = self.bits_off_target;
                let target = target.min(level.max(FRAME_OVERHEAD_BITS));
                let (best, worst) = self.bounds(key, level);
                // The limit on the quantizer's drop as the search's lower bound: libvpx clamps
                // after the window, which never lowers a quantizer below its high end, at least
                // the last frame's, so the two give the same quantizer.
                let best = if !key && self.config.screen && self.last_fresh {
                    best.max(self.q_1.saturating_sub(MAX_Q_DROP)).min(worst)
                } else {
                    best
                };
                // As many indices finer than the last frame as the target pays for, to the nearest
                // (D279), whatever the active worst (D288).
                let (best, worst) = if !key && self.last_fresh && self.finer_bits > 0 {
                    let room = (target - self.overhead).saturating_sub(self.bits_1).max(0);
                    let indices = (room + self.finer_bits / 2) / self.finer_bits;
                    let indices = u8::try_from(indices).unwrap_or(u8::MAX);
                    let finest = self.q_1.saturating_sub(indices);
                    (best.max(finest), worst.max(finest))
                } else {
                    (best, worst)
                };
                let window = (i32::from(self.rc_1) * i32::from(self.rc_2) == -1
                    && self.q_1 != self.q_2)
                    .then(|| Window {
                        low: self.q_1.min(self.q_2),
                        high: self.q_1.max(self.q_2),
                        overshot: self.rc_1 == -1,
                    });
                let choice = Choice::Regulate {
                    best,
                    worst,
                    window,
                    range: self.config.q_range,
                    beyond_worst: target >= self.max_frame_bandwidth,
                };
                self.bits_off_target = (level - target).max(-self.debt());
                (target, choice)
            }
        };
        if key {
            self.since_key = 0;
        }
        self.since_key = self.since_key.saturating_add(1);
        self.frames = self.frames.saturating_add(1);
        Plan {
            key,
            target,
            pick: Pick {
                bits_per_mb,
                refinement_scale: self.refinement_scale(),
                target: if key {
                    target
                } else {
                    (target - self.overhead).max(0)
                },
                choice,
                cap: self.cap_bits(),
                refresh_cells,
                refresh_q: self.refresh_q,
                scene,
                coarsest: self.coarsest(),
                profile: self.config.profile,
            },
        }
    }

    /// Takes a P frame charged `target` that its pick coded as a scene change at quantizer index
    /// `q` ([`FramePick::scene`], D156, D270), before [`RateControl::update`] takes the frame:
    /// libvpx's `vp9_encodedframe_overshoot`, which resets the rate control when it sets such a
    /// frame's quantizer, at the configured worst there. The average P-frame quantizer goes to
    /// `q`, the buffer to its optimal level less the frame's charge, as libvpx's goes after the
    /// frame's fill, and the record of the last frames' misses is cleared; the P-frame factor
    /// rises to the one that predicts a frame's share at `q`, at most doubling. Frames planned
    /// since the frame lose what their plans did to the buffer.
    pub fn scene_changed(&mut self, target: i64, q: u8) {
        let Mode::Cbr { .. } = self.config.mode else {
            return;
        };
        self.avg_q.set(false, q);
        self.bits_off_target = (self.optimal - target).max(-self.maximum);
        self.rc_1 = 0;
        self.rc_2 = 0;
        self.finer_bits = 0;
        let per_mb = (self.avg_frame_bandwidth << BPER_MB_NORMBITS) / i64::from(self.mbs.max(1));
        let q = q_value(q, self.config.profile);
        let enumerator = 1_800_000 + (trunc(1_800_000.0 * q) >> 12);
        #[expect(
            clippy::cast_precision_loss,
            reason = "libvpx divides as doubles; both are far under 2^53"
        )]
        let wanted = per_mb as f64 * q / enumerator as f64;
        let factor = self.factor(false);
        if wanted > factor {
            self.factors
                .set(false, (2.0 * factor).min(wanted).min(MAX_FACTOR));
        }
    }

    /// The pick of the next attempt at a P frame charged `target` (D279), whose last attempt picked
    /// `tried` and came out with `parts`; `None` where that one stands: at a constant quantizer, its
    /// superblocks within one and a half times the VBV, nothing coarser left, or a frame that only
    /// refines ([`few_changed`]), on which nobody waits.
    ///
    /// The attempt codes the changed macroblocks at the finest quantizer that fits them into the
    /// target ([`RateControl::fitting`]), not held by the active worst and the window that held the
    /// last one. Its prices give them the whole target, so it refines nothing. It refreshes moved
    /// content as the last attempt did, whose bits hold the refresh's, but detects no scene change:
    /// the first attempt moved the average.
    pub fn next_attempt(&mut self, target: i64, tried: &FramePick, parts: &Parts) -> Option<Pick> {
        let Mode::Cbr { .. } = self.config.mode else {
            return None;
        };
        let range = self.config.q_range;
        let wide = |bits: u64| i64::try_from(bits).unwrap_or(i64::MAX);
        let changed = wide(parts.changed_bits);
        let bits = changed.saturating_add(wide(parts.refined_bits));
        if bits.saturating_mul(2) <= self.maximum.saturating_mul(AGAIN_HALVES)
            || tried.q >= range.1
            || tried.changed_mbs == 0
            || few_changed(tried.changed_mbs, self.mbs)
        {
            return None;
        }
        // Within the VBV, which may have become smaller since the frame was planned (D281).
        let target = (target.min(self.maximum) - self.overhead).max(0);
        let before = self.attempt.replace((tried.q, changed));
        let q = self.fitting(changed, tried.q, before, target);
        // The model's prices, at the factor that puts the changed macroblocks at the target.
        let wanted = (target << BPER_MB_NORMBITS) / i64::from(tried.changed_mbs) + 1;
        #[expect(
            clippy::cast_precision_loss,
            reason = "a macroblock's bits are far under 2^53"
        )]
        let factor =
            wanted as f64 / f64::from(bits_per_mb(false, q, 1.0, self.config.profile).max(1));
        Some(Pick {
            bits_per_mb: table(false, factor, self.config.profile),
            refinement_scale: self.refinement_scale(),
            target,
            choice: Choice::Regulate {
                best: q,
                worst: q,
                window: None,
                range,
                beyond_worst: false,
            },
            cap: self.cap_bits(),
            refresh_cells: self.refresh_cells(),
            refresh_q: self.refresh_q,
            scene: Scene::Off,
            coarsest: self.coarsest(),
            profile: self.config.profile,
        })
    }

    /// The last frame coded its changed macroblocks coarser than `q` and for less than `bits`.
    fn coarser_last(&self, bits: i64, q: u8) -> bool {
        self.last_fresh && self.q_1 > q && self.bits_1 < bits
    }

    /// The finest quantizer, no finer than `from`, at which changed macroblocks that took `bits`
    /// bits there fit into `room` (D279); the range's worst if none.
    ///
    /// They fall along a straight line: from the attempt `before` this one, its quantizer and bits,
    /// on past this one; or, without one, to the last frame's bits at its quantizer, where that
    /// frame was coarser and took less. Past the last frame's quantizer, or without a line, they
    /// fall with the square of the model's bits per macroblock.
    fn fitting(&self, bits: i64, from: u8, before: Option<(u8, i64)>, room: i64) -> u8 {
        let line = |(a, at_a): (u8, i64), (b, at_b): (u8, i64), q: u8| {
            let along = i64::from(q) - i64::from(a);
            at_a + (at_b - at_a) * along / (i64::from(b) - i64::from(a))
        };
        let fall = |(from, bits): (u8, i64), q: u8| {
            let per_mb = |q: u8| f64::from(bits_per_mb(false, q, 1.0, self.config.profile));
            let ratio = per_mb(q) / per_mb(from);
            #[expect(
                clippy::cast_precision_loss,
                reason = "a frame's bits are far under 2^53"
            )]
            let bits = bits as f64 * ratio * ratio;
            round(bits)
        };
        let (this, last) = ((from, bits), (self.q_1, self.bits_1));
        let before = before.filter(|&(q, more)| q < from && more > bits);
        let coarser = self.coarser_last(bits, from);
        let at = |q: u8| match before {
            Some(before) => line(before, this, q),
            None if coarser && q < last.0 => line(this, last, q),
            None if coarser => fall(last, q),
            None => fall(this, q),
        };
        let worst = self.config.q_range.1;
        (from..worst).find(|&q| at(q) <= room).unwrap_or(worst)
    }

    /// Takes a P frame's refresh as its pick made it (D137), `mbs` macroblocks of its `changed`
    /// ones at quantizer `q`, before [`RateControl::update`] takes the frame: its share weighs
    /// the frame's projection, and the bits per macroblock of the frames planned after it.
    pub fn refreshed(&mut self, mbs: u32, changed: u32, q: u8) {
        let share = if changed > 0 {
            f64::from(mbs.min(changed)) / f64::from(changed)
        } else {
            0.0
        };
        self.refresh_share = share;
        self.refresh_now = (mbs > 0).then_some((share, q));
    }

    /// Takes a frame's size, coded at `coded.q`: the buffer's correction for the target it was
    /// charged, and libvpx's `vp9_rc_postencode_update` for the correction factors and the
    /// quantizer averages. A P frame's parts correct the refinement factor by its refined
    /// superblocks' bits and the P-frame factor by its changed ones', and leave the rest as the
    /// next frames' overhead; a frame without them corrects its kind's factor by its whole size.
    /// The factors and averages move only for fresh content, and a P frame with
    /// [`few_changed`] macroblocks counts as none.
    pub fn update(&mut self, coded: &Coded) {
        let bits = |bytes: u64| i64::try_from(bytes.saturating_mul(8)).unwrap_or(i64::MAX);
        let failed = self.attempt.take();
        let failed = failed.filter(|&(q, bits)| self.coarser_last(bits, q));
        if let Mode::Cbr { .. } = self.config.mode {
            // update_buffer_level_postencode, with the floor libvpx keeps for screen content and
            // a second's bits for games and video.
            let sent = bits(coded.sent_bytes);
            self.bits_off_target =
                (self.bits_off_target + coded.target - sent).clamp(-self.debt(), self.maximum);
            self.queue = (self.queue - self.avg_frame_bandwidth).max(0) + sent;
        }
        let fresh_bits = match coded.parts {
            None => bits(coded.coded_bytes),
            Some(parts) => {
                let wide = |bits: u64| i64::try_from(bits).unwrap_or(i64::MAX);
                let (changed, refined) = (wide(parts.changed_bits), wide(parts.refined_bits));
                self.overhead = bits(coded.coded_bytes)
                    .saturating_sub(changed)
                    .saturating_sub(refined)
                    .max(0);
                if parts.refinement_bits > 0 || parts.recoded_mbs > 0 {
                    self.correct_refinement(&parts, refined, coded.target);
                }
                changed
            }
        };
        // A P frame with few changed macroblocks was planned as one with none (D169).
        let fresh = coded.effective_mbs > 0 && !few_changed(coded.effective_mbs >> 8, self.mbs);
        self.last_fresh = fresh;
        if !fresh {
            return;
        }
        let correction = self.update_factor(coded.key, coded.q, coded.effective_mbs, fresh_bits);
        if coded.key {
            self.finer_bits = 0;
        } else if let Some((q, bits)) = failed
            && q < coded.q
        {
            self.finer_bits = (bits - fresh_bits) / i64::from(coded.q - q);
        } else if self.finer_bits > 0 && coded.q < self.q_1 {
            let took = (fresh_bits - self.bits_1) / i64::from(self.q_1 - coded.q);
            self.finer_bits = (self.finer_bits + took.max(0)) / 2;
        } else {
            self.finer_bits /= 2;
        }
        self.q_2 = self.q_1;
        self.q_1 = coded.q;
        self.bits_1 = if coded.key { i64::MAX } else { fresh_bits };
        self.rc_2 = self.rc_1;
        self.rc_1 = if correction > 110 {
            -1
        } else if correction < 90 {
            1
        } else {
            0
        };
        // No resonance guard after a massive overshoot.
        if self.rc_1 == -1 && self.rc_2 == 1 && correction > 1000 {
            self.rc_2 = 0;
        }
        let average = u32::from(self.avg_q.get(coded.key));
        // ROUND_POWER_OF_TWO(3 * avg + q, 2).
        let average = (3 * average + u32::from(coded.q) + 2) >> 2;
        self.avg_q
            .set(coded.key, u8::try_from(average).unwrap_or(u8::MAX));
    }

    /// The correction factor for a kind of frame (`get_rate_correction_factor`).
    fn factor(&self, key: bool) -> f64 {
        self.factors.get(key).clamp(MIN_FACTOR, MAX_FACTOR)
    }

    /// The factor that prices refinement (D47).
    fn refinement_factor(&self) -> f64 {
        self.refinement.clamp(MIN_FACTOR, MAX_FACTOR)
    }

    /// The same as a pick takes it, 16.16.
    fn refinement_scale(&self) -> u32 {
        u32::try_from(round(self.refinement_factor() * 65536.0)).unwrap_or(u32::MAX)
    }

    /// The refresh's quota in a P frame's 8x8 blocks (D137): screen content under a bitrate.
    fn refresh_cells(&self) -> u32 {
        match self.config.mode {
            Mode::Cbr { .. } if self.config.screen => {
                let percent = if self.since_key <= REFRESH_START_FRAMES {
                    REFRESH_PERCENT_START
                } else {
                    REFRESH_PERCENT
                };
                let cells = u64::from(self.config.width.div_ceil(8))
                    * u64::from(self.config.height.div_ceil(8));
                u32::try_from(percent * cells / 100).unwrap_or(u32::MAX)
            }
            _ => 0,
        }
    }

    /// The next frame's weights at the coarsest quantizer (D290): libvpx's, and where the last
    /// frame took that quantizer, more for each sixteenth of a frame's share that the link still
    /// has to send when the frame comes, past the VBV less half a share.
    fn coarsest(&self) -> Weights {
        let worst = self.config.q_range.1;
        let share = self.avg_frame_bandwidth;
        let waiting = (self.queue - share).max(0);
        let behind = if self.q_1 == worst {
            (waiting - self.maximum + share / 2) * 16 / share.max(1)
        } else {
            0
        };
        let behind = u32::try_from(behind.clamp(0, MOST_BEHIND.into())).unwrap_or(0);
        // In 64 bits: a 10-bit error's weight passes 32 before the division.
        let times = |weight: u32, sixteenths: u32| {
            u32::try_from(u64::from(weight) * u64::from(sixteenths) / 16).unwrap_or(u32::MAX)
        };
        let profile = self.config.profile;
        Weights {
            sad_per_bit: times(cost::sad_per_bit(worst, profile), 16 + SAD_STEP * behind),
            rdmult: times(
                cost::rdmult(worst, profile),
                16 + ERROR_STEP * behind.saturating_sub(SAD_ALONE),
            ),
        }
    }

    /// The largest frame, in bits.
    fn cap_bits(&self) -> i64 {
        i64::try_from(self.config.cap.saturating_mul(8)).unwrap_or(i64::MAX)
    }

    /// vp9_new_framerate and vp9_rc_update_framerate, and the optimal level the frame's share
    /// leaves.
    fn set_frame_rate(&mut self, rate: f64) {
        self.frame_rate = if rate < 0.1 { 30.0 } else { rate };
        let mut one_frame = false;
        if let Mode::Cbr { bitrate } = self.config.mode {
            #[expect(
                clippy::cast_precision_loss,
                reason = "libvpx divides the bitrate as a double"
            )]
            let share = bitrate as f64 / self.frame_rate;
            self.avg_frame_bandwidth = saturate_int(round(share));
            // A VBV of at most a frame's share at the frame rate configured.
            let (num, den) = self.config.frame_rate;
            one_frame = u128::try_from(self.maximum).unwrap_or(0) * u128::from(num)
                <= u128::from(bitrate) * u128::from(den);
        }
        // libvpx's model has an optimal level besides the size and the start: 5/6 of the size,
        // vpxenc's ratio, the level a buffer on target holds before each frame's fill. A larger
        // VBV takes it no higher than the size less a frame's share at the frame rate the
        // timestamps give: aimed higher, the fill would overflow the size every frame and the
        // stream run under its bitrate, by a fifth when a one-second VBV takes frames 1.5 times
        // a second. A one-frame VBV overflows at any level, and keeps libvpx's 5/6 (D143): its P
        // frames aim near 3/4 of the share and the stream runs under its bitrate for the
        // headroom. At the capped level, 0, one percent of it was a bit, and the target flipped
        // between 3/4 and the whole buffer on the sign of the last frame's miss; the frames
        // aimed at the whole buffer went over it on any error.
        self.optimal = if one_frame {
            self.maximum * 5 / 6
        } else {
            (self.maximum * 5 / 6)
                .min(self.maximum - self.avg_frame_bandwidth)
                .max(0)
        };
    }

    /// libvpx's `adjust_frame_rate`: a step to the rate of this frame's duration when it differs
    /// from the last one's by a tenth or more, otherwise that rate averaged in over the last
    /// second.
    #[expect(
        clippy::cast_precision_loss,
        reason = "libvpx computes the rate from timestamps as doubles"
    )]
    fn follow(&mut self, timestamp: u64) {
        let ticks = self.config.ticks_per_second;
        if ticks == 0 {
            return;
        }
        let (Some(first), Some(last)) = (self.first_time, self.last_time) else {
            self.first_time = Some(timestamp);
            self.last_time = Some(timestamp);
            return;
        };
        let Some(this) = timestamp.checked_sub(last).filter(|&d| d > 0) else {
            return;
        };
        let step = self.last_duration.is_none_or(|last_duration| {
            (i128::from(this) - i128::from(last_duration)) * 10 / i128::from(last_duration) != 0
        });
        let ticks_f = ticks as f64;
        let rate = if step {
            ticks_f / this as f64
        } else {
            let interval = ((timestamp - first) as f64).min(ticks_f);
            let mut duration = ticks_f / self.frame_rate;
            duration *= interval - duration + this as f64;
            duration /= interval;
            ticks_f / duration
        };
        self.set_frame_rate(rate);
        self.last_duration = Some(this);
        self.last_time = Some(timestamp);
    }

    /// vp9_calc_pframe_target_size_one_pass_cbr, from the level before the frame's fill.
    fn pframe_target(&self) -> i64 {
        let diff = self.optimal - self.bits_off_target;
        let one_pct_bits = 1 + self.optimal / 100;
        let min_frame_target = (self.avg_frame_bandwidth >> 4).max(FRAME_OVERHEAD_BITS);
        let mut target = self.avg_frame_bandwidth;
        if diff > 0 {
            let pct_low = (diff / one_pct_bits).min(UNDERSHOOT_PCT);
            target -= target * pct_low / 200;
        } else if diff < 0 {
            let pct_high = (-diff / one_pct_bits).min(OVERSHOOT_PCT);
            target += target * pct_high / 200;
        }
        target.min(i64::from(i32::MAX)).max(min_frame_target)
    }

    /// vp9_calc_iframe_target_size_one_pass_cbr and vp9_rc_clamp_iframe_target_size.
    #[expect(
        clippy::cast_precision_loss,
        reason = "libvpx compares the frame count with half the frame rate as doubles"
    )]
    fn iframe_target(&self) -> i64 {
        let target = if self.frames == 0 {
            self.starting / 2
        } else {
            let rate = self.frame_rate;
            let mut boost = round(2.0 * rate - 16.0).max(32);
            let since = self.since_key as f64;
            if since < rate / 2.0 {
                boost = round(boost as f64 * since / (rate / 2.0));
            }
            ((16 + boost) * self.avg_frame_bandwidth) >> 4
        };
        target
            .min(i64::from(i32::MAX))
            .min(self.max_frame_bandwidth)
    }

    /// The most the buffer owes, in bits: its size for screen content, as libvpx's; for games and
    /// video, whose debt libvpx does not bound, a second's bits, or its size where that is more.
    fn debt(&self) -> i64 {
        match self.config.mode {
            Mode::Cbr { bitrate } if !self.config.screen => {
                self.maximum.max(i64::try_from(bitrate).unwrap_or(i64::MAX))
            }
            _ => self.maximum,
        }
    }

    /// The best and worst quantizer a frame may take: rc_pick_q_and_bounds_one_pass_cbr's
    /// bounds, at the buffer's `level` after the frame's fill.
    fn bounds(&self, key: bool, level: i64) -> (u8, u8) {
        let (best_q, worst_q) = self.config.q_range;
        let worst = if key {
            i64::from(worst_q)
        } else {
            self.active_worst(level)
        };
        let best = if key {
            if self.frames > 0 {
                let best = active_quality(
                    self.avg_q.key,
                    KF_BOOST,
                    KF_LOW,
                    KF_HIGH,
                    &self.kf_low_minq,
                    &self.kf_high_minq,
                );
                // A somewhat lower best quantizer for key frames of small formats.
                let factor =
                    if u64::from(self.config.width) * u64::from(self.config.height) <= 352 * 288 {
                        0.75
                    } else {
                        1.0
                    };
                let profile = self.config.profile;
                let q = q_value(best, profile);
                i64::from(best) + i64::from(compute_qdelta(best_q, worst_q, q, q * factor, profile))
            } else {
                i64::from(best_q)
            }
        } else {
            let basis = if self.frames > 1 {
                self.avg_q.inter
            } else {
                self.avg_q.key
            };
            let index = i64::from(basis).min(worst);
            i64::from(lookup(&self.rtc_minq, index))
        };
        let best = best.clamp(i64::from(best_q), i64::from(worst_q));
        let worst = worst.clamp(best, i64::from(worst_q));
        (clamp_q(best), clamp_q(worst))
    }

    /// calc_active_worst_quality_one_pass_cbr for a P frame: from the ambient quantizer, lower
    /// when the buffer is above its optimal level, up to the worst when below. For games and
    /// video the drop stops at the finest quantizer at which the model puts a frame at no more
    /// than the ambient quantizer's plus the bits above the optimal level (D273).
    fn active_worst(&self, level: i64) -> i64 {
        let worst_q = i64::from(self.config.q_range.1);
        let critical = self.optimal >> 3;
        let ambient = i64::from(if self.frames < KEY_WEIGHT_FRAMES {
            self.avg_q.inter.min(self.avg_q.key)
        } else {
            self.avg_q.inter
        });
        let mut worst = worst_q.min((ambient * 5) >> 2);
        if level > self.optimal {
            let max_down = if self.config.screen {
                worst >> 3
            } else {
                worst / 3
            };
            if max_down != 0 {
                let step = (self.maximum - self.optimal) / max_down;
                if step != 0 {
                    worst -= (level - self.optimal) / step;
                }
            }
            if !self.config.screen {
                let share = self.avg_frame_bandwidth.max(1);
                let profile = self.config.profile;
                let per_mb = |q: u8| i64::from(bits_per_mb(false, q, 1.0, profile));
                let most = per_mb(clamp_q(ambient))
                    .saturating_mul(share.saturating_add(level - self.optimal))
                    / share;
                let paid = (0..=clamp_q(ambient))
                    .find(|&q| per_mb(q) <= most)
                    .map_or(ambient, i64::from);
                worst = worst.max(paid);
            }
        } else if level > critical {
            if critical != 0 {
                let step = self.optimal - critical;
                if step != 0 {
                    worst = ambient + (worst_q - ambient) * (self.optimal - level) / step;
                }
            }
        } else {
            worst = worst_q;
        }
        worst
    }

    /// vp9_rc_update_rate_correction_factors, with the projected size taken over the macroblocks
    /// the frame's prediction was worth, `mbs` 256ths of them; returns the size as a percentage
    /// of the projection, which libvpx's guard against resonance reads.
    fn update_factor(&mut self, key: bool, q: u8, mbs: u32, bits: i64) -> i64 {
        let factor = self.factor(key);
        let profile = self.config.profile;
        let per_mb = i64::from(bits_per_mb(key, q, factor, profile).max(0));
        // vp9_cyclic_refresh_estimate_bits_at_q: the frame's refreshed share at its quantizer.
        let per_mb = match self.refresh_now.take() {
            Some((share, rq)) if !key => {
                let at = i64::from(bits_per_mb(key, rq, factor, profile).max(0));
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "libvpx weighs bits per macroblock as doubles; they are under 2^31"
                )]
                let weighted = (1.0 - share) * per_mb as f64 + share * at as f64;
                round(weighted)
            }
            _ => per_mb,
        };
        let projected = (per_mb.saturating_mul(i64::from(mbs)) >> (BPER_MB_NORMBITS + 8))
            .max(FRAME_OVERHEAD_BITS);
        let (factor, correction) = correct(factor, &mut self.damped, projected, bits);
        self.factors.set(key, factor);
        correction
    }

    /// The same for the refinement factor: a P frame's refined superblocks' `bits` against their
    /// prediction priced again at the factor it holds now. Only a frame whose refinement the
    /// factor prices, at least half of the prediction, corrects it (D150): superblocks re-coded
    /// at their own quantizer are priced by the re-coding term alone and cost a fraction of it,
    /// and each such frame took the factor to a third of itself or less, down to its floor,
    /// until the next refinement of a whole screen was priced at nothing and came out several
    /// times the VBV. Nor does a frame whose prediction is under half its `target`, which spent
    /// what it had rather than what its budget allowed (D271).
    fn correct_refinement(&mut self, parts: &Parts, bits: i64, target: i64) {
        let factor = self.refinement_factor();
        let scaled = trunc(f64::from(parts.refinement_bits) * factor);
        let recoded = i64::from(recode_bits(parts.recoded_mbs));
        // The model's part stands outside the factor, which learns only from frames whose
        // history part is at least the model's (D163).
        let model = i64::from(parts.model_bits);
        if scaled.saturating_add(model) < recoded || scaled < model {
            return;
        }
        let projected = scaled
            .saturating_add(model)
            .saturating_add(recoded)
            .max(FRAME_OVERHEAD_BITS);
        if projected < target / 2 {
            return;
        }
        let (factor, _) = correct(factor, &mut self.refinement_damped, projected, bits);
        self.refinement = factor;
    }
}

/// libvpx's step of a correction factor (`vp9_rc_update_rate_correction_factors`) for a frame of
/// `bits` projected at `projected`, damped after the first (`damped`): the new factor, and the
/// size as a percentage of the projection.
fn correct(factor: f64, damped: &mut bool, projected: i64, bits: i64) -> (f64, i64) {
    let mut correction = 100;
    if projected > FRAME_OVERHEAD_BITS {
        correction = bits.saturating_mul(100) / projected;
    }
    let limit = if *damped {
        0.25 + 0.5 * log_ratio(correction)
    } else {
        *damped = true;
        1.0
    };
    let mut factor = factor;
    #[expect(
        clippy::cast_precision_loss,
        reason = "libvpx scales the factor by an int percentage as a double"
    )]
    if correction > 102 {
        let step = trunc(100.0 + (correction - 100) as f64 * limit);
        factor = (factor * step as f64 / 100.0).min(MAX_FACTOR);
    } else if correction < 99 {
        let step = trunc(100.0 - (100 - correction) as f64 * limit);
        factor = (factor * step as f64 / 100.0).max(MIN_FACTOR);
    }
    (factor.clamp(MIN_FACTOR, MAX_FACTOR), correction)
}

/// The quantizer for a frame that codes `coded_mbs` macroblocks (libvpx's `vp9_rc_regulate_q`
/// and `adjust_q_cbr`, then the size cap). The GPU runs the same steps on the same integers.
pub fn pick_q(pick: &Pick, coded_mbs: u32) -> u8 {
    let bits_per_mb = |q: u8| i64::from(lookup_i32(&pick.bits_per_mb, q));
    let mut q = match pick.choice {
        Choice::Fixed(q) => q,
        // Nothing coded: the quantizer changes no bits, and the worst disturbs nothing.
        Choice::Regulate { worst, .. } if coded_mbs == 0 => worst,
        Choice::Regulate {
            best,
            worst,
            window,
            range,
            beyond_worst,
        } => {
            let target = u64::try_from(pick.target).unwrap_or(0);
            let per_mb = (target << BPER_MB_NORMBITS) / u64::from(coded_mbs);
            let per_mb = i64::try_from(per_mb)
                .unwrap_or(i64::MAX)
                .min(i64::from(i32::MAX));
            let mut q = worst;
            let mut last_error = i64::from(i32::MAX);
            for i in best..=worst {
                let at_q = bits_per_mb(i);
                let diff = (per_mb - at_q).clamp(-i64::from(i32::MAX), i64::from(i32::MAX));
                if at_q <= per_mb {
                    q = if diff <= last_error {
                        i
                    } else {
                        i.saturating_sub(1)
                    };
                    break;
                }
                last_error = -diff;
            }
            if let Some(window) = window {
                let clamped = q.clamp(window.low, window.high);
                q = if window.overshot && q > clamped {
                    u8::try_from((u16::from(q) + u16::from(clamped)) >> 1).unwrap_or(q)
                } else {
                    clamped
                };
            }
            q = q.clamp(range.0, range.1);
            if q > worst && !beyond_worst {
                q = worst;
            }
            q
        }
    };
    // The size cap: the predicted size within half of it, so a frame takes the replacement only
    // when the model is out by twice or more.
    let predicted = |q: u8| {
        ((bits_per_mb(q).max(0) * i64::from(coded_mbs)) >> BPER_MB_NORMBITS)
            .max(FRAME_OVERHEAD_BITS)
    };
    while q < u8::MAX && predicted(q) > pick.cap / 2 {
        q += 1;
    }
    q
}

/// The refresh quantizer for a frame at quantizer index `q` under a bitrate searching
/// `best..worst` (D137): libvpx's `compute_deltaq` at `rate_ratio_qdelta` 2 and
/// `max_qdelta_perc` 60, the first index from `best` with at most twice q's bits per macroblock
/// (`vp9_compute_qdelta_by_rate`, `worst` if none), at most 60% of q finer. Not finer than `q`
/// where `q` has nothing finer to go to.
pub fn refresh_q(q: u8, best: u8, worst: u8, profile: Profile) -> u8 {
    let per_mb = |q: u8| i64::from(bits_per_mb(false, q, 1.0, profile));
    let goal = REFRESH_RATE_RATIO * per_mb(q);
    let found = (best..worst).find(|&i| per_mb(i) <= goal).unwrap_or(worst);
    let most = REFRESH_MAX_DELTA_PERCENT * i32::from(q) / 100;
    let delta = (i32::from(found) - i32::from(q)).max(-most);
    clamp_q(i64::from(i32::from(q) + delta))
}

/// The quantizer a frame with nothing changed refines to from `last`, the coarsest last
/// quantizer above `floor`: the first below it with twice its bits per macroblock, libvpx's
/// `rate_ratio_qdelta` for screen content, or `floor` (D45).
pub fn refinement_q(pick: &Pick, last: u8, floor: u8) -> u8 {
    let per_mb = |q: u8| i64::from(lookup_i32(&pick.bits_per_mb, q).max(0));
    let goal = per_mb(last).saturating_mul(2);
    (floor..last)
        .rev()
        .find(|&q| per_mb(q) >= goal)
        .unwrap_or(floor)
}

/// The most bits one superblock's refinement is priced at, before the refinement factor and
/// after it (D48): a rank's sum over the 8,160 superblocks of an 8K frame then fits 32 bits.
pub const MAX_SUPERBLOCK_BITS: u32 = (1 << 18) - 1;

/// What re-coding `mbs` macroblocks costs before any residual, in bits.
fn recode_bits(mbs: u32) -> u32 {
    mbs.saturating_mul(RECODE_MB_BITS.unsigned_abs() >> BPER_MB_NORMBITS)
}

/// An unchanged superblock's refinement at quantizer `q` before the refinement factor and the
/// re-coding, in bits (D48): the bits of its last fresh or refinement coding less their
/// re-coding, times the model's ratio of the step from its last quantizer to `q` to that coding's
/// step, which for fresh content is the bits at its last quantizer and for a refinement at least
/// half of them (D97: a refinement by a step of a few indices would otherwise price the next one
/// at many times its bits); to settle at its own quantizer, an eighth of them.
pub fn refinement_bits(pick: &Pick, sb: &Superblock, q: u8) -> u32 {
    let per_mb = |q: u8| i64::from(lookup_i32(&pick.bits_per_mb, q).max(0));
    let net = i64::from(sb.history.bits.saturating_sub(recode_bits(sb.mbs)));
    let bits = if sb.last_q > q {
        let step = (per_mb(q) - per_mb(sb.last_q)).max(0);
        let before = if sb.history.from_q == 0 {
            per_mb(sb.last_q)
        } else {
            (per_mb(sb.last_q) - per_mb(sb.history.from_q)).max(per_mb(sb.last_q) / 2)
        };
        if before > 0 { net * step / before } else { net }
    } else {
        net / 8
    };
    u32::try_from(bits.clamp(0, i64::from(MAX_SUPERBLOCK_BITS))).unwrap_or(MAX_SUPERBLOCK_BITS)
}

/// `bits` of [`refinement_bits`] at the refinement factor ([`Pick::refinement_scale`]), at most
/// [`MAX_SUPERBLOCK_BITS`].
fn scaled_refinement(pick: &Pick, bits: u32) -> u32 {
    let scaled = (u64::from(bits) * u64::from(pick.refinement_scale)) >> 16;
    u32::try_from(scaled.min(u64::from(MAX_SUPERBLOCK_BITS))).unwrap_or(MAX_SUPERBLOCK_BITS)
}

/// What a frame at quantizer `q` predicts an unchanged superblock's refinement costs, in bits:
/// [`refinement_bits`] at the refinement factor, or the [`residual_price`] where that is more, and
/// the re-coding of its macroblocks.
pub fn refinement_cost(pick: &Pick, sb: &Superblock, q: u8) -> u32 {
    let scaled = scaled_refinement(pick, refinement_bits(pick, sb, q));
    scaled.max(residual_price(sb, q, pick.profile)) + recode_bits(sb.mbs)
}

/// libvpx's Laplacian rate model (`vp9_model_rd_from_var_lapndz`, `vp9/encoder/vp9_rd.c`): the
/// rate, in Q10 bits a sample, at each of its normalized squares of the quantizer step over the
/// residual's variance, and those squares, Q10.
pub const RESIDUAL_RATE_Q10: [u32; 104] = [
    65536, 6086, 5574, 5275, 5063, 4899, 4764, 4651, 4553, 4389, 4255, 4142, 4044, 3958, 3881,
    3811, 3748, 3635, 3538, 3453, 3376, 3307, 3244, 3186, 3133, 3037, 2952, 2877, 2809, 2747, 2690,
    2638, 2589, 2501, 2423, 2353, 2290, 2232, 2179, 2130, 2084, 2001, 1928, 1862, 1802, 1748, 1698,
    1651, 1608, 1530, 1460, 1398, 1342, 1290, 1243, 1199, 1159, 1086, 1021, 963, 911, 864, 821,
    781, 745, 680, 623, 574, 530, 490, 455, 424, 395, 345, 304, 269, 239, 213, 190, 171, 154, 126,
    104, 87, 73, 61, 52, 44, 38, 28, 21, 16, 12, 10, 8, 6, 5, 3, 2, 1, 1, 1, 0, 0,
];
pub const RESIDUAL_XSQ_Q10: [u32; 104] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128, 144, 160, 176, 192,
    208, 224, 256, 288, 320, 352, 384, 416, 448, 480, 544, 608, 672, 736, 800, 864, 928, 992, 1120,
    1248, 1376, 1504, 1632, 1760, 1888, 2016, 2272, 2528, 2784, 3040, 3296, 3552, 3808, 4064, 4576,
    5088, 5600, 6112, 6624, 7136, 7648, 8160, 9184, 10208, 11232, 12256, 13280, 14304, 15328,
    16352, 18400, 20448, 22496, 24544, 26592, 28640, 30688, 32736, 36832, 40928, 45024, 49120,
    53216, 57312, 61408, 65504, 73696, 81888, 90080, 98272, 106464, 114656, 122848, 131040, 147424,
    163808, 180192, 196576, 212960, 229344, 245728,
];
/// The model's largest normalized square.
const RESIDUAL_MAX_XSQ_Q10: u64 = 245_727;

/// The weight of the residual model's bits in a refinement's price, 16.16: 0.42, the bits the
/// entropy coder counted over the model's on desktop traces (D160).
pub const RESIDUAL_WEIGHT: u32 = 27_525;

/// The quantizer step the residual model takes at index `q`: libvpx's AC quantizer over 8 for
/// 8-bit samples, at least 1.
#[must_use]
pub fn residual_step(q: u8, profile: Profile) -> u32 {
    let [_, ac_steps] = steps(profile);
    let ac = step_at(ac_steps, usize::from(q));
    u32::try_from(ac >> 3).unwrap_or(0).max(1)
}

/// libvpx's `model_rd_norm`: the rate of normalized square `xsq`, Q10 bits a sample.
fn residual_rate_norm(xsq: u32) -> u64 {
    let tmp = (xsq >> 2) + 8;
    let k = tmp.ilog2() - 3;
    let xq = usize::try_from((k << 3) + ((tmp >> k) & 7)).unwrap_or(0);
    let at = |table: &[u32; 104], i: usize| i64::from(table.get(i).copied().unwrap_or(0));
    let a = ((i64::from(xsq) - at(&RESIDUAL_XSQ_Q10, xq)) << 10) >> (2 + k);
    let b = (1 << 10) - a;
    u64::try_from((at(&RESIDUAL_RATE_Q10, xq) * b + at(&RESIDUAL_RATE_Q10, xq + 1) * a) >> 10)
        .unwrap_or(0)
}

/// libvpx's `vp9_model_rd_from_var_lapndz`: the rate of squared error `sse` over 2^`n_log2`
/// samples at quantizer step `qstep`, in 1/512 bits.
fn residual_rate(sse: u32, n_log2: u32, qstep: u32) -> u64 {
    if sse == 0 {
        return 0;
    }
    let num = (u64::from(qstep * qstep) << (n_log2 + 10)) + u64::from(sse >> 1);
    let xsq = (num / u64::from(sse)).min(RESIDUAL_MAX_XSQ_Q10);
    let rate = residual_rate_norm(u32::try_from(xsq).unwrap_or(0));
    ((rate << n_log2) + 1) >> 1
}

/// The residual model's bits for refining `sb` at quantizer index `q` (D163): libvpx's Laplacian
/// model of its luma's squared error and of each chroma plane's, over their visible samples.
#[must_use]
pub fn residual_bits(sb: &Superblock, q: u8, profile: Profile) -> u32 {
    let step = residual_step(q, profile);
    let luma = (sb.cells.max(1) * 64).ilog2();
    let chroma = (sb.cells.max(1) * 16).ilog2();
    let [y, u, v] = sb.sse;
    let rate = residual_rate(y, luma, step)
        + residual_rate(u, chroma, step)
        + residual_rate(v, chroma, step);
    u32::try_from(rate / 512).unwrap_or(u32::MAX)
}

/// The least a refinement of `sb` to quantizer index `q` is priced at, outside the refinement
/// factor (D163): its [`residual_bits`] at [`RESIDUAL_WEIGHT`], at most [`MAX_SUPERBLOCK_BITS`];
/// nothing for a re-coding at its own quantizer, which codes what is left.
#[must_use]
pub fn residual_price(sb: &Superblock, q: u8, profile: Profile) -> u32 {
    if sb.last_q <= q {
        return 0;
    }
    let price = (u64::from(residual_bits(sb, q, profile)) * u64::from(RESIDUAL_WEIGHT)) >> 16;
    u32::try_from(price.min(u64::from(MAX_SUPERBLOCK_BITS))).unwrap_or(MAX_SUPERBLOCK_BITS)
}

/// The most of a P frame's target, in quarters, that refinement's demand takes from its changed
/// macroblocks (D97).
const RESERVE_QUARTERS: i64 = 3;

/// What scene detection finds in a P frame ([`detect_scene`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneDetection {
    /// The frame is a scene change: it is picked as [`Pick::scene_change`] describes.
    pub change: bool,
    /// The running average after the frame.
    pub average: u32,
}

/// Scene detection (D156): libvpx's `vp9_scene_detection_onepass` for one layer without lag, as
/// the GPU's pick runs it. `sads` holds each superblock's sum of absolute differences between its
/// luma and the previous frame's, `sb_cols` to a row; the superblocks off the frame's border on a
/// checkerboard, those whose row and column are both even or both odd, are sampled. A frame that
/// detects is a scene change where the mean of the samples, rounded down, exceeds both 20,000 and
/// 8 times `average`, the running average before the frame, and fewer than a quarter of the
/// samples are zero (libvpx: three quarters). The average then moves a quarter of the way to the
/// mean, rounded down, unless the frame's [`Scene`] is off.
#[must_use]
pub fn detect_scene(scene: Scene, sads: &[u32], sb_cols: usize, average: u32) -> SceneDetection {
    if scene == Scene::Off || sb_cols == 0 {
        return SceneDetection {
            change: false,
            average,
        };
    }
    let sb_rows = sads.len() / sb_cols;
    let (mut sum, mut samples, mut zero) = (0u64, 0u64, 0u64);
    for (i, &sad) in sads.iter().enumerate() {
        let (row, col) = (i / sb_cols, i % sb_cols);
        if row > 0 && col > 0 && row + 1 < sb_rows && col + 1 < sb_cols && row % 2 == col % 2 {
            sum += u64::from(sad);
            samples += 1;
            zero += u64::from(sad == 0);
        }
    }
    let mean = sum.checked_div(samples).unwrap_or(0);
    let change = scene == Scene::Detect
        && mean > SCENE_MIN_SAD.max(u64::from(average) * SCENE_RATIO)
        && zero < samples >> 2;
    SceneDetection {
        change,
        average: u32::try_from((3 * u64::from(average) + mean) >> 2).unwrap_or(u32::MAX),
    }
}

/// Whether a P frame's changed macroblocks, of the frame's `frame_mbs`, are too few to regulate:
/// some, but under 1% (D169), a blinking cursor's or a few typed characters'. Such a frame is
/// planned as one with nothing changed ([`pick_frame`]) and leaves the rate state as one does
/// ([`RateControl::update`]).
pub fn few_changed(changed_mbs: u32, frame_mbs: u32) -> bool {
    changed_mbs > 0 && u64::from(changed_mbs) * 100 < u64::from(frame_mbs)
}

/// A P frame's quantizer, and which of `superblocks`, in raster order, it codes: one for each in
/// `coded` (D38, D41, D45, D48, D97). The GPU makes the same choice on the same integers.
///
/// - Changed superblocks are coded. So is an unchanged one last coded at a coarser quantizer
///   than the frame's, which the frame refines, or at the frame's own if it has not settled; one
///   last coded at the frame's quantizer and settled, or at a finer one, stays static.
/// - At a constant quantizer the frame codes every such superblock, its quantizer raised only by
///   the size cap.
/// - Under a bitrate the changed macroblocks take [`pick_q`], and the target they leave refines.
///   While unchanged superblocks wait above the floor, the changed macroblocks' quantizer comes
///   from the target less refinement's demand at that quantizer, every superblock the frame may
///   refine at its [`refinement_cost`], at most three quarters of the target; found twice from
///   the quantizer the whole target gives. libvpx's cyclic refresh weighs its refreshed segment
///   into the base quantizer's estimate likewise. Changed content would otherwise take the whole
///   target in every frame that has some, and a still desktop around a playing video would wait
///   seconds for its refinement.
///   A frame with nothing changed refines at [`refinement_q`] from the coarsest superblock left,
///   down to the session's minimum, or, when its target cannot pay for the superblock it would
///   refine first, at the finest quantizer it can: a frame that refined nothing would teach the
///   rate control nothing, and every frame after it would do the same. So does a frame with
///   [`few_changed`] macroblocks (D169), their prediction at the quantizer off the target first,
///   the quantizer raised, at most to the range's high end, until they fit it.
/// - Refinement goes coarsest last quantizer first, then the unsettled superblocks at the frame's,
///   in raster order within each, while the total fits, each superblock at its own
///   [`refinement_cost`].
/// - Under a bitrate, a frame whose changed macroblocks are at least three quarters of all of
///   them refreshes moved content (D137) when [`Pick::refresh_cells`] is not 0 and its refresh
///   quantizer is finer than its own: from superblock `refresh_start` (0 if past the end) on,
///   wrapping around, it takes each changed superblock last coded coarser than the refresh
///   quantizer, until it has taken that many 8x8 blocks or come back to the start. The
///   superblocks it refreshes are those the scan passed before [`FramePick::refresh_next`].
pub fn pick_frame(
    pick: &Pick,
    superblocks: &[Superblock],
    refresh_start: u32,
    coded: &mut [bool],
) -> FramePick {
    let per_mb = |q: u8| i64::from(lookup_i32(&pick.bits_per_mb, q).max(0));
    // Refinement goes no finer than this.
    let floor = match pick.choice {
        Choice::Fixed(q) => q,
        Choice::Regulate { range, .. } => range.0,
    };
    let unchanged = |sb: &Superblock| sb.change != Change::Changed;
    let changed = superblocks
        .iter()
        .filter(|sb| !unchanged(sb))
        .fold(0u32, |sum, sb| sum.saturating_add(sb.mbs));
    let coarsest = superblocks
        .iter()
        .filter(|sb| unchanged(sb) && sb.last_q > floor)
        .map(|sb| sb.last_q)
        .max();
    // The rank in which refinement takes an unchanged superblock at `q`: 255 - last for a last
    // quantizer above q, then 255 - q for the unsettled at q; none where the frame cannot gain.
    let rank_of = |sb: &Superblock, q: u8| -> Option<u8> {
        if !unchanged(sb) {
            None
        } else if sb.last_q > q {
            Some(u8::MAX - sb.last_q)
        } else if sb.last_q == q && sb.change == Change::Unsettled {
            Some(u8::MAX - q)
        } else {
            None
        }
    };
    let cost = |sb: &Superblock, q: u8| u64::from(refinement_cost(pick, sb, q));
    // Everything a frame at `q` may code, scaled by 2^9.
    let everything = |q: u8| {
        let refined: u64 = superblocks
            .iter()
            .filter(|sb| rank_of(sb, q).is_some())
            .map(|sb| cost(sb, q))
            .sum();
        per_mb(q)
            .saturating_mul(i64::from(changed))
            .saturating_add(i64::try_from(refined << BPER_MB_NORMBITS).unwrap_or(i64::MAX))
    };
    let limit = pick.cap / 2;
    // The quantizer, and what refinement may spend, in bits: none for a constant quantizer.
    let (q, budget) = match pick.choice {
        Choice::Fixed(fixed) => {
            let mut q = fixed;
            while q < u8::MAX
                && (everything(q) >> BPER_MB_NORMBITS).max(FRAME_OVERHEAD_BITS) > limit
            {
                q += 1;
            }
            (q, None)
        }
        Choice::Regulate { worst, range, .. } => {
            let room = pick.target.min(limit).saturating_mul(1 << BPER_MB_NORMBITS);
            let bits = |scaled: i64| u64::try_from(scaled.max(0) >> BPER_MB_NORMBITS).unwrap_or(0);
            let frame_mbs = superblocks
                .iter()
                .fold(0u32, |sum, sb| sum.saturating_add(sb.mbs));
            if changed > 0 && !few_changed(changed, frame_mbs) {
                let mut q = pick_q(pick, changed);
                if coarsest.is_some() {
                    let whole = pick.target.max(0);
                    let most = whole.saturating_mul(RESERVE_QUARTERS) / 4;
                    for _ in 0..2 {
                        let demand: u64 = superblocks
                            .iter()
                            .filter(|sb| rank_of(sb, q).is_some())
                            .map(|sb| cost(sb, q))
                            .sum();
                        let rest = Pick {
                            target: whole - i64::try_from(demand).unwrap_or(i64::MAX).min(most),
                            ..*pick
                        };
                        q = pick_q(&rest, changed);
                    }
                }
                let left = room.saturating_sub(per_mb(q).saturating_mul(i64::from(changed)));
                (q, Some(bits(left)))
            } else {
                // A few changed macroblocks' prediction comes off the budget first (D169).
                let changed_at = |q: u8| per_mb(q).saturating_mul(i64::from(changed));
                let budget = |q: u8| bits(room.saturating_sub(changed_at(q)));
                let mut q = match coarsest {
                    Some(last) => {
                        let q = refinement_q(pick, last, floor).min(range.1);
                        // The superblock refinement takes first: a step too large for the target
                        // refines nothing, then or ever after.
                        let first = superblocks
                            .iter()
                            .find(|sb| unchanged(sb) && sb.last_q == last);
                        let fits = |q: u8| first.is_none_or(|sb| cost(sb, q) <= budget(q));
                        if fits(q) {
                            q
                        } else {
                            (q.saturating_add(1)..last.min(range.1.saturating_add(1)))
                                .find(|&step| fits(step))
                                .unwrap_or(q)
                        }
                    }
                    None if superblocks.iter().any(|sb| sb.change == Change::Unsettled) => floor,
                    None => worst,
                };
                // And they fit the room themselves, so that small motion stays regulated.
                while q < range.1 && changed_at(q) > room {
                    q += 1;
                }
                (q, Some(budget(q)))
            }
        }
    };

    // Each rank's cost; the frame takes every rank below `partial` and, of rank `partial`, the
    // superblocks in raster order while their costs stay within `allowed`.
    let mut ranks = [0u64; 256];
    for sb in superblocks {
        if let Some(rank) = rank_of(sb, q)
            && let Some(sum) = ranks.get_mut(usize::from(rank))
        {
            *sum += cost(sb, q);
        }
    }
    let mut partial: u16 = 256;
    let mut allowed = 0u64;
    if let Some(budget) = budget {
        let mut spent = 0u64;
        for (rank, &sum) in (0..=u8::MAX - q).zip(&ranks) {
            if spent + sum > budget {
                partial = u16::from(rank);
                allowed = budget - spent;
                break;
            }
            spent += sum;
        }
    }

    let mut pick_out = FramePick {
        q,
        changed_mbs: changed,
        ..FramePick::default()
    };
    let mut prefix = 0u64;
    for (sb, out) in superblocks.iter().zip(coded.iter_mut()) {
        let code = if unchanged(sb) {
            match rank_of(sb, q) {
                Some(rank) if u16::from(rank) < partial => true,
                Some(rank) if u16::from(rank) == partial => {
                    let cost = cost(sb, q);
                    let fits = prefix + cost <= allowed;
                    prefix += cost;
                    fits
                }
                Some(_) | None => false,
            }
        } else {
            true
        };
        *out = code;
        if code && unchanged(sb) {
            pick_out.refined += 1;
            // The history part and the model part apart (D163).
            let bits = refinement_bits(pick, sb, q);
            let model = residual_price(sb, q, pick.profile);
            if scaled_refinement(pick, bits) >= model {
                pick_out.refinement_bits = pick_out.refinement_bits.saturating_add(bits);
            } else {
                pick_out.model_bits = pick_out.model_bits.saturating_add(model);
            }
            pick_out.recoded_mbs = pick_out.recoded_mbs.saturating_add(sb.mbs);
        }
        let last = if code { q } else { sb.last_q };
        if code || last > floor {
            pick_out.pending += 1;
        }
    }

    // The refresh of moved content (D137): libvpx's cyclic refresh, in a frame that changes at
    // least three quarters of its macroblocks.
    pick_out.refresh_q = q;
    pick_out.refresh_next = refresh_start;
    let rq = pick.refresh_q.get(usize::from(q)).copied().unwrap_or(q);
    let all = superblocks
        .iter()
        .fold(0u64, |sum, sb| sum.saturating_add(u64::from(sb.mbs)));
    if matches!(pick.choice, Choice::Regulate { .. })
        && changed > 0
        && u64::from(changed) * 4 >= all * 3
        && pick.refresh_cells != 0
        && rq < q
    {
        let count = superblocks.len();
        let mut i = usize::try_from(refresh_start)
            .ok()
            .filter(|&i| i < count)
            .unwrap_or(0);
        let start = i;
        let (mut taken, mut mbs) = (0u32, 0u32);
        loop {
            if let Some(sb) = superblocks.get(i)
                && sb.change == Change::Changed
                && sb.last_q > rq
            {
                taken = taken.saturating_add(sb.cells);
                mbs = mbs.saturating_add(sb.mbs);
            }
            i = if i + 1 == count { 0 } else { i + 1 };
            if taken >= pick.refresh_cells || i == start {
                break;
            }
        }
        if mbs > 0 {
            pick_out.refreshed_mbs = mbs;
            pick_out.refresh_q = rq;
        }
        pick_out.refresh_next = u32::try_from(i).unwrap_or(0);
    }
    pick_out
}

/// libvpx's `vp9_convert_qindex_to_q`: the AC step in 8-bit samples, over 4.
fn q_value(q: u8, profile: Profile) -> f64 {
    let [_, ac_steps] = steps(profile);
    let scale = 4 << (profile.bit_depth() - 8);
    f64::from(step_at(ac_steps, usize::from(q))) / f64::from(scale)
}

/// libvpx's `vp9_rc_bits_per_mb`.
fn bits_per_mb(key: bool, q: u8, factor: f64, profile: Profile) -> i32 {
    let q = q_value(q, profile);
    let mut enumerator: i64 = if key { 2_700_000 } else { 1_800_000 };
    #[expect(
        clippy::cast_precision_loss,
        reason = "the enumerator is under 2^22, exact as a double"
    )]
    let scaled = trunc(enumerator as f64 * q) >> 12;
    enumerator += scaled;
    #[expect(
        clippy::cast_precision_loss,
        reason = "the enumerator is under 2^22, exact as a double"
    )]
    let bits = trunc(enumerator as f64 * factor / q);
    saturate_i32(bits)
}

/// Bits per macroblock at every quantizer index, for one kind of frame of `profile` at `factor`.
fn table(key: bool, factor: f64, profile: Profile) -> [i32; 256] {
    let mut table = [0; 256];
    for (q, bits) in (0..=u8::MAX).zip(table.iter_mut()) {
        *bits = bits_per_mb(key, q, factor, profile);
    }
    table
}

/// libvpx's `vp9_estimate_bits_at_q`.
#[cfg(test)]
fn estimate_bits(key: bool, q: u8, mbs: u32, factor: f64) -> i64 {
    let per_mb = i64::from(bits_per_mb(key, q, factor, Profile::Zero).max(0));
    ((per_mb * i64::from(mbs)) >> BPER_MB_NORMBITS).max(FRAME_OVERHEAD_BITS)
}

/// libvpx's `get_minq_index`: the best quantizer index for a worst quantizer `maxq`, by a cubic.
fn minq_index(maxq: f64, [x3, x2, x1]: [f64; 3], profile: Profile) -> u8 {
    let target = (((x3 * maxq + x2) * maxq + x1) * maxq).min(maxq);
    // The step from q 2.0 down to lossless, q 1.0.
    if target <= 2.0 {
        return 0;
    }
    (0..=u8::MAX)
        .find(|&i| target <= q_value(i, profile))
        .unwrap_or(u8::MAX)
}

/// One of libvpx's minimum quantizer tables (`init_minq_luts`), by worst quantizer index.
fn minq_table(cubic: [f64; 3], profile: Profile) -> [u8; 256] {
    let mut table = [0; 256];
    for (q, minq) in (0..=u8::MAX).zip(table.iter_mut()) {
        *minq = minq_index(q_value(q, profile), cubic, profile);
    }
    table
}

/// libvpx's `get_active_quality`: the best quantizer at worst `q`, between the low- and
/// high-motion tables by the boost.
fn active_quality(
    q: u8,
    boost: i32,
    low: i32,
    high: i32,
    low_motion: &[u8; 256],
    high_motion: &[u8; 256],
) -> u8 {
    let low_q = lookup(low_motion, i64::from(q));
    let high_q = lookup(high_motion, i64::from(q));
    if boost > high {
        low_q
    } else if boost < low {
        high_q
    } else {
        let gap = high - low;
        let offset = high - boost;
        let qdiff = i32::from(high_q) - i32::from(low_q);
        let adjustment = (offset * qdiff + (gap >> 1)) / gap;
        u8::try_from(i32::from(low_q) + adjustment).unwrap_or(u8::MAX)
    }
}

/// libvpx's `vp9_compute_qdelta`: the index step from quantizer `start` to `target`, searched in
/// `best..worst`.
fn compute_qdelta(best: u8, worst: u8, start: f64, target: f64, profile: Profile) -> i32 {
    let index = |value: f64| {
        let mut index = worst;
        for i in best..worst {
            index = i;
            if q_value(i, profile) >= value {
                break;
            }
        }
        i32::from(index)
    };
    index(target) - index(start)
}

/// min(1, |log10(correction / 100)|), libvpx's damping for a correction in percent.
fn log_ratio(correction: i64) -> f64 {
    if !(11..1000).contains(&correction) {
        return 1.0;
    }
    #[expect(clippy::cast_precision_loss, reason = "under 1000, exact")]
    let ratio = log10(correction as f64) - 2.0;
    if ratio < 0.0 { -ratio } else { ratio }
}

/// log10 of `x` >= 1, to within a few ulps: `core` has none. x = m 2^e with m in [1, 2), and
/// ln(m) = 2 atanh((m - 1) / (m + 1)) by its series.
fn log10(x: f64) -> f64 {
    let mut m = x;
    let mut e = 0;
    while m >= 2.0 {
        m /= 2.0;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = 0.0;
    let mut k = 1.0;
    // s < 1/3, so 30 terms leave under 1e-29.
    for _ in 0..30 {
        sum += term / k;
        term *= s2;
        k += 2.0;
    }
    (f64::from(e) * LN_2 + 2.0 * sum) / LN_10
}

/// `x` truncated toward zero, as C's `(int)` cast; saturated where C's would be undefined.
#[expect(
    clippy::cast_possible_truncation,
    reason = "C's cast, which the port follows"
)]
fn trunc(x: f64) -> i64 {
    x as i64
}

/// C's `round`: halves away from zero.
fn round(x: f64) -> i64 {
    let t = trunc(x);
    #[expect(clippy::cast_precision_loss, reason = "the fraction of x, exact")]
    let fraction = x - t as f64;
    if fraction >= 0.5 {
        t + 1
    } else if fraction <= -0.5 {
        t - 1
    } else {
        t
    }
}

/// libvpx's `saturate_cast_double_to_int` after its `round`.
fn saturate_int(x: i64) -> i64 {
    x.clamp(i64::from(i32::MIN), i64::from(i32::MAX))
}

fn saturate_i32(x: i64) -> i32 {
    i32::try_from(x).unwrap_or(if x < 0 { i32::MIN } else { i32::MAX })
}

fn clamp_q(q: i64) -> u8 {
    u8::try_from(q.clamp(0, 255)).unwrap_or(u8::MAX)
}

fn lookup(table: &[u8; 256], index: i64) -> u8 {
    usize::try_from(index)
        .ok()
        .and_then(|i| table.get(i))
        .copied()
        .unwrap_or(0)
}

fn lookup_i32(table: &[i32; 256], q: u8) -> i32 {
    table.get(usize::from(q)).copied().unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// The table at the indices the oracle samples, and its sum weighted by index + 1. The
    /// expected values were printed by libvpx v1.17.0's own functions, copied into a C program.
    fn sampled<T: Copy + Into<i64>>(table: &[T; 256]) -> (Vec<i64>, i64) {
        let samples = [0, 5, 17, 50, 100, 150, 200, 255]
            .iter()
            .map(|&i| table[i].into())
            .collect();
        let sum = table
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as i64 + 1) * v.into())
            .sum();
        (samples, sum)
    }

    #[test]
    fn minimum_quantizer_tables_match_libvpx() {
        let expected = [
            (
                Profile::Zero,
                [
                    (vec![0, 0, 0, 2, 9, 26, 65, 163], 1_930_204),
                    (vec![0, 0, 4, 18, 40, 90, 135, 195], 3_580_600),
                    (vec![0, 2, 10, 33, 69, 124, 172, 241], 4_755_971),
                    (vec![0, 0, 2, 12, 28, 66, 109, 183], 2_956_745),
                ],
            ),
            (
                Profile::Two,
                [
                    (vec![0, 0, 0, 0, 18, 34, 69, 163], 2_087_079),
                    (vec![0, 0, 0, 25, 46, 92, 135, 195], 3_641_469),
                    (vec![0, 0, 13, 36, 71, 124, 172, 241], 4_779_225),
                    (vec![0, 0, 0, 16, 35, 70, 110, 183], 3_053_606),
                ],
            ),
        ];
        for (profile, expected) in expected {
            let rc = RateControl::new(Config {
                profile,
                ..cbr(1920, 1080, 10_000_000, 60)
            })
            .unwrap();
            let mut kf_active = [0u8; 256];
            for (q, best) in (0..=255).zip(kf_active.iter_mut()) {
                *best = active_quality(
                    q,
                    KF_BOOST,
                    KF_LOW,
                    KF_HIGH,
                    &rc.kf_low_minq,
                    &rc.kf_high_minq,
                );
            }
            let tables = [&rc.kf_low_minq, &rc.kf_high_minq, &rc.rtc_minq, &kf_active];
            assert_eq!(tables.map(sampled), expected, "{profile:?}");
        }
    }

    #[test]
    fn bits_per_macroblock_match_libvpx() {
        for (profile, key, factor, samples, sum) in [
            (
                Profile::Zero,
                true,
                1.0,
                [2700659, 900659, 450659, 190132, 97087, 43012, 17560, 6567],
                1_700_275_899,
            ),
            (
                Profile::Zero,
                false,
                1.0,
                [1800439, 600439, 300439, 126755, 64725, 28674, 11707, 4378],
                1_133_510_906,
            ),
            (
                Profile::Zero,
                false,
                0.37,
                [666162, 222162, 111162, 46899, 23948, 10609, 4331, 1619],
                419_388_896,
            ),
            (
                Profile::Zero,
                true,
                7.5,
                [
                    20254942, 6754942, 3379943, 1425996, 728158, 322590, 131704, 49254,
                ],
                12_752_173_314,
            ),
            (
                Profile::Two,
                true,
                1.0,
                [10800656, 2400658, 732862, 212423, 98618, 43095, 17567, 6567],
                1_942_117_345,
            ),
            (
                Profile::Two,
                false,
                0.37,
                [2664161, 592162, 180772, 52397, 24325, 10630, 4333, 1619],
                479_042_386,
            ),
        ] {
            assert_eq!(
                sampled(&table(key, factor, profile)),
                (samples.to_vec(), sum),
                "{profile:?} {key} {factor}"
            );
        }
        let mut estimate = [0i64; 256];
        for (q, bits) in (0..=255).zip(estimate.iter_mut()) {
            *bits = estimate_bits(false, q, 8160, 1.0);
        }
        assert_eq!(
            sampled(&estimate),
            (
                vec![
                    28694496, 9569496, 4788246, 2020157, 1031554, 456991, 186580, 69774
                ],
                18_065_313_803
            )
        );
        assert_eq!(macroblocks(1920, 1080), 8160);
    }

    #[test]
    fn small_format_key_delta_matches_libvpx() {
        for (profile, samples, sum) in [
            (
                Profile::Zero,
                [0, -3, -6, -14, -23, -16, -15, -13],
                -522_175,
            ),
            (Profile::Two, [0, -1, -3, -11, -21, -16, -15, -13], -504_711),
        ] {
            let mut delta = [0i32; 256];
            for (q, d) in (0..=255).zip(delta.iter_mut()) {
                let value = q_value(q, profile);
                *d = compute_qdelta(1, 255, value, value * 0.75, profile);
            }
            assert_eq!(sampled(&delta), (samples.to_vec(), sum), "{profile:?}");
        }
    }

    #[test]
    fn damping_matches_libvpx() {
        // fabs(log10(0.01 * n)) from the oracle, n = 11, 18, 25 and 991, 998.
        let expected = [
            (11, 0.958_607_314_841_775),
            (18, 0.744_727_494_896_694),
            (25, 0.602_059_991_327_962_4),
            (991, 0.996_073_654_485_275_3),
            (998, 0.999_130_541_287_371_1),
        ];
        for (n, value) in expected {
            assert!((log_ratio(n) - value).abs() < 1e-14, "{n}");
        }
        assert!((log_ratio(100)).abs() < 1e-15);
        for n in [-5, 0, 10, 1000, 5000] {
            assert!((log_ratio(n) - 1.0).abs() < 1e-15, "{n}");
        }
    }

    fn cbr(width: u32, height: u32, bitrate: u64, fps: u32) -> Config {
        let frame = bitrate / u64::from(fps);
        Config {
            mode: Mode::Cbr { bitrate },
            width,
            height,
            profile: Profile::Zero,
            frame_rate: (fps, 1),
            ticks_per_second: 0,
            vbv: frame,
            vbv_initial: frame,
            q_range: (1, 255),
            screen: true,
            hdr: false,
            cap: u64::from(width) * u64::from(height) * 3 / 2 * 3 / 4,
        }
    }

    /// An encoder whose frames cost `scale` times libvpx's model at q, over the macroblocks
    /// coded, with a deterministic wobble of up to a quarter either way.
    struct Synthetic {
        scale: f64,
        state: u64,
    }

    impl Synthetic {
        /// A factor of 0.75 to 1.25.
        fn wobble(&mut self) -> f64 {
            self.state = self
                .state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            0.75 + 0.5 * ((self.state >> 33) as f64 / (1u64 << 31) as f64)
        }

        fn bytes(&mut self, key: bool, q: u8, mbs: u32) -> u64 {
            let bits = estimate_bits(key, q, mbs, 1.0) as f64 * self.scale * self.wobble();
            u64::try_from(trunc(bits / 8.0)).unwrap() + 20
        }
    }

    /// Runs `frames` frames of `coded` macroblocks each (all of them when `None`) at `timestamp`,
    /// the first a key frame, locking each before the next; returns the bits sent and every
    /// frame's quantizer.
    fn run(
        rc: &mut RateControl,
        encoder: &mut Synthetic,
        frames: usize,
        coded: impl Fn(usize) -> Option<u32>,
        timestamp: impl Fn(usize) -> u64,
    ) -> (u64, Vec<u8>) {
        let mut total = 0;
        let mut qs = Vec::new();
        for i in 0..frames {
            let key = i == 0;
            let plan = rc.plan(key, timestamp(i));
            let level = rc.buffer_level() + plan.target;
            // The VBV bound: never a target over what the buffer held after the fill.
            assert!(plan.target <= level.max(FRAME_OVERHEAD_BITS), "frame {i}");
            let mbs = if key {
                rc.mbs()
            } else {
                coded(i).unwrap_or(rc.mbs())
            };
            let q = pick_q(&plan.pick, mbs);
            let bytes = if mbs == 0 {
                131
            } else {
                encoder.bytes(key, q, mbs)
            };
            rc.update(&Coded {
                key,
                q,
                effective_mbs: mbs << 8,
                parts: None,
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
            total += bytes * 8;
            qs.push(q);
        }
        (total, qs)
    }

    #[test]
    fn a_closed_loop_holds_its_bitrate() {
        let formats = [
            (1920, 1080, 60, Profile::Zero),
            (1280, 720, 30, Profile::Zero),
            (1920, 1080, 60, Profile::Two),
        ];
        let mut held = 0;
        for (width, height, fps, profile) in formats {
            for bitrate in [2_000_000u64, 10_000_000, 50_000_000, 100_000_000] {
                for vbv_frames in [1, 60] {
                    for scale in [0.5, 2.0, 6.0] {
                        let mut config = cbr(width, height, bitrate, fps);
                        config.profile = profile;
                        config.vbv *= vbv_frames;
                        config.vbv_initial = config.vbv;
                        let mut rc = RateControl::new(config).unwrap();
                        let mut encoder = Synthetic { scale, state: 7 };
                        // Settle for ten seconds, then measure twenty. The first key frame, at a
                        // correction factor not yet learned, can overdraw a two-second VBV, and
                        // libvpx then spends a quarter under its share until the buffer is back
                        // at its optimal level: eight seconds at six times its model's bits.
                        let frames = fps as usize;
                        run(&mut rc, &mut encoder, 10 * frames, |_| None, |_| 0);
                        let (bits, qs) = run(&mut rc, &mut encoder, 20 * frames, |_| None, |_| 0);
                        // Rates the encoder cannot come down to: frames at q 255 cost more than
                        // a frame's share, and q stays there.
                        let floor = estimate_bits(false, 255, rc.mbs(), 1.0) as f64 * scale;
                        let share = (bitrate / u64::from(fps)) as f64;
                        if floor > share {
                            let mean =
                                qs.iter().map(|&q| f64::from(q)).sum::<f64>() / qs.len() as f64;
                            assert!(mean > 250.0, "{width}x{height} {bitrate} {scale}: {mean}");
                            continue;
                        }
                        // Or up to: frames at q 1 cost little more than a frame's share.
                        let ceiling = estimate_bits(false, 1, rc.mbs(), 1.0) as f64 * scale;
                        if floor > 0.6 * share || ceiling < 1.4 * share {
                            continue;
                        }
                        let rate = bits as f64 / 20.0;
                        let what = std::format!(
                            "{width}x{height}@{fps} {profile:?} {bitrate} bps, vbv \
                             {vbv_frames}, scale {scale}: {rate:.0} bps"
                        );
                        if vbv_frames == 1 {
                            // A one-frame VBV aims its P frames near 3/4 of the share, at
                            // libvpx's optimal level, and spends 77-91% of its bitrate here.
                            let spent = rate / bitrate as f64;
                            assert!((0.72..0.95).contains(&spent), "{what}");
                        } else {
                            let error = (rate - bitrate as f64).abs() / bitrate as f64;
                            assert!(error < 0.1, "{what}");
                        }
                        held += 1;
                    }
                }
            }
        }
        assert!(held >= 36, "{held}");
    }

    #[test]
    fn a_closed_loop_holds_its_bitrate_below_its_frame_rate() {
        // An encoder slower than the frame rate configured: the timestamps give each frame a
        // larger share, and the buffer's optimal level must leave room for that share's fill, or
        // the fill overflows the buffer every frame and the stream runs under its bitrate: by a
        // fifth at 1.5 frames a second against a one-second VBV.
        let ticks = 1_000_000;
        for step in [ticks / 2, ticks * 2 / 3] {
            let mut config = cbr(1920, 1080, 10_000_000, 60);
            config.ticks_per_second = ticks;
            config.vbv = 10_000_000;
            config.vbv_initial = config.vbv;
            let mut rc = RateControl::new(config).unwrap();
            let mut encoder = Synthetic {
                scale: 2.0,
                state: 5,
            };
            run(&mut rc, &mut encoder, 30, |_| None, |i| i as u64 * step);
            let (bits, _) = run(
                &mut rc,
                &mut encoder,
                60,
                |_| None,
                |i| (30 + i as u64) * step,
            );
            let rate = bits as f64 / (60 * step) as f64 * ticks as f64;
            let error = (rate - 10_000_000.0).abs() / 10_000_000.0;
            assert!(error < 0.1, "a frame every {step} us: {rate:.0} bps");
        }
    }

    #[test]
    fn a_one_frame_vbv_aims_its_p_frames_below_its_share() {
        // libvpx's optimal level, 5/6 of the buffer: after a P frame of 0.6 of the share or more
        // the next aims at no more than 3/4 of it, whichever side of the share the frame fell;
        // after a small one, higher. At a level of 0 the target went to the whole buffer after
        // any frame under the share.
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        // The share libvpx rounds, and 3/4 of it as pframe_target takes it.
        let share = (4_000_000 + 30) / 60;
        let aim = share - share / 4;
        let mut last: Option<f64> = None;
        for part in [1.0, 1.0, 0.8, 1.2, 0.6, 0.9, 1.1, 0.7, 0.25, 1.0] {
            let key = last.is_none();
            let plan = rc.plan(key, 0);
            match last {
                Some(part) if part >= 0.6 => {
                    assert!(plan.target <= aim, "after {part}: {}", plan.target);
                }
                Some(part) => assert!(
                    plan.target > aim && plan.target <= share,
                    "after {part}: {}",
                    plan.target
                ),
                None => {}
            }
            let bytes = u64::try_from(trunc(part * share as f64 / 8.0)).unwrap();
            rc.update(&Coded {
                key,
                q: pick_q(&plan.pick, rc.mbs()),
                effective_mbs: rc.mbs() << 8,
                parts: None,
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
            last = (!key).then_some(part).or(Some(1.0));
        }
    }

    #[test]
    fn a_slide_change_after_a_still_screen_is_priced_by_its_area() {
        // A still screen codes nothing; one priced by the area it codes keeps its correction
        // factor, while one priced by the whole frame learns 131 bytes for a frame of 8160
        // macroblocks and codes the change far over target.
        let overshoot = |whole_frame: bool| {
            let mut config = cbr(1920, 1080, 10_000_000, 60);
            config.vbv *= 60;
            config.vbv_initial = config.vbv;
            let mut rc = RateControl::new(config).unwrap();
            let mut encoder = Synthetic {
                scale: 2.0,
                state: 3,
            };
            run(&mut rc, &mut encoder, 120, |_| None, |_| 0);
            for _ in 0..120 {
                let plan = rc.plan(false, 0);
                let mbs = if whole_frame { rc.mbs() } else { 0 };
                let q = pick_q(&plan.pick, mbs);
                rc.update(&Coded {
                    key: false,
                    q,
                    effective_mbs: mbs << 8,
                    parts: None,
                    coded_bytes: 131,
                    sent_bytes: 131,
                    target: plan.target,
                });
            }
            let plan = rc.plan(false, 0);
            let q = pick_q(&plan.pick, rc.mbs());
            let bits = encoder.bytes(false, q, rc.mbs()) * 8;
            bits as f64 / plan.target as f64
        };
        let by_area = overshoot(false);
        let by_frame = overshoot(true);
        assert!(by_area < 2.5, "priced by area: {by_area:.1}x the target");
        assert!(
            by_frame > 10.0,
            "priced by the frame: {by_frame:.1}x the target"
        );
    }

    #[test]
    fn the_frame_rate_follows_timestamps_as_libvpx_does() {
        let ticks = 10_000_000;
        let mut config = cbr(640, 360, 3_000_000, 30);
        config.ticks_per_second = ticks;
        let mut rc = RateControl::new(config).unwrap();
        let mut t = 0;
        let frame = |rc: &mut RateControl, t: u64| {
            let plan = rc.plan(false, t);
            rc.update(&Coded {
                key: false,
                q: 100,
                effective_mbs: rc.mbs() << 8,
                parts: None,
                coded_bytes: 1000,
                sent_bytes: 1000,
                target: plan.target,
            });
        };
        frame(&mut rc, t);
        assert!((rc.frame_rate() - 30.0).abs() < 1e-9);
        // The first interval is taken at once: 60 frames a second.
        for _ in 0..10 {
            t += ticks / 60;
            frame(&mut rc, t);
        }
        assert!((rc.frame_rate() - 60.0).abs() < 0.01, "{}", rc.frame_rate());
        assert_eq!(rc.avg_frame_bandwidth, 50_000);
        // Halved: a step to the rate of that duration.
        t += ticks / 30;
        frame(&mut rc, t);
        let rate = ticks as f64 / (ticks / 30) as f64;
        assert!((rc.frame_rate() - rate).abs() < 1e-9, "{}", rc.frame_rate());
        // Within a tenth: averaged over the last second, by libvpx's arithmetic.
        let before = rc.frame_rate();
        let jitter = ticks / 30 + ticks / 30 / 20;
        t += jitter;
        frame(&mut rc, t);
        let interval = (ticks as f64).min(t as f64);
        let mut duration = ticks as f64 / before;
        duration *= interval - duration + jitter as f64;
        duration /= interval;
        assert!((rc.frame_rate() - ticks as f64 / duration).abs() < 1e-9);
        // A timestamp that does not move on changes nothing.
        let held = rc.frame_rate();
        frame(&mut rc, t);
        frame(&mut rc, t - 5);
        assert!((rc.frame_rate() - held).abs() < 1e-12);
    }

    #[test]
    fn timestamps_without_ticks_leave_the_rate() {
        let mut rc = RateControl::new(cbr(640, 360, 3_000_000, 30)).unwrap();
        for t in [0, 1, 1000, 7, 5_000_000] {
            rc.plan(false, t);
        }
        assert!((rc.frame_rate() - 30.0).abs() < 1e-12);
        assert_eq!(rc.avg_frame_bandwidth, 100_000);
    }

    #[test]
    fn the_pick_regulates_as_libvpx_and_respects_the_cap() {
        let mut bits_per_mb = [0; 256];
        for (q, bits) in (0..=255u8).zip(bits_per_mb.iter_mut()) {
            *bits = 100_000 - 300 * i32::from(q);
        }
        let mut pick = Pick {
            bits_per_mb,
            refinement_scale: 1 << 16,
            target: 0,
            choice: Choice::Regulate {
                best: 10,
                worst: 200,
                window: None,
                range: (1, 255),
                beyond_worst: false,
            },
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        // 1000 macroblocks. libvpx takes the first q whose bits per macroblock meet the target,
        // or the one before it when that one misses by less: 69_900 a macroblock is met first at
        // q 101 (69_700) and missed by 100 at q 100; 69_750 by 50 at q 101 and 250 at q 100.
        pick.target = 136_524;
        assert_eq!((pick.target << 9) / 1000, 69_900);
        assert_eq!(pick_q(&pick, 1000), 100);
        pick.target = 136_231;
        assert_eq!((pick.target << 9) / 1000, 69_750);
        assert_eq!(pick_q(&pick, 1000), 101);
        // Nothing meets a tiny target: the worst.
        pick.target = 1;
        assert_eq!(pick_q(&pick, 1000), 200);
        // Everything meets a huge one: the best.
        pick.target = 1 << 40;
        assert_eq!(pick_q(&pick, 1000), 10);
        // The window keeps q between the last two, or halfway past after an overshoot.
        pick.target = 1;
        pick.choice = Choice::Regulate {
            best: 10,
            worst: 200,
            window: Some(Window {
                low: 50,
                high: 60,
                overshot: false,
            }),
            range: (1, 255),
            beyond_worst: false,
        };
        assert_eq!(pick_q(&pick, 1000), 60);
        if let Choice::Regulate { window, .. } = &mut pick.choice {
            *window = Some(Window {
                low: 50,
                high: 60,
                overshot: true,
            });
        }
        assert_eq!(pick_q(&pick, 1000), 130);
        // The cap: the predicted size within half of it, or q 255.
        pick.target = 1 << 40;
        pick.choice = Choice::Fixed(10);
        pick.cap = 2 * ((i64::from(bits_per_mb[150]) * 1000) >> 9);
        assert_eq!(pick_q(&pick, 1000), 150);
        pick.cap = 0;
        assert_eq!(pick_q(&pick, 1000), 255);
        // Nothing coded: the worst, which no cap moves.
        pick.choice = Choice::Regulate {
            best: 10,
            worst: 200,
            window: None,
            range: (1, 255),
            beyond_worst: false,
        };
        pick.cap = 1000;
        assert_eq!(pick_q(&pick, 0), 200);
    }

    fn superblock(change: Change, last_q: u8, bits: u32, from_q: u8) -> Superblock {
        Superblock {
            change,
            last_q,
            mbs: 16,
            cells: 64,
            history: History { bits, from_q },
            sse: [0; 3],
        }
    }

    #[test]
    fn refinement_is_priced_from_the_last_coding() {
        let bits = table(false, 1.0, Profile::Zero);
        let at = |q: u8| i64::from(bits[usize::from(q)]);
        let pick = Pick {
            bits_per_mb: bits,
            refinement_scale: 1 << 16,
            target: 0,
            choice: Choice::Fixed(100),
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        let price = |sb: &Superblock, q: u8| i64::from(refinement_bits(&pick, sb, q));
        // After fresh content, the step's bits over the bits at the last quantizer; after a
        // refinement, over that step's: both of the bits less 5 a macroblock.
        let fresh = superblock(Change::Settled, 200, 4080, 0);
        assert_eq!(price(&fresh, 150), 4000 * (at(150) - at(200)) / at(200));
        let refined = superblock(Change::Settled, 150, 1080, 200);
        assert_eq!(
            price(&refined, 100),
            1000 * (at(100) - at(150)) / (at(150) - at(200))
        );
        // Settling at its own quantizer: an eighth.
        assert_eq!(price(&refined, 150), 1000 / 8);
        // A history from a finer quantizer, one that does not fit: its step counts as half a
        // fresh coding's, as a small one does (D97).
        let odd = superblock(Change::Settled, 150, 1080, 100);
        assert_eq!(price(&odd, 100), 1000 * (at(100) - at(150)) / (at(150) / 2));
        // No bits beyond the re-coding: nothing.
        assert_eq!(price(&superblock(Change::Settled, 200, 50, 0), 100), 0);
        // At most MAX_SUPERBLOCK_BITS, before and after the factor; then the re-coding.
        let huge = superblock(Change::Settled, 255, History::MAX_BITS, 0);
        assert_eq!(price(&huge, 1), i64::from(MAX_SUPERBLOCK_BITS));
        assert_eq!(refinement_cost(&pick, &huge, 1), MAX_SUPERBLOCK_BITS + 80);
        let half = Pick {
            refinement_scale: 1 << 15,
            ..pick
        };
        assert_eq!(
            i64::from(refinement_cost(&half, &fresh, 150)),
            price(&fresh, 150) / 2 + 80
        );
    }

    #[test]
    fn a_frame_with_few_changes_refines_as_a_still_one() {
        // A blinking cursor's superblock changed among settled ones last coded at 200: 16 of 1616
        // macroblocks, too few to regulate (D169). The frame takes the quantizer a frame with
        // nothing changed takes, not the bounds' 40 to 46, and the change's prediction at it
        // comes off refinement's budget first.
        let bits = table(false, 1.0, Profile::Zero);
        let at = |q: u8| i64::from(bits[usize::from(q)]);
        let mut pick = Pick {
            bits_per_mb: bits,
            refinement_scale: 1 << 16,
            target: 1 << 30,
            choice: Choice::Regulate {
                best: 40,
                worst: 46,
                window: None,
                range: (1, 255),
                beyond_worst: false,
            },
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        assert!(few_changed(16, 1616) && !few_changed(16, 1600) && !few_changed(0, 1616));
        let mut superblocks = vec![superblock(Change::Settled, 200, 4080, 0); 101];
        superblocks[50] = superblock(Change::Changed, 200, 0, 0);
        let mut coded = vec![false; 101];
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        let q = refinement_q(&pick, 200, 1);
        assert_eq!(picked.q, q);
        assert_eq!(picked.changed_mbs, 16);
        assert!(coded.iter().all(|&c| c));
        // A target for the change and all 100 refinements codes them all; a bit short, and the
        // last refinement in raster order stays.
        let cost = i64::from(refinement_cost(&pick, &superblocks[0], q));
        let target = (100 * cost * 512 + at(q) * 16 + 511) / 512;
        pick.target = target;
        pick_frame(&pick, &superblocks, 0, &mut coded);
        assert!(coded.iter().all(|&c| c));
        pick.target = target - 1;
        pick_frame(&pick, &superblocks, 0, &mut coded);
        assert!(!coded[100] && coded[..100].iter().all(|&c| c));
        // A room the change does not fit at that quantizer: it rises until it does, and nothing
        // is refined. No room at all: the range's high end.
        pick.target = (at(230) * 16 + 511) / 512;
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(picked.q, 230);
        assert_eq!(picked.refined, 0);
        assert!(coded.iter().enumerate().all(|(i, &c)| c == (i == 50)));
        pick.target = 0;
        assert_eq!(pick_frame(&pick, &superblocks, 0, &mut coded).q, 255);
        // The same superblock in 1600 macroblocks is 1%: regulated within the bounds.
        pick.target = 1 << 30;
        let mut coded = vec![false; 100];
        let picked = pick_frame(&pick, &superblocks[1..], 0, &mut coded);
        assert!((40..=46).contains(&picked.q), "{picked:?}");
    }

    #[test]
    fn a_frame_with_few_changes_leaves_the_rate_state() {
        // Planned as a frame with nothing changed, a P frame with few changed macroblocks moves
        // neither the P-frame factor nor the quantizers' record, as one with none would not
        // (D169): a blinking cursor coded at the floor would drag the average, and the active
        // worst with it, down to the floor.
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        let plan = rc.plan(true, 0);
        rc.update(&Coded {
            key: true,
            q: 100,
            effective_mbs: rc.mbs() << 8,
            parts: None,
            coded_bytes: 50_000,
            sent_bytes: 50_000,
            target: plan.target,
        });
        let p_frame = |rc: &mut RateControl, q: u8, changed_mbs: u32, changed_bits: u64| {
            let plan = rc.plan(false, 0);
            let bytes = changed_bits.div_ceil(8);
            rc.update(&Coded {
                key: false,
                q,
                effective_mbs: changed_mbs << 8,
                parts: Some(Parts {
                    changed_bits,
                    refined_bits: 0,
                    refinement_bits: 0,
                    recoded_mbs: 0,
                    model_bits: 0,
                }),
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
        };
        p_frame(&mut rc, 120, 4000, 200_000);
        assert!(rc.last_fresh);
        let state = |rc: &RateControl| {
            (
                rc.factor(false),
                rc.q_1,
                rc.q_2,
                rc.rc_1,
                rc.rc_2,
                rc.avg_q.get(false),
            )
        };
        let before = state(&rc);
        // A cursor's superblock at the floor, far under its prediction: nothing moves.
        p_frame(&mut rc, 40, 16, 300);
        assert_eq!(state(&rc), before);
        assert!(!rc.last_fresh);
        // 82 of the frame's 8160 macroblocks are 1%: fresh content, and the record moves.
        assert_eq!(rc.mbs(), 8160);
        p_frame(&mut rc, 40, 82, 300);
        assert!(rc.last_fresh);
        assert_eq!(rc.q_1, 40);
        assert!(rc.factor(false) < before.0);
    }

    #[test]
    fn refinement_goes_coarsest_first_within_the_budget() {
        let bits = table(false, 1.0, Profile::Zero);
        let at = |q: u8| i64::from(bits[usize::from(q)]);
        let regulate = |q: u8| Choice::Regulate {
            best: q,
            worst: q,
            window: None,
            range: (1, 255),
            beyond_worst: false,
        };
        let mut pick = Pick {
            bits_per_mb: bits,
            refinement_scale: 1 << 16,
            target: 0,
            choice: regulate(100),
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        let superblocks = [
            superblock(Change::Changed, 30, 0, 0),
            superblock(Change::Settled, 200, 4080, 0),
            superblock(Change::Unsettled, 200, 8080, 0),
            superblock(Change::Settled, 150, 3080, 200),
            superblock(Change::Unsettled, 100, 6080, 0),
            superblock(Change::Settled, 100, 6080, 0),
            superblock(Change::Unsettled, 50, 6080, 0),
        ];
        // Each one's price at q, derived here: its bits less 5 a macroblock, times the step
        // ratio, or an eighth to settle; then 80 bits of re-coding.
        let fresh = |net: i64, q: u8, last: u8| net * (at(q) - at(last)) / at(last);
        let step = |q: u8| {
            [
                fresh(4000, q, 200),
                fresh(8000, q, 200),
                3000 * (at(q) - at(150)) / (at(150) - at(200)),
                6000 / 8,
            ]
        };
        let cost = |q: u8| step(q).map(|bits| bits + 80);
        let mut coded = [false; 7];
        // q 100 for the changed superblock; what it leaves pays for both at 200 and half the one
        // at 150, which the frame does not take: whole superblocks, in order.
        let c = cost(100);
        let room = at(100) * 16 + (c[0] + c[1] + c[2] / 2) * 512;
        pick.target = (room + 511) / 512;
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(picked.q, 100);
        assert_eq!(coded, [true, true, true, false, false, false, false]);
        assert_eq!(picked.changed_mbs, 16);
        assert_eq!(picked.refined, 2);
        // Everything but the one at 50 is above the floor, q 1, or coded.
        assert_eq!(picked.pending, 7);
        // The refinement as the update prices it again: its bits before the factor, and the
        // macroblocks it re-codes.
        let s = step(100);
        assert_eq!(i64::from(picked.refinement_bits), s[0] + s[1]);
        assert_eq!(picked.recoded_mbs, 32);
        // With room for all, the unsettled one at the frame's quantizer comes last, an eighth of
        // its bits and the re-coding; the settled one there and the one coded finer stay static.
        let room = at(100) * 16 + c.iter().sum::<i64>() * 512;
        pick.target = (room + 511) / 512;
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(coded, [true, true, true, true, true, false, false]);
        assert_eq!(picked.refined, 4);
        assert_eq!(picked.recoded_mbs, 64);
        assert_eq!(i64::from(picked.refinement_bits), s.iter().sum::<i64>());
        // A bit short of that, and the last one stays.
        pick.target = (room - 512) / 512;
        pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(coded, [true, true, true, true, false, false, false]);
        // Nothing left over: nothing refined.
        pick.target = 1;
        pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(coded, [true, false, false, false, false, false, false]);
        // Nothing changed: the frame refines at the quantizer with twice the bits per macroblock
        // of the coarsest superblock left, whatever the rate control's bounds.
        let unchanged = &superblocks[1..];
        let mut coded = [false; 6];
        pick.target = 1 << 30;
        pick.choice = regulate(250);
        let picked = pick_frame(&pick, unchanged, 0, &mut coded);
        let q = refinement_q(&pick, 200, 1);
        assert!(at(q) >= 2 * at(200) && at(q + 1) < 2 * at(200));
        assert_eq!(picked.q, q);
        assert_eq!(picked.changed_mbs, 0);
        // Only those coarser than the pass: the one at 150 is finer than it already.
        assert!(q > 150);
        assert_eq!(coded, [true, true, false, false, false, false]);
        // At twice the refinement factor, a budget for both at once pays for the first alone.
        let both = cost(q)[0] + cost(q)[1];
        pick.target = both;
        pick_frame(&pick, unchanged, 0, &mut coded);
        assert_eq!(coded, [true, true, false, false, false, false]);
        let doubled = Pick {
            refinement_scale: 2 << 16,
            ..pick
        };
        pick_frame(&doubled, unchanged, 0, &mut coded);
        assert_eq!(coded, [true, false, false, false, false, false]);
        // A target too small for the first of them at that step: the finest step it pays for,
        // and that one superblock.
        let first = |q: u8| fresh(4000, q, 200) + 80;
        let half = q + (200 - q) / 2;
        pick.target = first(half);
        let picked = pick_frame(&pick, unchanged, 0, &mut coded);
        assert!(picked.q > q && picked.q < 200, "{picked:?}");
        assert!(
            first(picked.q) <= pick.target && first(picked.q - 1) > pick.target,
            "{picked:?}"
        );
        assert_eq!(coded, [true, false, false, false, false, false]);
        assert_eq!(
            i64::from(picked.refinement_bits),
            fresh(4000, picked.q, 200)
        );
        assert_eq!(picked.recoded_mbs, 16);
        // The superblock it would refine first is the coarsest's first, not the first unchanged
        // one: one coded finer ahead of it, which the frame cannot refine, changes nothing.
        let finer_first = [
            superblocks[3],
            superblocks[1],
            superblocks[2],
            superblocks[4],
        ];
        let mut coded_4 = [false; 4];
        assert_eq!(pick_frame(&pick, &finer_first, 0, &mut coded_4).q, picked.q);
        assert_eq!(coded_4, [false, true, false, false]);
        // Down to the session's minimum, and no further.
        pick.target = 1 << 30;
        if let Choice::Regulate { range, .. } = &mut pick.choice {
            *range = (180, 255);
        }
        assert_eq!(pick_frame(&pick, unchanged, 0, &mut coded).q, 180);
        assert_eq!(coded, [true, true, false, false, false, false]);
        // At a constant quantizer the frame codes all it may refine, settle or code afresh.
        pick.choice = Choice::Fixed(100);
        let mut coded = [false; 7];
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(picked.q, 100);
        assert_eq!(coded, [true, true, true, true, true, false, false]);
        // Nothing to code at all: the worst quantizer, nothing pending once it is all at the
        // floor and settled.
        let done = [
            superblock(Change::Settled, 1, 0, 0),
            superblock(Change::Settled, 1, 0, 0),
        ];
        let mut coded = [true; 2];
        pick.choice = regulate(250);
        let picked = pick_frame(&pick, &done, 0, &mut coded);
        assert_eq!((picked.q, picked.pending, coded), (250, 0, [false, false]));
    }

    #[test]
    fn waiting_refinement_takes_its_demand_from_changed_content() {
        // Two changed superblocks while unchanged ones wait above the floor (D97): the changed
        // macroblocks take their quantizer from the target less refinement's demand at it, every
        // superblock the frame may refine at its price, at most three quarters of the target;
        // twice, from the quantizer the whole target gives. Refinement spends what is left.
        let bits = table(false, 1.0, Profile::Zero);
        let at = |q: u8| i64::from(bits[usize::from(q)]);
        let mut pick = Pick {
            bits_per_mb: bits,
            refinement_scale: 1 << 16,
            target: 32 * at(100) / 512,
            choice: Choice::Regulate {
                best: 1,
                worst: 255,
                window: None,
                range: (1, 255),
                beyond_worst: false,
            },
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        let changed = superblock(Change::Changed, 30, 0, 0);
        let at_floor = superblock(Change::Settled, 1, 4080, 0);
        let frame = |waiting: &Superblock, n: usize| {
            let mut sbs = vec![changed, at_floor, changed];
            sbs.extend(std::iter::repeat_n(*waiting, n));
            sbs
        };
        // The rule, derived here for `n` waiting superblocks of one price, and the superblocks
        // what the changed macroblocks leave pays for.
        let expected = |pick: &Pick, waiting: &Superblock, n: i64| {
            let most = pick.target * 3 / 4;
            let mut q = pick_q(pick, 32);
            for _ in 0..2 {
                let one = i64::from(refinement_cost(pick, waiting, q));
                let demand = if waiting.last_q > q { n * one } else { 0 };
                let rest = Pick {
                    target: pick.target - demand.min(most),
                    ..*pick
                };
                q = pick_q(&rest, 32);
            }
            let left = (pick.target * 512 - at(q) * 32).max(0) >> 9;
            let one = i64::from(refinement_cost(pick, waiting, q));
            (
                q,
                if waiting.last_q > q {
                    n.min(left / one)
                } else {
                    0
                },
            )
        };
        let alone = pick_q(&pick, 32);
        let most = pick.target * 3 / 4;
        let at_most = pick_q(
            &Pick {
                target: pick.target - most,
                ..pick
            },
            32,
        );

        // A demand below three quarters of the target, then one above it: the changed
        // macroblocks give up the demand, then three quarters; refinement takes what that left.
        for (history, n, capped) in [(1080, 2, false), (280, 6, false), (580, 4, true)] {
            let waiting = superblock(Change::Settled, 230, history, 0);
            let sbs = frame(&waiting, n);
            let mut coded = vec![false; sbs.len()];
            let picked = pick_frame(&pick, &sbs, 0, &mut coded);
            let (q, refined) = expected(&pick, &waiting, n as i64);
            assert_eq!(
                (picked.q, i64::from(picked.refined)),
                (q, refined),
                "{history} {picked:?}"
            );
            assert!(picked.q > alone && refined > 0, "{history} {picked:?}");
            assert_eq!(picked.q == at_most, capped, "{history} {picked:?}");
            assert_eq!(picked.changed_mbs, 32);
            assert!(coded[0] && !coded[1] && coded[2]);
        }

        // Nothing waiting above the floor: the whole target, as before; also where superblocks
        // would settle at the floor, the frame's quantizer.
        let none = [changed, at_floor, changed];
        assert_eq!(pick_frame(&pick, &none, 0, &mut [false; 3]).q, alone);
        let settling = superblock(Change::Unsettled, alone, 40_080, 0);
        let floored = Pick {
            choice: Choice::Regulate {
                best: 1,
                worst: 255,
                window: None,
                range: (alone, 255),
                beyond_worst: false,
            },
            ..pick
        };
        let one = i64::from(refinement_cost(&floored, &settling, alone));
        let moved = Pick {
            target: floored.target - one.min(most),
            ..floored
        };
        assert!(
            pick_q(&moved, 32) > alone,
            "the settling would move the quantizer"
        );
        let sbs = [changed, settling, changed];
        assert_eq!(pick_frame(&floored, &sbs, 0, &mut [false; 3]).q, alone);

        // No target to take from: nothing changes either.
        pick.target = 0;
        let sbs = frame(&superblock(Change::Settled, 230, 1080, 0), 1);
        assert_eq!(
            pick_frame(&pick, &sbs, 0, &mut vec![false; sbs.len()]).q,
            pick_q(&pick, 32)
        );
    }

    #[test]
    fn a_refinement_by_a_small_step_prices_from_half_a_fresh_coding() {
        // A history from a refinement of a few indices (255 -> 253) would price the next step
        // over that one, at many times its bits; its step counts as at least half a fresh
        // coding's (D97), so it prices at twice a fresh history of the same bits.
        let bits = table(false, 1.0, Profile::Zero);
        let at = |q: u8| i64::from(bits[usize::from(q)]);
        let pick = Pick {
            bits_per_mb: bits,
            refinement_scale: 1 << 16,
            target: 0,
            choice: Choice::Fixed(100),
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        let price = |sb: &Superblock, q: u8| i64::from(refinement_bits(&pick, sb, q));
        let small = superblock(Change::Settled, 253, 1080, 255);
        assert!(1000 * (at(159) - at(253)) / (at(253) - at(255)) > 10 * price(&small, 159));
        assert_eq!(
            price(&small, 159),
            1000 * (at(159) - at(253)) / (at(253) / 2)
        );
        let fresh = superblock(Change::Settled, 253, 1080, 0);
        assert!((price(&small, 159) - 2 * price(&fresh, 159)).abs() <= 1);
        // A step of half a fresh coding's or more keeps its own.
        let wide = superblock(Change::Settled, 100, 1080, 200);
        assert!(at(100) - at(200) >= at(100) / 2);
        assert_eq!(
            price(&wide, 50),
            1000 * (at(50) - at(100)) / (at(100) - at(200))
        );
    }

    #[test]
    fn a_still_screen_refines_within_its_bitrate() {
        // A coarse key frame under a one-frame VBV, then a still 1080p screen: superblocks are
        // refined coarsest first as each frame's share pays for them, and a frame that only
        // refines leaves the quantizer averages, which would otherwise stall the descent (D45).
        // The encoder's refinement costs half the model's bits, wobbling, and every coded
        // superblock its mode information.
        let mut rc = RateControl::new(cbr(1920, 1080, 10_000_000, 60)).unwrap();
        let mut encoder = Synthetic {
            scale: 0.5,
            state: 11,
        };
        let model = table(false, 1.0, Profile::Zero);
        let mbs = rc.mbs();
        let plan = rc.plan(true, 0);
        let key_q = pick_q(&plan.pick, mbs);
        let bytes = encoder.bytes(true, key_q, mbs);
        rc.update(&Coded {
            key: true,
            q: key_q,
            effective_mbs: mbs << 8,
            parts: None,
            coded_bytes: bytes,
            sent_bytes: bytes,
            target: plan.target,
        });
        let count = 510;
        let mut last = vec![key_q; count];
        let mut history = vec![
            History {
                bits: u32::try_from(bytes * 8 / 510).unwrap(),
                from_q: 0,
            };
            count
        ];
        let mut was_coded = vec![true; count];
        let mut coded = vec![false; count];
        let share = 10_000_000 / 60 / 8;
        let mut sent = 0;
        let frames = 600;
        for _ in 0..frames {
            let plan = rc.plan(false, 0);
            let superblocks: Vec<Superblock> = (0..count)
                .map(|i| Superblock {
                    change: if was_coded[i] {
                        Change::Unsettled
                    } else {
                        Change::Settled
                    },
                    last_q: last[i],
                    mbs: 16,
                    cells: 64,
                    history: history[i],
                    sse: [0; 3],
                })
                .collect();
            let picked = pick_frame(&plan.pick, &superblocks, 0, &mut coded);
            let mut bits = 0f64;
            for i in 0..count {
                if coded[i] {
                    let from = i64::from(model[usize::from(last[i])]);
                    let to = i64::from(model[usize::from(picked.q)]);
                    let sb = (((to - from).max(0) * 16) >> 9) as f64 * 0.5 + 16.0 * 5.0;
                    bits += sb;
                    history[i] = history[i].coded(
                        false,
                        last[i],
                        picked.q,
                        u32::try_from(trunc(sb)).unwrap(),
                    );
                    last[i] = picked.q;
                }
                was_coded[i] = coded[i];
            }
            let refined = u64::try_from(trunc(bits * encoder.wobble())).unwrap();
            let bytes = refined / 8 + 20;
            sent += bytes;
            rc.update(&Coded {
                key: false,
                q: picked.q,
                effective_mbs: picked.changed_mbs << 8,
                parts: Some(Parts {
                    changed_bits: 0,
                    refined_bits: refined,
                    refinement_bits: picked.refinement_bits,
                    recoded_mbs: picked.recoded_mbs,
                    model_bits: picked.model_bits,
                }),
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
        }
        let worst = *last.iter().max().unwrap();
        assert!(key_q > 200, "the key frame at q {key_q}");
        assert!(
            worst < key_q / 4,
            "refined from q {key_q} to {worst} at most"
        );
        assert!(
            sent <= frames * share * 11 / 10,
            "{sent} bytes for {share} a frame"
        );
    }

    #[test]
    fn each_factor_learns_from_its_own_superblocks() {
        // A P frame that codes its change as predicted and refines at ten times its prediction
        // corrects the refinement factor alone, and the bits outside its parts come off the
        // targets of the frames after it (D47). A VBV of 20 frames, which a refinement of several
        // frames' size leaves above empty.
        let mut config = cbr(1920, 1080, 10_000_000, 60);
        config.vbv *= 20;
        config.vbv_initial *= 20;
        let mut rc = RateControl::new(config).unwrap();
        let plan = rc.plan(true, 0);
        rc.update(&Coded {
            key: true,
            q: 200,
            effective_mbs: rc.mbs() << 8,
            parts: None,
            coded_bytes: 10_000,
            sent_bytes: 10_000,
            target: plan.target,
        });
        let plan = rc.plan(false, 0);
        assert_eq!(plan.pick.target, plan.target);
        let (q, changed_mbs) = (150u8, 100u32);
        let projected = |factor: f64, mbs: u32| {
            (i64::from(bits_per_mb(false, q, factor, Profile::Zero)) * i64::from(mbs))
                >> (BPER_MB_NORMBITS + 8)
        };
        // A frame that only changed, coded as predicted, refines nothing.
        let fresh = Parts {
            changed_bits: u64::try_from(projected(rc.factor(false), changed_mbs << 8)).unwrap(),
            ..Parts::default()
        };
        let bytes = fresh.changed_bits.div_ceil(8);
        rc.update(&Coded {
            key: false,
            q,
            effective_mbs: changed_mbs << 8,
            parts: Some(fresh),
            coded_bytes: bytes,
            sent_bytes: bytes,
            target: plan.target,
        });
        let plan = rc.plan(false, 0);
        let (inter, refinement) = (rc.factor(false), rc.refinement_factor());
        let parts = Parts {
            changed_bits: u64::try_from(projected(inter, changed_mbs << 8)).unwrap(),
            refined_bits: 0,
            refinement_bits: 120_000,
            recoded_mbs: 50,
            model_bits: 0,
        };
        // At the factor 1 it starts from, the bits before it, and 5 a macroblock re-coded: at
        // least half the target, which the factor learns from (D271).
        assert!((refinement - 1.0).abs() < 1e-12);
        let predicted_refinement = 120_000 + 50 * 5;
        assert!(2 * predicted_refinement >= plan.target);
        let parts = Parts {
            refined_bits: u64::try_from(10 * predicted_refinement).unwrap(),
            ..parts
        };
        let bytes = (parts.changed_bits + parts.refined_bits).div_ceil(8) + 125;
        rc.update(&Coded {
            key: false,
            q,
            effective_mbs: changed_mbs << 8,
            parts: Some(parts),
            coded_bytes: bytes,
            sent_bytes: bytes,
            target: plan.target,
        });
        assert!(
            (rc.factor(false) - inter).abs() < 1e-12,
            "{}",
            rc.factor(false)
        );
        // Ten times its prediction, the factor's first correction, undamped.
        assert!(
            (rc.refinement_factor() - 10.0 * refinement).abs() < 1e-9,
            "{} from {refinement}",
            rc.refinement_factor()
        );
        let overhead = i64::try_from(bytes * 8 - parts.changed_bits - parts.refined_bits).unwrap();
        assert!((1000..1008).contains(&overhead));
        let plan = rc.plan(false, 0);
        assert_eq!(plan.pick.target, plan.target - overhead);
        // The table at the P factor, and the refinement's scale at its own.
        assert_eq!(
            plan.pick.bits_per_mb,
            table(false, rc.factor(false), Profile::Zero)
        );
        assert_eq!(plan.pick.refinement_scale, 10 << 16);
        // A frame that refines just as that factor predicts leaves it: the prediction is priced
        // again at the factor held now.
        let parts = Parts {
            changed_bits: 0,
            refined_bits: 10 * 120_000 + 50 * 5,
            refinement_bits: 120_000,
            recoded_mbs: 50,
            model_bits: 0,
        };
        let bytes = (parts.refined_bits).div_ceil(8);
        rc.update(&Coded {
            key: false,
            q,
            effective_mbs: 0,
            parts: Some(parts),
            coded_bytes: bytes,
            sent_bytes: bytes,
            target: plan.target,
        });
        assert!((rc.refinement_factor() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn the_refinement_factor_learns_only_from_what_it_prices() {
        // Superblocks re-coded at their own quantizer are priced by the re-coding term alone and
        // cost a fraction of it: such frames leave the factor as it is. A frame whose price is
        // mostly the factor's corrects it.
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        let refine = |rc: &mut RateControl, refinement_bits: u32, recoded_mbs: u32, bits: u64| {
            let plan = rc.plan(false, 0);
            let bytes = bits.div_ceil(8);
            rc.update(&Coded {
                key: false,
                q: 100,
                effective_mbs: 0,
                parts: Some(Parts {
                    changed_bits: 0,
                    refined_bits: bits,
                    refinement_bits,
                    recoded_mbs,
                    model_bits: 0,
                }),
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
        };
        let plan = rc.plan(true, 0);
        rc.update(&Coded {
            key: true,
            q: 100,
            effective_mbs: rc.mbs() << 8,
            parts: None,
            coded_bytes: 50_000,
            sent_bytes: 50_000,
            target: plan.target,
        });
        // A whole frame re-coded at its quantizer, 40,800 bits predicted, 4,500 coded; and a
        // price of the factor's under the re-coding term: both at least half the target (D271).
        for _ in 0..8 {
            refine(&mut rc, 0, 8160, 4500);
        }
        refine(&mut rc, 30_000, 8160, 70_000);
        assert!(
            (rc.refinement_factor() - 1.0).abs() < 1e-12,
            "{}",
            rc.refinement_factor()
        );
        // Twice a price mostly the factor's doubles it, its first correction undamped.
        refine(&mut rc, 40_000, 50, 2 * (40_000 + 50 * 5));
        assert!(
            (rc.refinement_factor() - 2.0).abs() < 1e-9,
            "{}",
            rc.refinement_factor()
        );
    }

    #[test]
    fn a_change_after_refinement_is_priced_as_fresh_content() {
        // Fresh content costs twice the model and refinement 3%: the refinement frames
        // between two changes teach their own factor, and the second change is priced by what
        // the first taught, not by what refinement left (D47). Refinement is priced from each
        // superblock's last coding (D48), so the factor makes up only what that misses.
        let mut rc = RateControl::new(cbr(1920, 1080, 10_000_000, 60)).unwrap();
        let mut encoder = Synthetic {
            scale: 2.0,
            state: 13,
        };
        let model = table(false, 1.0, Profile::Zero);
        let count = 510usize;
        let mbs = rc.mbs();
        let plan = rc.plan(true, 0);
        let key_q = pick_q(&plan.pick, mbs);
        let bytes = encoder.bytes(true, key_q, mbs);
        rc.update(&Coded {
            key: true,
            q: key_q,
            effective_mbs: mbs << 8,
            parts: None,
            coded_bytes: bytes,
            sent_bytes: bytes,
            target: plan.target,
        });
        let mut last = vec![key_q; count];
        let mut history = vec![
            History {
                bits: u32::try_from(bytes * 8 / 510).unwrap(),
                from_q: 0,
            };
            count
        ];
        let mut coded = vec![false; count];
        let mut changes = Vec::new();
        // The P-frame factor after each frame.
        let mut taught = vec![rc.factor(false)];
        for frame in 1..240 {
            let change = frame % 120 == 60;
            let plan = rc.plan(false, 0);
            let superblocks: Vec<Superblock> = (0..count)
                .map(|i| Superblock {
                    change: if change {
                        Change::Changed
                    } else {
                        Change::Settled
                    },
                    last_q: last[i],
                    mbs: 16,
                    cells: 64,
                    history: history[i],
                    sse: [0; 3],
                })
                .collect();
            let picked = pick_frame(&plan.pick, &superblocks, 0, &mut coded);
            let (mut fresh, mut refined) = (0f64, 0f64);
            for i in (0..count).filter(|&i| coded[i]) {
                let to = i64::from(model[usize::from(picked.q)]);
                let sb = if change {
                    ((to * 16) >> 9) as f64 * 2.0
                } else {
                    let from = i64::from(model[usize::from(last[i])]);
                    (((to - from).max(0) * 16) >> 9) as f64 * 0.03 + 16.0 * 5.0
                };
                if change {
                    fresh += sb;
                } else {
                    refined += sb;
                }
                history[i] =
                    history[i].coded(change, last[i], picked.q, u32::try_from(trunc(sb)).unwrap());
                last[i] = picked.q;
            }
            let wobble = encoder.wobble();
            let parts = Parts {
                changed_bits: u64::try_from(trunc(fresh * wobble)).unwrap(),
                refined_bits: u64::try_from(trunc(refined * wobble)).unwrap(),
                refinement_bits: picked.refinement_bits,
                recoded_mbs: picked.recoded_mbs,
                model_bits: picked.model_bits,
            };
            let bytes = (parts.changed_bits + parts.refined_bits) / 8 + 130;
            if change {
                changes.push(bytes as f64 * 8.0 / plan.target as f64);
            }
            rc.update(&Coded {
                key: false,
                q: picked.q,
                effective_mbs: picked.changed_mbs << 8,
                parts: Some(parts),
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
            taught.push(rc.factor(false));
        }
        // Nothing but changes moved it, and refinement moved its own.
        assert_eq!(taught[179], taught[60]);
        assert!(
            (rc.refinement_factor() - 1.0).abs() > 0.05,
            "refinement factor {}",
            rc.refinement_factor()
        );
        assert!(
            changes[1] < 2.0,
            "the second change at {:.1}x its target, the first {:.1}x",
            changes[1],
            changes[0]
        );
    }

    #[test]
    fn a_history_keeps_the_last_fresh_or_refinement_coding() {
        let old = History {
            bits: 900,
            from_q: 200,
        };
        assert_eq!(History::from_word(old.word()), old);
        // Fresh content, a refinement from a coarser quantizer, and settling, which keeps it.
        assert_eq!(
            old.coded(true, 150, 100, 70),
            History {
                bits: 70,
                from_q: 0
            }
        );
        assert_eq!(
            old.coded(false, 150, 100, 70),
            History {
                bits: 70,
                from_q: 150
            }
        );
        assert_eq!(old.coded(false, 100, 100, 70), old);
        // Bits past 24 of them saturate.
        let big = History {
            bits: 1 << 30,
            from_q: 3,
        };
        assert_eq!(
            History::from_word(big.word()),
            History {
                bits: History::MAX_BITS,
                from_q: 3
            }
        );
    }

    #[test]
    fn frames_in_flight_charge_their_targets() {
        let config = cbr(1280, 720, 5_000_000, 60);
        let mut rc = RateControl::new(config).unwrap();
        let start = rc.buffer_level();
        let first = rc.plan(true, 0);
        let second = rc.plan(false, 0);
        let fill = rc.avg_frame_bandwidth;
        let after = (start + fill - first.target).max(-rc.maximum);
        let after = ((after + fill).min(rc.maximum) - second.target).max(-rc.maximum);
        assert_eq!(rc.buffer_level(), after);
        // A size that matches the charge leaves the level alone.
        rc.update(&Coded {
            key: true,
            q: 100,
            effective_mbs: rc.mbs() << 8,
            parts: None,
            coded_bytes: u64::try_from(first.target / 8).unwrap(),
            sent_bytes: u64::try_from(first.target / 8).unwrap(),
            target: first.target,
        });
        assert!((rc.buffer_level() - after).abs() < 8);
    }

    /// Plans and codes a frame of `mbs` changed macroblocks at `q`, or at the plan's choice, at
    /// the model's bits; returns that quantizer and the plan's best.
    fn code_frame(rc: &mut RateControl, key: bool, mbs: u32, q: Option<u8>) -> (u8, u8) {
        let plan = rc.plan(key, 0);
        let Choice::Regulate { best, worst, .. } = plan.pick.choice else {
            panic!("a bitrate regulates");
        };
        assert!(best <= worst, "{best} {worst}");
        let q = q.unwrap_or_else(|| pick_q(&plan.pick, mbs));
        let bytes = if mbs == 0 {
            131
        } else {
            u64::try_from(estimate_bits(key, q, mbs, 1.0) / 8).unwrap() + 20
        };
        rc.update(&Coded {
            key,
            q,
            effective_mbs: mbs << 8,
            parts: None,
            coded_bytes: bytes,
            sent_bytes: bytes,
            target: plan.target,
        });
        (q, best)
    }

    /// A session at a bitrate under which whole frames at q 120 keep the buffer full, after a
    /// key frame and ten P frames at it.
    fn at_q_120(screen: bool) -> RateControl {
        let mut config = cbr(1920, 1080, 50_000_000, 60);
        config.screen = screen;
        let mut rc = RateControl::new(config).unwrap();
        let all = rc.mbs();
        code_frame(&mut rc, true, all, Some(120));
        for _ in 0..10 {
            code_frame(&mut rc, false, all, Some(120));
        }
        rc
    }

    /// A session whose frames came at `q`, with a VBV of `frames` frames at 4 Mbps and 60 frames
    /// a second.
    fn settled(frames: u64, q: u8, screen: bool) -> RateControl {
        let mut config = cbr(1920, 1080, 4_000_000, 60);
        config.screen = screen;
        config.vbv *= frames;
        config.vbv_initial = config.vbv;
        let mut rc = RateControl::new(config).unwrap();
        let plan = rc.plan(true, 0);
        rc.update(&Coded {
            key: true,
            q,
            effective_mbs: rc.mbs() << 8,
            parts: None,
            coded_bytes: 1000,
            sent_bytes: 1000,
            target: plan.target,
        });
        rc.avg_q.set(true, q);
        rc.avg_q.set(false, q);
        rc.frames = 100;
        rc
    }

    #[test]
    fn a_full_buffer_lowers_a_games_quantizer_by_what_it_holds_to_spare() {
        // Games and video at a one-frame VBV: above the optimal level it holds a sixth of a
        // frame's share, and the highest quantizer drops to the finest at which the model puts a
        // frame at a seventh sixth of the ambient quantizer's (D273). libvpx's third would take it
        // to 170, as it does from a second's VBV, and screen content's eighth to 224.
        let rc = settled(1, 240, false);
        let worst = rc.active_worst(rc.maximum);
        let per_mb = |q: i64| i64::from(bits_per_mb(false, clamp_q(q), 1.0, Profile::Zero));
        assert!(
            (225..240).contains(&worst),
            "{worst} for a game at a one-frame VBV"
        );
        assert!(per_mb(worst) * 6 <= per_mb(240) * 7 && per_mb(worst - 1) * 6 > per_mb(240) * 7);
        assert_eq!(
            settled(60, 240, false).active_worst(60 * 4_000_000 / 60),
            170
        );
        let screen = settled(1, 240, true);
        assert_eq!(screen.active_worst(screen.maximum), 224);
    }

    #[test]
    fn games_pay_back_an_overshoot_in_full() {
        // A frame of five shares, then frames of half a share: the game's buffer is back at
        // empty after about eight of them, where screen content, whose debt stops at its size as
        // libvpx's, is back after two; and a game's debt stops at a second's bits (D273).
        let pay = |screen: bool, first: i64| {
            let mut rc = settled(1, 200, screen);
            let share = rc.avg_frame_bandwidth;
            let code = |rc: &mut RateControl, bits: i64| {
                let plan = rc.plan(false, 0);
                let bytes = u64::try_from(bits / 8).unwrap();
                rc.update(&Coded {
                    key: false,
                    q: 200,
                    effective_mbs: rc.mbs() << 8,
                    parts: None,
                    coded_bytes: bytes,
                    sent_bytes: bytes,
                    target: plan.target,
                });
            };
            code(&mut rc, first * share);
            let owed = rc.bits_off_target;
            let mut frames = 0;
            while rc.bits_off_target < 0 {
                code(&mut rc, share / 2);
                frames += 1;
            }
            (owed, frames)
        };
        let share = 4_000_000 / 60;
        let (owed, frames) = pay(false, 5);
        assert!(
            owed <= -7 * share / 2 && (7..=10).contains(&frames),
            "{owed} {frames}"
        );
        let (owed, frames) = pay(true, 5);
        assert!(owed >= -share - 1 && frames <= 2, "{owed} {frames}");
        let (owed, _) = pay(false, 200);
        assert_eq!(owed, -4_000_000);
    }

    /// `rc` at `bitrate` and `fps` frames a second against a VBV of `frames` of their frames.
    fn change(rc: &mut RateControl, bitrate: u64, fps: u32, frames: u64) {
        let vbv = frames * bitrate / u64::from(fps);
        rc.reconfigure(bitrate, (fps, 1), vbv, vbv).unwrap();
    }

    #[test]
    fn a_change_of_rate_leaves_the_buffer_owing_what_it_did() {
        // 46,666 bits of 4 Mbps' one-frame VBV, 66,666, are still to be sent. At 16 Mbps a frame
        // later they are 46,666 of 266,666; at 1 Mbps more than the 16,666 there are, as far as
        // the content lets the buffer owe.
        for (bitrate, screen, level) in [
            (16_000_000, true, 220_000),
            (1_000_000, true, -16_666),
            (1_000_000, false, -30_000),
        ] {
            let mut rc = settled(1, 200, screen);
            rc.bits_off_target = 20_000;
            let factors = rc.factors;
            change(&mut rc, bitrate, 60, 1);
            assert_eq!(rc.buffer_level(), level, "{bitrate} {screen}");
            assert_eq!((rc.avg_q.inter, rc.factors.inter), (200, factors.inter));
        }
        // So is the charge of a frame in flight, until its size is known.
        let mut rc = settled(1, 200, true);
        let mut steady = rc.clone();
        let target = rc.plan(false, 0).target;
        change(&mut rc, 8_000_000, 60, 1);
        assert_eq!(steady.plan(false, 0).target, target);
        for rc in [&mut rc, &mut steady] {
            rc.update(&Coded {
                key: false,
                q: 200,
                effective_mbs: 0,
                parts: None,
                coded_bytes: 2000,
                sent_bytes: 2000,
                target,
            });
        }
        let (owed, before) = (
            rc.maximum - rc.buffer_level(),
            steady.maximum - steady.buffer_level(),
        );
        assert_eq!(owed, before);
        assert_eq!(rc.maximum, 8_000_000 / 60);
    }

    #[test]
    fn a_change_of_rate_clears_the_window_unless_nothing_changes() {
        let mut rc = settled(1, 200, false);
        (rc.rc_1, rc.rc_2, rc.q_1, rc.q_2) = (-1, 1, 210, 190);
        let before = std::format!("{rc:?}");
        change(&mut rc, 4_000_000, 60, 1);
        assert_eq!(std::format!("{rc:?}"), before);
        // Neither does a change that is refused.
        for (bitrate, frame_rate, vbv, initial, field) in [
            (0, (60, 1), 1000, 1000, "bitrate"),
            (1 << 32, (60, 1), 1000, 1000, "bitrate"),
            (1_000_000, (0, 1), 1000, 1000, "frame_rate"),
            (1_000_000, (60, 1), 0, 0, "vbv"),
            (1_000_000, (60, 1), 1000, 1001, "vbv_initial"),
        ] {
            assert_eq!(
                rc.reconfigure(bitrate, frame_rate, vbv, initial),
                Err(ConfigError(field))
            );
            assert_eq!(std::format!("{rc:?}"), before);
        }
        let window = |rc: &RateControl| match rc.clone().plan(false, 0).pick.choice {
            Choice::Regulate { window, .. } => window,
            Choice::Fixed(_) => panic!("a bitrate regulates"),
        };
        assert!(window(&rc).is_some());
        change(&mut rc, 4_000_001, 60, 1);
        assert_eq!(window(&rc), None);
        // Nor does the next frame's miss make one with the miss before the change.
        take(&mut rc, false, 230, 800);
        assert_eq!((rc.rc_1, window(&rc)), (1, None));
    }

    #[test]
    fn a_change_before_the_first_frame_starts_the_stream_with_it() {
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        rc.reconfigure(9_000_000, (30, 1), 900_000, 500_000)
            .unwrap();
        let fresh = RateControl::new(Config {
            vbv: 900_000,
            vbv_initial: 500_000,
            ..cbr(1920, 1080, 9_000_000, 30)
        })
        .unwrap();
        assert_eq!(std::format!("{rc:?}"), std::format!("{fresh:?}"));
    }

    #[test]
    fn a_change_of_bitrate_keeps_the_rate_the_timestamps_gave() {
        let mut rc = RateControl::new(Config {
            ticks_per_second: 1000,
            ..cbr(1920, 1080, 6_000_000, 60)
        })
        .unwrap();
        for i in 0..4 {
            rc.plan(i == 0, i * 50);
        }
        assert_eq!(rc.frame_rate().round(), 20.0);
        change(&mut rc, 3_000_000, 60, 1);
        assert_eq!(rc.frame_rate().round(), 20.0);
        assert_eq!(rc.avg_frame_bandwidth, 150_000);
        // One of the frame rate holds until they give another.
        change(&mut rc, 3_000_000, 30, 1);
        assert_eq!(rc.avg_frame_bandwidth, 100_000);
        rc.plan(false, 250);
        assert_eq!(rc.avg_frame_bandwidth, 300_000);
    }

    #[test]
    fn a_closed_loop_follows_its_changes() {
        // Whole frames changing at a one-frame VBV, at bitrates and frame rates the encoder can
        // come down and up to: after each change the stream spends the new bitrate as a stream at
        // it does, from the tenth frame on, and the buffer is out of debt by then.
        let mut rc = RateControl::new(cbr(1920, 1080, 20_000_000, 60)).unwrap();
        let mut encoder = Synthetic {
            scale: 0.5,
            state: 3,
        };
        let mut code = |rc: &mut RateControl, key: bool| {
            let plan = rc.plan(key, 0);
            let q = pick_q(&plan.pick, rc.mbs());
            let bytes = encoder.bytes(key, q, rc.mbs());
            rc.update(&Coded {
                key,
                q,
                effective_mbs: rc.mbs() << 8,
                parts: None,
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
            bytes * 8
        };
        code(&mut rc, true);
        for (bitrate, fps) in [
            (20_000_000u64, 60u32),
            (5_000_000, 60),
            (20_000_000, 60),
            (14_000_000, 60),
            (14_000_000, 30),
            (14_000_000, 60),
        ] {
            change(&mut rc, bitrate, fps, 1);
            for _ in 0..10 {
                code(&mut rc, false);
            }
            let what = std::format!("{bitrate} at {fps}");
            assert!(rc.buffer_level() >= 0, "{what}: {}", rc.buffer_level());
            let frames = 5 * fps;
            let bits: u64 = (0..frames).map(|_| code(&mut rc, false)).sum();
            let spent = bits as f64 / 5.0 / bitrate as f64;
            assert!((0.72..0.95).contains(&spent), "{what}: {spent}");
        }
    }

    #[test]
    fn a_quantizer_drops_at_most_eight_after_fresh_content() {
        // After a frame that coded fresh content, a P frame's quantizer is at most 8 below that
        // frame's, however far under its target a finer one would come, unless the active worst
        // is finer still; a frame that only refined holds nothing, and neither does a key frame.
        let mut rc = at_q_120(true);
        let all = rc.mbs();
        // A small change would fit its target at the best quantizer: 1/64 of the frame, as fewer
        // than 1% are planned as a frame with nothing changed.
        let small = all / 64;
        assert_eq!(code_frame(&mut rc, false, small, None).0, 112);
        assert_eq!(code_frame(&mut rc, false, small, None).0, 104);
        code_frame(&mut rc, false, 0, Some(80));
        let (free, best) = code_frame(&mut rc, false, small, None);
        assert!(free == best && free < 96, "{free} {best}");
        // After a frame far coarser than the content's quantizers and a key frame's best.
        code_frame(&mut rc, false, all, Some(200));
        let mut unheld = rc.clone();
        unheld.last_fresh = false;
        assert_eq!(
            rc.clone().plan(true, 0).pick.choice,
            unheld.plan(true, 0).pick.choice
        );
        let (q, _) = code_frame(&mut rc, false, small, None);
        assert!(q < 192, "{q}");
    }

    #[test]
    fn refresh_quantizers_match_libvpx() {
        // compute_deltaq at rate_ratio_qdelta 2 and max_qdelta_perc 60: a replica of libvpx's
        // vp9_compute_qdelta_by_rate over its own ac_qlookup and ac_qlookup_10 gave these. At the
        // finest indices nothing is finer than the session's best.
        for (profile, best, expected) in [
            (Profile::Zero, 40, [40, 40, 49, 108, 141, 162, 192, 217]),
            (Profile::Two, 46, [46, 46, 54, 108, 141, 162, 192, 217]),
        ] {
            let found =
                [30, 60, 100, 150, 180, 200, 230, 255].map(|q| refresh_q(q, best, 255, profile));
            assert_eq!(found, expected, "{profile:?}");
        }
        // At most 60% finer. Fine 10-bit steps shrink faster with the index, and reach twice the
        // bits before that.
        for (profile, expected) in [(Profile::Zero, [12, 17, 27]), (Profile::Two, [17, 23, 33])] {
            let found = [30, 41, 60].map(|q| refresh_q(q, 1, 255, profile));
            assert_eq!(found, expected, "{profile:?}");
        }
        // Nothing in best..worst has twice the bits: worst.
        assert_eq!(refresh_q(255, 40, 200, Profile::Zero), 200);
    }

    /// A P frame at quantizer `q` under a bitrate whose target pays for everything, of `count`
    /// changed interior superblocks last coded at `last`, refreshing `quota` superblocks' 8x8 blocks
    /// at 30 indices below any quantizer.
    fn refreshing(q: u8, count: usize, last: u8, quota: u32) -> (Pick, Vec<Superblock>) {
        let pick = Pick {
            bits_per_mb: table(false, 1.0, Profile::Zero),
            refinement_scale: 1 << 16,
            target: i64::MAX / 8,
            choice: Choice::Regulate {
                best: q,
                worst: q,
                window: None,
                range: (1, 255),
                beyond_worst: false,
            },
            cap: i64::MAX / 4,
            refresh_cells: quota * 64,
            refresh_q: core::array::from_fn(|i| u8::try_from(i).unwrap().saturating_sub(30)),
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        (pick, vec![superblock(Change::Changed, last, 0, 0); count])
    }

    #[test]
    fn the_refresh_takes_a_rotating_share_of_changed_superblocks() {
        let (pick, superblocks) = refreshing(180, 10, 200, 3);
        let mut coded = vec![false; 10];
        let picked = pick_frame(&pick, &superblocks, 2, &mut coded);
        assert_eq!(picked.q, 180);
        assert_eq!(
            (picked.refreshed_mbs, picked.refresh_q, picked.refresh_next),
            (48, 150, 5)
        );
        // Around the end, and from past it.
        let picked = pick_frame(&pick, &superblocks, 9, &mut coded);
        assert_eq!((picked.refreshed_mbs, picked.refresh_next), (48, 2));
        let picked = pick_frame(&pick, &superblocks, 20, &mut coded);
        assert_eq!((picked.refreshed_mbs, picked.refresh_next), (48, 3));
        // A quota past the frame takes every candidate once and stops where it started.
        let (pick, superblocks) = refreshing(180, 10, 200, 40);
        let picked = pick_frame(&pick, &superblocks, 4, &mut coded);
        assert_eq!((picked.refreshed_mbs, picked.refresh_next), (160, 4));
        // The scan passes over superblocks it cannot refresh: unchanged, or last coded no
        // coarser than the refresh quantizer.
        let (pick, mut superblocks) = refreshing(180, 10, 200, 3);
        superblocks[3].change = Change::Settled;
        superblocks[4].last_q = 150;
        let picked = pick_frame(&pick, &superblocks, 2, &mut coded);
        assert_eq!((picked.refreshed_mbs, picked.refresh_next), (48, 7));
        // Nothing to refresh: no superblock coarser than its quantizer.
        let (pick, superblocks) = refreshing(180, 10, 150, 3);
        let picked = pick_frame(&pick, &superblocks, 2, &mut coded);
        assert_eq!(
            (picked.refreshed_mbs, picked.refresh_q, picked.refresh_next),
            (0, 180, 2)
        );
    }

    #[test]
    fn only_frames_changing_three_quarters_refresh() {
        let mut coded = vec![false; 8];
        // Six of eight changed: exactly three quarters of the macroblocks.
        let (pick, mut superblocks) = refreshing(180, 8, 200, 1);
        superblocks[6].change = Change::Settled;
        superblocks[7].change = Change::Settled;
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!((picked.refreshed_mbs, picked.refresh_next), (16, 1));
        // Five of eight.
        superblocks[5].change = Change::Settled;
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(
            (picked.refreshed_mbs, picked.refresh_q, picked.refresh_next),
            (0, 180, 0)
        );
        // No quota, a constant quantizer, or a refresh quantizer no finer than the frame's.
        let (mut pick, superblocks) = refreshing(180, 8, 200, 1);
        for change in [
            (|p: &mut Pick| p.refresh_cells = 0) as fn(&mut Pick),
            |p| p.choice = Choice::Fixed(180),
            |p| p.refresh_q = [200; 256],
        ] {
            let mut changed = pick;
            change(&mut changed);
            let picked = pick_frame(&changed, &superblocks, 0, &mut coded);
            assert_eq!((picked.refreshed_mbs, picked.refresh_next), (0, 0));
        }
        pick.refresh_cells = 64;
        assert_eq!(
            pick_frame(&pick, &superblocks, 0, &mut coded).refreshed_mbs,
            16
        );
    }

    #[test]
    fn the_refresh_quota_follows_libvpx() {
        // 10% of the 8x8 blocks for 30 P frames after a key frame, then 5%; screen content under
        // a bitrate only, never a key frame.
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        let cells = 240 * 135;
        assert_eq!(rc.plan(true, 0).pick.refresh_cells, 0);
        for _ in 0..30 {
            assert_eq!(rc.plan(false, 0).pick.refresh_cells, cells / 10);
        }
        assert_eq!(rc.plan(false, 0).pick.refresh_cells, cells / 20);
        assert_eq!(rc.plan(true, 0).pick.refresh_cells, 0);
        assert_eq!(rc.plan(false, 0).pick.refresh_cells, cells / 10);
        let mut config = cbr(1920, 1080, 4_000_000, 60);
        config.screen = false;
        let mut camera = RateControl::new(config).unwrap();
        camera.plan(true, 0);
        assert_eq!(camera.plan(false, 0).pick.refresh_cells, 0);
        config.screen = true;
        config.mode = Mode::ConstantQ(100);
        let mut fixed = RateControl::new(config).unwrap();
        fixed.plan(true, 0);
        assert_eq!(fixed.plan(false, 0).pick.refresh_cells, 0);
        // Each quantizer's refresh quantizer, from the session's range.
        assert_eq!(
            rc.plan(false, 0).pick.refresh_q[180],
            refresh_q(180, 1, 255, Profile::Zero)
        );
    }

    #[test]
    fn the_refreshed_share_weighs_the_rate_model() {
        let mut rc = at_q_120(true);
        let plain = rc.clone().plan(false, 0).pick.bits_per_mb;
        // A quarter of the changed macroblocks refreshed at 90: the next plans' bits per
        // macroblock (vp9_cyclic_refresh_rc_bits_per_mb).
        rc.refreshed(40, 160, 90);
        let mut planned = rc.clone();
        let weighted = planned.plan(false, 0).pick.bits_per_mb;
        for (q, (&got, &bits)) in weighted.iter().zip(&plain).enumerate() {
            let at = plain[usize::from(rc.refresh_q[q])];
            let expected = round(0.75 * f64::from(bits) + 0.25 * f64::from(at));
            assert_eq!(i64::from(got), expected, "{q}");
        }
        // The frame's own projection weighs its share at its refresh quantizer
        // (vp9_cyclic_refresh_estimate_bits_at_q): a frame of the weighted size leaves the
        // factor; one plain projection would read it as an overshoot.
        let factor = rc.factor(false);
        let per_mb = |q: u8| f64::from(bits_per_mb(false, q, factor, Profile::Zero));
        let all = rc.mbs();
        let projected = (round(0.75 * per_mb(120) + 0.25 * per_mb(90)) * i64::from(all)) >> 9;
        let bytes = u64::try_from(projected / 8).unwrap();
        let mut unweighted = rc.clone();
        unweighted.refresh_now = None;
        for rc in [&mut rc, &mut unweighted] {
            let plan = rc.plan(false, 0);
            rc.update(&Coded {
                key: false,
                q: 120,
                effective_mbs: all << 8,
                parts: None,
                coded_bytes: bytes,
                sent_bytes: bytes,
                target: plan.target,
            });
        }
        assert!(
            (rc.factor(false) - factor).abs() < 1e-12,
            "{factor} {}",
            rc.factor(false)
        );
        // About 10% over the plain projection: libvpx's damped step of 2%.
        assert!(
            unweighted.factor(false) > factor * 1.01,
            "{}",
            unweighted.factor(false)
        );
    }

    #[test]
    fn a_quantizer_drops_freely_outside_screen_content() {
        let mut rc = at_q_120(false);
        let mut unheld = rc.clone();
        unheld.last_fresh = false;
        assert_eq!(
            rc.plan(false, 0).pick.choice,
            unheld.plan(false, 0).pick.choice
        );
    }

    /// Sums for a frame `sb_cols` superblocks wide and `sb_rows` high: `sampled` where scene
    /// detection samples, the interior's checkerboard, and `other` elsewhere.
    fn scene_sads(sb_cols: usize, sb_rows: usize, sampled: u32, other: u32) -> Vec<u32> {
        (0..sb_cols * sb_rows)
            .map(|i| {
                let (row, col) = (i / sb_cols, i % sb_cols);
                let inside = row > 0 && col > 0 && row + 1 < sb_rows && col + 1 < sb_cols;
                if inside && row % 2 == col % 2 {
                    sampled
                } else {
                    other
                }
            })
            .collect()
    }

    #[test]
    fn scene_detection_follows_libvpx() {
        // 6 by 5 superblocks: six samples, (1, 1), (1, 3), (2, 2), (2, 4), (3, 1) and (3, 3); the
        // border and the other half of the interior count for nothing.
        let sads = scene_sads(6, 5, 30_000, u32::MAX);
        let detect = |average| detect_scene(Scene::Detect, &sads, 6, average);
        assert_eq!(
            detect(0),
            SceneDetection {
                change: true,
                average: 7_500
            }
        );
        // More than 8 times the running average.
        assert!(detect(3_749).change);
        assert_eq!(
            detect(3_750),
            SceneDetection {
                change: false,
                average: (3 * 3_750 + 30_000) / 4
            }
        );
        // And more than 20,000, the mean rounded down.
        let mut sads = scene_sads(6, 5, 20_000, 0);
        assert!(!detect_scene(Scene::Detect, &sads, 6, 0).change);
        sads[7] += 5;
        assert!(!detect_scene(Scene::Detect, &sads, 6, 0).change);
        sads[7] += 1;
        assert!(detect_scene(Scene::Detect, &sads, 6, 0).change);
        // Fewer than a quarter of the samples unchanged: 32 samples in 10 by 10, 7 of them zero
        // and then 8.
        let mut sads = scene_sads(10, 10, 100_000, 0);
        let sampled: Vec<usize> = (0..sads.len()).filter(|&i| sads[i] != 0).collect();
        assert_eq!(sampled.len(), 32);
        for &i in &sampled[..7] {
            sads[i] = 0;
        }
        assert!(detect_scene(Scene::Detect, &sads, 10, 0).change);
        sads[sampled[7]] = 0;
        assert!(!detect_scene(Scene::Detect, &sads, 10, 0).change);
        // Tracking moves the average and never detects; off leaves it.
        let sads = scene_sads(6, 5, 30_000, 0);
        assert_eq!(
            detect_scene(Scene::Track, &sads, 6, 100),
            SceneDetection {
                change: false,
                average: (300 + 30_000) / 4
            }
        );
        assert_eq!(
            detect_scene(Scene::Off, &sads, 6, 100),
            SceneDetection {
                change: false,
                average: 100
            }
        );
        // A frame with no interior samples, two superblocks high, only lets the average decay.
        assert_eq!(
            detect_scene(Scene::Detect, &[u32::MAX; 8], 4, 1_000),
            SceneDetection {
                change: false,
                average: 750
            }
        );
    }

    #[test]
    fn scene_detection_starts_on_the_third_frame_after_a_key_frame() {
        // Screen content under a bitrate: P frames move the average from the first after a key
        // frame, and detect from the third (libvpx's frames_since_key > 2). Never a key frame,
        // camera content or a constant quantizer.
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        assert_eq!(rc.plan(true, 0).pick.scene, Scene::Off);
        assert_eq!(rc.plan(false, 0).pick.scene, Scene::Track);
        assert_eq!(rc.plan(false, 0).pick.scene, Scene::Track);
        assert_eq!(rc.plan(false, 0).pick.scene, Scene::Detect);
        assert_eq!(rc.plan(false, 0).pick.scene, Scene::Detect);
        assert_eq!(rc.plan(true, 0).pick.scene, Scene::Off);
        assert_eq!(rc.plan(false, 0).pick.scene, Scene::Track);
        let mut config = cbr(1920, 1080, 4_000_000, 60);
        config.screen = false;
        let mut camera = RateControl::new(config).unwrap();
        config.screen = true;
        config.mode = Mode::ConstantQ(100);
        let mut fixed = RateControl::new(config).unwrap();
        for rc in [&mut camera, &mut fixed] {
            rc.plan(true, 0);
            for _ in 0..4 {
                assert_eq!(rc.plan(false, 0).pick.scene, Scene::Off);
            }
        }
    }

    #[test]
    fn a_scene_change_is_picked_at_the_configured_worst() {
        // Whatever the target and the window would give, but for the size cap; a constant
        // quantizer stays.
        let pick = Pick {
            bits_per_mb: table(false, 1.0, Profile::Zero),
            refinement_scale: 1 << 16,
            target: 10_000_000,
            choice: Choice::Regulate {
                best: 1,
                worst: 120,
                window: Some(Window {
                    low: 60,
                    high: 70,
                    overshot: false,
                }),
                range: (1, 200),
                beyond_worst: false,
            },
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Detect,
            coarsest: Weights::default(),
            profile: Profile::Zero,
        };
        let superblocks = [superblock(Change::Changed, 100, 0, 0); 4];
        let mut coded = [false; 4];
        let picked = pick_frame(&pick, &superblocks, 0, &mut coded);
        assert_eq!(picked.q, 60);
        assert!(!picked.scene);
        let changed = pick.scene_change(200);
        assert_eq!(pick_frame(&changed, &superblocks, 0, &mut coded).q, 200);
        // At the quantizer the estimate gives, without the window.
        let estimated = pick.scene_change(150);
        assert_eq!(pick_frame(&estimated, &superblocks, 0, &mut coded).q, 150);
        // Half a cap that 200 would pass.
        let capped = Pick {
            cap: 2 * estimate_bits(false, 210, 4 * 16, 1.0),
            ..changed
        };
        let q = pick_frame(&capped, &superblocks, 0, &mut coded).q;
        assert!(q > 200 && q <= 210, "{q}");
        let fixed = Pick {
            choice: Choice::Fixed(100),
            ..pick
        };
        assert_eq!(fixed.scene_change(150), fixed);
    }

    #[test]
    fn a_scene_change_takes_the_finest_quantizer_its_bound_fits() {
        // Weights falling with the quantizer: 1000 >> 8 bits a coefficient at 0, one less each
        // index; 256 coefficients in bin 3.
        let weights: [[u32; ESTIMATE_BINS]; 256] = core::array::from_fn(|q| {
            core::array::from_fn(|b| if b == 3 { 1000 - q as u32 } else { 0 })
        });
        let mut histogram = [0u64; ESTIMATE_BINS];
        histogram[3] = 256;
        // Bound at q: 1000 - q bits.
        assert_eq!(change_q(&histogram, &weights, 900, (4, 200)), 100);
        assert_eq!(change_q(&histogram, &weights, 899, (4, 200)), 101);
        // Fits at the best already; fits nowhere: the worst.
        assert_eq!(change_q(&histogram, &weights, 10_000, (4, 200)), 4);
        assert_eq!(change_q(&histogram, &weights, 100, (4, 200)), 200);
        assert_eq!(change_q(&histogram, &weights, -1, (4, 200)), 200);
        // Nothing to code fits anywhere.
        assert_eq!(change_q(&[0; ESTIMATE_BINS], &weights, 0, (4, 200)), 4);
    }

    #[test]
    fn a_scene_change_resets_the_rate_control_as_libvpx_does() {
        // The average P-frame quantizer at the configured worst, the buffer at its optimal level
        // less the frame's charge, no misses recorded, and the P-frame factor raised to predict a
        // frame's share at the worst quantizer, at most doubling.
        let mut rc = at_q_120(true);
        let plan = rc.plan(false, 0);
        let (key_q, key_factor) = (rc.avg_q.get(true), rc.factor(true));
        rc.rc_1 = -1;
        rc.rc_2 = 1;
        rc.factors.set(false, 0.01);
        rc.scene_changed(plan.target, 255);
        assert_eq!(rc.avg_q.get(false), 255);
        assert_eq!((rc.avg_q.get(true), rc.factor(true)), (key_q, key_factor));
        assert_eq!(rc.bits_off_target, rc.optimal - plan.target);
        assert_eq!((rc.rc_1, rc.rc_2), (0, 0));
        assert!(
            (rc.factor(false) - 0.02).abs() < 1e-12,
            "{}",
            rc.factor(false)
        );
        // Raised no further than the factor that predicts a frame's share at 255.
        rc.factors.set(false, 8.0);
        rc.scene_changed(plan.target, 255);
        let share = estimate_bits(false, 255, rc.mbs(), rc.factor(false));
        assert!(
            (share - rc.avg_frame_bandwidth).abs() <= rc.avg_frame_bandwidth / 100,
            "{share} {}",
            rc.avg_frame_bandwidth
        );
        // And never lowered.
        rc.factors.set(false, 40.0);
        rc.scene_changed(plan.target, 255);
        assert!((rc.factor(false) - 40.0).abs() < 1e-12);
        // At the quantizer the estimate chose (D270), the average goes there, and the factor rises
        // to the one that predicts a frame's share at it: from three quarters of that factor,
        // estimates being linear in it.
        let wanted =
            rc.avg_frame_bandwidth as f64 / estimate_bits(false, 180, rc.mbs(), 1.0) as f64;
        rc.factors.set(false, 0.75 * wanted);
        rc.scene_changed(plan.target, 180);
        assert_eq!(rc.avg_q.get(false), 180);
        assert!(
            (rc.factor(false) / wanted - 1.0).abs() < 0.01,
            "{} {wanted}",
            rc.factor(false)
        );
        // At a constant quantizer, nothing.
        let mut config = cbr(1920, 1080, 50_000_000, 60);
        config.mode = Mode::ConstantQ(100);
        let mut fixed = RateControl::new(config).unwrap();
        fixed.plan(true, 0);
        let before = fixed.clone();
        fixed.scene_changed(0, 255);
        assert_eq!(std::format!("{fixed:?}"), std::format!("{before:?}"));
    }

    /// The VBV of [`game`]: a frame at 24 Mbps and 60 frames a second.
    const GAME_VBV: i64 = 24_000_000 / 60;

    /// A 1080p game at 24 Mbps with a one-frame VBV whose last frame came at `last_q`, every
    /// macroblock changed at the model's bits and 4,000 bits of headers, and the plan of its next.
    fn game(last_q: u8) -> (RateControl, Plan) {
        let mut rc = RateControl::new(Config {
            screen: false,
            ..cbr(1920, 1080, 24_000_000, 60)
        })
        .unwrap();
        code_frame(&mut rc, true, 8160, Some(200));
        for _ in 0..30 {
            code_frame(&mut rc, false, 8160, None);
        }
        code_frame(&mut rc, false, 8160, Some(last_q));
        rc.overhead = 4000;
        let plan = rc.plan(false, 0);
        (rc, plan)
    }

    /// Takes a frame that changes every macroblock, at `q` in `bits` bits.
    fn take(rc: &mut RateControl, key: bool, q: u8, bits: i64) {
        let target = rc.plan(key, 0).target;
        let bytes = u64::try_from(bits / 8).unwrap();
        rc.update(&Coded {
            key,
            q,
            effective_mbs: 8160 << 8,
            parts: None,
            coded_bytes: bytes,
            sent_bytes: bytes,
            target,
        });
    }

    /// `bits` at quantizer `from`, at `q` as the square of the model's bits has them.
    fn square(bits: i64, from: u8, q: u8) -> i64 {
        let per_mb = |q: u8| f64::from(bits_per_mb(false, q, 1.0, Profile::Zero));
        let ratio = per_mb(q) / per_mb(from);
        round(bits as f64 * ratio * ratio)
    }

    fn attempt(q: u8, changed_mbs: u32) -> FramePick {
        FramePick {
            q,
            changed_mbs,
            ..FramePick::default()
        }
    }

    fn took(changed_bits: i64, refined_bits: i64) -> Parts {
        Parts {
            changed_bits: u64::try_from(changed_bits).unwrap(),
            refined_bits: u64::try_from(refined_bits).unwrap(),
            ..Parts::default()
        }
    }

    #[test]
    fn a_frame_is_coded_again_past_one_and_a_half_vbvs() {
        let (mut rc, plan) = game(180);
        let vbv = GAME_VBV;
        let mut again = |q, mbs, parts| rc.next_attempt(plan.target, &attempt(q, mbs), &parts);
        assert_eq!(again(180, 8160, took(vbv, 0)), None);
        assert_eq!(again(180, 8160, took(3 * vbv / 2, 0)), None);
        assert!(again(180, 8160, took(3 * vbv / 2 + 1, 0)).is_some());
        assert!(again(180, 8160, took(vbv, vbv / 2 + 1)).is_some());
        // Nothing coarser is left; or the frame refines what stood still, which can wait.
        assert_eq!(again(255, 8160, took(5 * vbv, 0)), None);
        assert_eq!(again(180, 0, took(0, 5 * vbv)), None);
        assert_eq!(again(180, 81, took(vbv, 4 * vbv)), None);
        assert!(again(180, 82, took(vbv, 4 * vbv)).is_some());
        // Only the application sets the quantizer; or the VBV holds such a frame.
        let constant = Config {
            mode: Mode::ConstantQ(100),
            ..cbr(1920, 1080, 24_000_000, 60)
        };
        let second = Config {
            vbv: 24_000_000,
            vbv_initial: 24_000_000,
            ..cbr(1920, 1080, 24_000_000, 60)
        };
        for config in [constant, second] {
            let mut rc = RateControl::new(config).unwrap();
            rc.plan(true, 0);
            let plan = rc.plan(false, 0);
            let parts = took(5 * vbv, 0);
            assert_eq!(
                rc.next_attempt(plan.target, &attempt(100, 8160), &parts),
                None
            );
        }
    }

    /// Codes a frame at `q`, whose bits at each quantizer are `at`'s, again: at the finest quantizer
    /// that takes it to its target, which it returns.
    fn fits(rc: &mut RateControl, plan: &Plan, q: u8, at: impl Fn(u8) -> i64) -> u8 {
        let target = plan.pick.target;
        assert_eq!(target, (plan.target - 4000).max(0));
        let again = rc
            .next_attempt(plan.target, &attempt(q, 8160), &took(at(q), 0))
            .unwrap();
        let next = pick_q(&again, 8160);
        assert_eq!(again.target, target);
        assert!(next == 255 || at(next) <= target, "{q} to {next}");
        assert!(at(next - 1) > target, "{q} to {next}");
        next
    }

    #[test]
    fn a_frame_is_coded_again_where_its_bits_fit_the_target() {
        // The last frame as fine as the attempt or finer: bits fall with the square of the model's.
        for last in [60, 150, 180] {
            for q in [180, 200, 230] {
                for times in [2, 3, 8] {
                    let (mut rc, plan) = game(last);
                    let at = |x| square(times * GAME_VBV, q, x);
                    let next = fits(&mut rc, &plan, q, at);
                    take(&mut rc, false, next, at(next));
                    assert_eq!(rc.finer_bits, 0);
                }
            }
        }
        // The last frame was coarser: along the line to its bits at its quantizer, and past it
        // where those alone are over the target.
        let (mut rc, plan) = game(220);
        let last = rc.bits_1;
        assert!(last < plan.pick.target);
        let line = |x: u8| last + (4 * GAME_VBV - last) * (220 - i64::from(x)) / (220 - 180);
        let next = fits(&mut rc, &plan, 180, line);
        assert!((200..=220).contains(&next), "{next}");
        let (mut rc, plan) = game(140);
        let last = rc.bits_1;
        assert!(last > plan.pick.target && last < 4 * GAME_VBV, "{last}");
        let at = |x: u8| {
            if x < 140 {
                4 * GAME_VBV
            } else {
                square(last, 140, x)
            }
        };
        let next = fits(&mut rc, &plan, 130, at);
        assert!(next > 140, "{next}");
        // But no line to a key frame's bits, to a frame that took more, or past one that refined.
        let frames: [fn(&mut RateControl); 3] = [
            |rc| take(rc, true, 220, GAME_VBV / 2),
            |rc| take(rc, false, 220, 5 * GAME_VBV),
            |rc| {
                take(rc, false, 220, GAME_VBV / 2);
                code_frame(rc, false, 0, Some(220));
            },
        ];
        for last in frames {
            let (mut rc, _) = game(200);
            last(&mut rc);
            rc.overhead = 4000;
            rc.bits_off_target = GAME_VBV;
            let plan = rc.plan(false, 0);
            let at = |x| square(4 * GAME_VBV, 180, x);
            let next = fits(&mut rc, &plan, 180, at);
            take(&mut rc, false, next, at(next));
            assert_eq!(rc.finer_bits, 0);
        }
    }

    #[test]
    fn a_frame_planned_before_a_drop_is_coded_again_within_the_new_vbv() {
        // Half the VBV it was planned against is twice the one a drop to a quarter leaves, though
        // it fits the target it was charged: attempt by attempt it comes under one and a half.
        let (mut rc, plan) = game(180);
        change(&mut rc, 6_000_000, 60, 1);
        let vbv = GAME_VBV / 4;
        let at = |q: u8| square(2 * vbv, 180, q);
        assert!(at(180) < plan.pick.target);
        let (mut q, mut attempts) = (180, 0);
        while let Some(again) = rc.next_attempt(plan.target, &attempt(q, 8160), &took(at(q), 0)) {
            let next = pick_q(&again, 8160);
            assert!(next > q && attempts < 3, "{q} to {next}");
            (q, attempts) = (next, attempts + 1);
        }
        assert!(attempts > 0 && at(q) <= vbv, "{q}: {} of {vbv}", at(q));
    }

    #[test]
    fn later_attempts_follow_the_last_two() {
        // Bits that fall slower than the second attempt took them to: it is still over, and the
        // third, on the line through the two, fits.
        let (mut rc, plan) = game(180);
        let flat = |x: u8| GAME_VBV * 6 - GAME_VBV * 11 * (i64::from(x) - 60) / 320;
        let first = took(flat(60), 0);
        let again = rc.next_attempt(plan.target, &attempt(60, 8160), &first);
        let second = pick_q(&again.unwrap(), 8160);
        assert!(second > 170 && 2 * flat(second) > 3 * GAME_VBV, "{second}");
        let third = fits(&mut rc, &plan, second, flat);
        assert!(third < 230, "{third}");
        // One that took more than the one before it, at a coarser quantizer, follows no line.
        let (mut rc, plan) = game(180);
        rc.attempt = Some((180, 2 * GAME_VBV));
        fits(&mut rc, &plan, 190, |x| square(3 * GAME_VBV, 190, x));
        // The next frame's attempts start over.
        take(&mut rc, false, 210, GAME_VBV);
        assert_eq!(rc.attempt, None);
    }

    #[test]
    fn a_frame_coded_again_refines_nothing() {
        // A tenth of a still screen changes while the rest waits to be refined.
        let mut rc = RateControl::new(cbr(1920, 1080, 4_000_000, 60)).unwrap();
        code_frame(&mut rc, true, 8160, Some(200));
        for _ in 0..5 {
            code_frame(&mut rc, false, 0, Some(200));
        }
        let plan = rc.plan(false, 0);
        let mut superblocks = vec![superblock(Change::Settled, 200, 2000, 0); 510];
        superblocks[..51].fill(superblock(Change::Changed, 200, 0, 0));
        let mut coded = vec![false; 510];
        let first = pick_frame(&plan.pick, &superblocks, 0, &mut coded);
        assert!(first.refined > 0 && first.changed_mbs == 816, "{first:?}");
        let vbv = 4_000_000 / 60;
        // The refinement alone took it over: the changes keep their quantizer. Or they did.
        for (parts, finer) in [(took(vbv / 4, 2 * vbv), true), (took(2 * vbv, vbv), false)] {
            let again = rc.next_attempt(plan.target, &first, &parts).unwrap();
            let second = pick_frame(&again, &superblocks, 0, &mut coded);
            assert_eq!((second.refined, second.changed_mbs), (0, 816));
            assert!(coded.iter().enumerate().all(|(i, &c)| c == (i < 51)));
            assert_eq!(second.q == first.q, finer, "{} {}", first.q, second.q);
            // The refresh's share stays, and the scene was looked for already.
            assert!(again.refresh_cells > 0 && again.refresh_cells == plan.pick.refresh_cells);
            assert_eq!((plan.pick.scene, again.scene), (Scene::Detect, Scene::Off));
        }
    }

    /// The finest and the coarsest quantizer the next P frame may take.
    fn bounds(rc: &RateControl) -> (u8, u8) {
        match rc.clone().plan(false, 0).pick.choice {
            Choice::Regulate { best, worst, .. } => (best, worst),
            Choice::Fixed(_) => panic!("a bitrate regulates"),
        }
    }

    /// An attempt at the next frame at `q` that takes `bits` bits and does not stand.
    fn fail(rc: &mut RateControl, q: u8, bits: i64) {
        let again = rc.next_attempt(GAME_VBV, &attempt(q, 8160), &took(bits, 0));
        assert!(again.is_some(), "{q}: {bits}");
    }

    #[test]
    fn a_failed_attempt_slows_the_frames_after_it() {
        let best = |rc: &RateControl| bounds(rc).0;
        // What the next frame could take had no attempt failed.
        let free = |rc: &RateControl| {
            let finer_bits = 0;
            best(&RateControl {
                finer_bits,
                ..rc.clone()
            })
        };
        // After frames at 220 of half a VBV, one at 150 takes four, at 170, coded again, two, and
        // at 210, where it stands, half a VBV and 10,000 bits: 1/40 of the difference between the
        // last two an index.
        let half = GAME_VBV / 2;
        let bits = half + 10_000;
        let failed = || {
            let (mut rc, _) = game(200);
            for _ in 0..10 {
                take(&mut rc, false, 220, half);
            }
            assert_eq!(best(&rc), free(&rc));
            fail(&mut rc, 150, 4 * GAME_VBV);
            fail(&mut rc, 170, 2 * GAME_VBV);
            take(&mut rc, false, 210, bits);
            assert_eq!(rc.finer_bits, (2 * GAME_VBV - bits) / 40);
            rc
        };
        // The next frame goes as many indices finer as its target pays for past the last one's
        // bits, to the nearest; one over its target lets no finer one follow.
        let mut rc = failed();
        let room = rc.clone().plan(false, 0).pick.target - bits;
        for (cost, indices) in [(room / 5, 5), (room * 2 / 9, 5), (room * 2 / 9 + 10, 4)] {
            rc.finer_bits = cost;
            assert_eq!(best(&rc), 210 - indices, "{cost}");
        }
        let mut rc = failed();
        take(&mut rc, false, 206, 2 * GAME_VBV);
        assert!(best(&rc) == 206 && free(&rc) < 206);
        // A finer frame measures the cost again, the mean of the two; one that takes less, and one
        // that is no finer, halve it.
        let cost = failed().finer_bits;
        for (q, more, expected) in [
            (205, 5000, (cost + 1000) / 2),
            (209, -bits / 2, cost / 2),
            (210, bits, cost / 2),
            (215, bits, cost / 2),
        ] {
            let mut rc = failed();
            take(&mut rc, false, q, bits + more);
            assert_eq!(rc.finer_bits, expected, "{q}");
        }
        // A finer frame whose attempt only refined too much stands at its quantizer and measures
        // the cost too.
        let mut rc = failed();
        let parts = took(bits + 1, 2 * GAME_VBV);
        let again = rc.next_attempt(GAME_VBV, &attempt(205, 8160), &parts);
        assert_eq!(pick_q(&again.unwrap(), 8160), 205);
        take(&mut rc, false, 205, bits + 5000);
        assert_eq!(rc.finer_bits, (cost + 1000) / 2);
        // So frames that take no more soon go as fine as they would have.
        let mut rc = failed();
        assert!(best(&rc) > free(&rc));
        for _ in 0..8 {
            let q = best(&rc);
            take(&mut rc, false, q, bits);
        }
        assert_eq!(best(&rc), free(&rc));
        // The active worst that a full buffer lowers gives way to the limit: where an index costs
        // over half a VBV, one index finer than the last frame.
        let (mut rc, _) = game(220);
        take(&mut rc, false, 220, half);
        fail(&mut rc, 150, 40 * GAME_VBV);
        take(&mut rc, false, 219, half);
        assert_eq!(bounds(&rc), (218, 218));
        rc.finer_bits = 0;
        assert!(bounds(&rc).1 < 210, "{:?}", bounds(&rc));
        // It holds neither a frame after one that only refined nor a key frame, and a key frame and
        // a scene change end it.
        let mut rc = failed();
        let key = |rc: &RateControl| rc.clone().plan(true, 0).pick.choice;
        let mut unlimited = rc.clone();
        unlimited.finer_bits = 0;
        assert_eq!(key(&rc), key(&unlimited));
        code_frame(&mut rc, false, 0, Some(210));
        assert!(rc.finer_bits > 0 && best(&rc) == free(&rc));
        let mut rc = failed();
        take(&mut rc, true, 210, half);
        assert_eq!(best(&rc), free(&rc));
        let mut rc = failed();
        rc.scene_changed(0, 210);
        assert_eq!(best(&rc), free(&rc));
    }

    #[test]
    fn a_quantizer_does_not_freeze_after_new_content() {
        // A scroll at a low bitrate: a frame with new lines takes 3.28 VBVs at 8 indices finer than
        // the last one, which took 0.34, and still 2.25 at one index finer, for the lines and not
        // for the index. It stands at 1.21, coarser than the last one. The frames after it, without
        // new lines, go finer again.
        let vbv = |hundredths: i64| GAME_VBV * hundredths / 100;
        let mut rc = game(200).0;
        take(&mut rc, false, 161, vbv(34));
        fail(&mut rc, 153, vbv(328));
        fail(&mut rc, 160, vbv(225));
        take(&mut rc, false, 170, vbv(121));
        let mut q = 170;
        for _ in 0..4 {
            q = bounds(&rc).0;
            take(&mut rc, false, q, vbv(30));
        }
        assert!(q < 150, "{q}");
        // Nor where an index did cost more than any target leaves.
        let mut rc = game(200).0;
        take(&mut rc, false, 170, vbv(10));
        fail(&mut rc, 169, vbv(500));
        take(&mut rc, false, 170, vbv(10));
        assert_eq!(bounds(&rc).0, 170);
        for _ in 0..4 {
            take(&mut rc, false, 170, vbv(10));
        }
        assert!(bounds(&rc).0 < 170);
    }

    /// libvpx's weights at quantizer `q` for a link `behind` sixteenths of a share behind.
    fn weighed(q: u8, behind: u32, profile: Profile) -> Weights {
        let error = u64::from(cost::rdmult(q, profile)) * u64::from(16 + behind.saturating_sub(11));
        Weights {
            sad_per_bit: cost::sad_per_bit(q, profile) * (16 + 4 * behind) / 16,
            rdmult: u32::try_from(error / 16).unwrap(),
        }
    }

    #[test]
    fn a_bit_weighs_more_the_further_the_link_is_behind() {
        let zero = |behind| weighed(255, behind, Profile::Zero);
        assert_eq!(zero(0).sad_per_bit, 21);
        assert_eq!(zero(12).sad_per_bit, 84);
        assert_eq!(zero(11).rdmult, cost::rdmult(255, Profile::Zero));
        assert_eq!(zero(27).rdmult, 2 * cost::rdmult(255, Profile::Zero));
        // The heaviest at 10 bits, which the kernels take in 32.
        let heaviest = weighed(255, 96, Profile::Two);
        assert_eq!((heaviest.sad_per_bit, heaviest.rdmult), (2100, 795_000_990));
        weights_follow_the_link(Profile::Zero);
        weights_follow_the_link(Profile::Two);
    }

    fn weights_follow_the_link(profile: Profile) {
        let weighed = |q, behind| weighed(q, behind, profile);
        let base = Config {
            profile,
            ..cbr(1920, 1080, 24_000_000, 60)
        };
        // A one-frame VBV's share is 400,000 bits. After a frame at the coarsest quantizer, a link
        // that has sent all but half a share of the frames before by the next one keeps libvpx's
        // weights, games' and screens' alike; each sixteenth of a share more adds its step, up to
        // six shares. After a finer frame, they stay libvpx's however far behind the link is.
        for screen in [false, true] {
            let mut rc = RateControl::new(Config { screen, ..base }).unwrap();
            rc.q_1 = 255;
            for waiting in [-1_000_000, 0, 1000, 200_000, 224_999] {
                rc.queue = GAME_VBV + waiting;
                assert_eq!(rc.plan(false, 0).pick.coarsest, weighed(255, 0));
            }
            for behind in 1..=96 {
                rc.queue = GAME_VBV + 200_000 + 25_000 * i64::from(behind);
                assert_eq!(rc.plan(false, 0).pick.coarsest, weighed(255, behind));
                rc.queue -= 1;
                assert_eq!(rc.plan(false, 0).pick.coarsest, weighed(255, behind - 1));
            }
            rc.queue = 1 << 40;
            assert_eq!(rc.plan(false, 0).pick.coarsest, weighed(255, 96));
            rc.q_1 = 254;
            assert_eq!(rc.plan(false, 0).pick.coarsest, weighed(255, 0));
        }
        // A larger VBV lets the link fall further behind first; the weights are those of the
        // coarsest quantizer a session may take; a bitrate halved doubles what a queue is worth;
        // and at a constant quantizer nothing is behind.
        let mut rc = RateControl::new(Config {
            vbv: 3 * 400_000,
            q_range: (4, 200),
            ..base
        })
        .unwrap();
        rc.q_1 = 200;
        rc.queue = 4 * GAME_VBV - 175_001;
        assert_eq!(rc.coarsest(), weighed(200, 0));
        rc.queue += 1;
        assert_eq!(rc.coarsest(), weighed(200, 1));
        let mut rc = RateControl::new(base).unwrap();
        rc.q_1 = 255;
        rc.queue = GAME_VBV + 200_000;
        assert_eq!(rc.coarsest(), weighed(255, 0));
        rc.reconfigure(12_000_000, (60, 1), 200_000, 200_000)
            .unwrap();
        assert_eq!(rc.coarsest(), weighed(255, 24));
        let mut rc = RateControl::new(Config {
            mode: Mode::ConstantQ(255),
            ..base
        })
        .unwrap();
        take(&mut rc, true, 255, 1 << 30);
        assert_eq!(rc.plan(false, 0).pick.coarsest, weighed(255, 0));
    }

    #[test]
    fn the_link_sends_a_share_a_frame() {
        // A key frame of five shares, then frames of half a share: the link sends one a frame, also
        // of what screen content's buffer forgives, and has nothing left over for later ones.
        let mut rc = RateControl::new(cbr(1920, 1080, 24_000_000, 60)).unwrap();
        let halves = |rc: &mut RateControl| {
            take(rc, false, 200, GAME_VBV / 2);
            rc.queue * 2 / GAME_VBV
        };
        take(&mut rc, true, 200, 5 * GAME_VBV);
        assert_eq!(rc.queue, 5 * GAME_VBV);
        let queue: [i64; 11] = core::array::from_fn(|_| halves(&mut rc));
        assert_eq!(queue, [9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1]);
        // A frame replaced over the cap counts as it was sent.
        let target = rc.plan(false, 0).target;
        rc.update(&Coded {
            key: false,
            q: 200,
            effective_mbs: 8160 << 8,
            parts: None,
            coded_bytes: 10_000_000,
            sent_bytes: 1000,
            target,
        });
        assert_eq!(rc.queue, 8000);
    }

    #[test]
    fn a_stream_past_its_bitrate_at_the_coarsest_quantizer_keeps_up() {
        // Minecraft's P frames at 1080p60 and quantizer 255 take 38,833 bits; each sixteenth of a
        // share behind took about a 32nd off them. At 2, 1 and 0.6 Mbps the link would fall behind
        // by a sixth of a share a frame, 1.3 and 2.9. With the weights, what it has left to send
        // when a frame comes settles under 1, 2.5 and 3.5 shares, and every frame takes one.
        for screen in [false, true] {
            for (kbps, most) in [(2000, 16), (1000, 40), (600, 56)] {
                let mut rc = RateControl::new(Config {
                    screen,
                    ..cbr(1920, 1080, kbps * 1000, 60)
                })
                .unwrap();
                let share = rc.avg_frame_bandwidth;
                take(&mut rc, true, 255, 70_000);
                for frame in 0..600 {
                    let weights = rc.plan(false, 0).pick.coarsest;
                    let behind = (0..=96)
                        .find(|&b| weighed(255, b, Profile::Zero) == weights)
                        .unwrap();
                    let bits = (0..behind).fold(38_833, |bits, _| bits * 31 / 32);
                    take(&mut rc, false, 255, bits);
                    if frame >= 300 {
                        let waiting = (rc.queue - share) * 16 / share;
                        assert!(waiting < most, "{kbps} {frame}: {waiting}");
                        assert!((bits - share).abs() * 16 < share, "{kbps} {frame}: {bits}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_10_bit_streams_rules_read_10_bit_steps() {
        // At fine indices a 10-bit step is under four 8-bit ones, so the model puts a frame at 50
        // 12% higher. A rule on the other depth's steps would still hold a bitrate, by a factor
        // wrong everywhere else.
        let model = |key: bool, q: u8| f64::from(bits_per_mb(key, q, 1.0, Profile::Two));
        let shares = model(false, 50) / f64::from(bits_per_mb(false, 50, 1.0, Profile::Zero));
        assert!((1.10..1.13).contains(&shares), "{shares}");
        let config = Config {
            profile: Profile::Two,
            q_range: (46, 255),
            ..cbr(1920, 1080, 200_000_000, 60)
        };
        let mut rc = RateControl::new(config).unwrap();
        let frame = |per_mb: f64| round(per_mb * 8160.0) >> BPER_MB_NORMBITS;
        // Frames of the model's own size leave the factors, a refreshed part weighed in.
        take(&mut rc, true, 50, frame(model(true, 50)));
        take(&mut rc, false, 50, frame(model(false, 50)));
        rc.refreshed(6120, 8160, 46);
        let weighed_in = 0.25 * model(false, 50) + 0.75 * model(false, 46);
        take(&mut rc, false, 50, frame(weighed_in));
        for key in [true, false] {
            assert!((rc.factor(key) - 1.0).abs() < 1e-12, "{}", rc.factor(key));
        }
        // What the pick reads.
        rc.refreshed(0, 0, 0);
        let pick = rc.plan(false, 0).pick;
        assert_eq!(pick.profile, Profile::Two);
        assert_eq!(pick.bits_per_mb, table(false, 1.0, Profile::Two));
        assert_eq!(pick.refresh_q[100], refresh_q(100, 46, 255, Profile::Two));
        assert_eq!(
            pick.coarsest,
            Weights {
                sad_per_bit: cost::sad_per_bit(255, Profile::Two),
                rdmult: cost::rdmult(255, Profile::Two),
            }
        );
        // After a scene change at 50, the factor predicts a frame's share there.
        rc.factors.set(false, 0.75);
        rc.scene_changed(0, 50);
        let wanted = rc.avg_frame_bandwidth as f64 / frame(model(false, 50)) as f64;
        let factor = rc.factor(false);
        assert!((factor / wanted - 1.0).abs() < 0.01, "{factor} {wanted}");
        // A frame coded again falls with the square of the model's bits, to the finest quantizer
        // that fits, whose own prices put its changed macroblocks at the target.
        let took = took(4 * rc.maximum, 0);
        rc.q_1 = 46;
        let again = rc
            .next_attempt(rc.maximum, &attempt(50, 8160), &took)
            .unwrap();
        let next = pick_q(&again, 8160);
        let at = |q: u8| 4.0 * (model(false, q) / model(false, 50)).powi(2);
        assert!(at(next) <= 1.0 && at(next - 1) > 1.0, "{next}");
        assert_eq!(again.profile, Profile::Two);
        let price = |q: u8| f64::from(again.bits_per_mb[usize::from(q)]);
        assert!((price(50) / price(next) - model(false, 50) / model(false, next)).abs() < 1e-3);
        assert!((frame(price(next)) - again.target).abs() <= again.target / 1000);
        // A game's full buffer pays for a seventh sixth of the ambient quantizer's bits.
        for ambient in 50..=100 {
            let mut game = RateControl::new(Config {
                screen: false,
                ..config
            })
            .unwrap();
            game.avg_q.set(false, ambient);
            game.frames = 100;
            let worst = clamp_q(game.active_worst(game.maximum));
            let paid = 7.0 / 6.0 * model(false, ambient);
            assert!(
                model(false, worst) <= paid && model(false, worst - 1) > paid - 1.0,
                "{ambient} {worst}"
            );
        }
        // A small format's key frame goes to three quarters of its quantizer's step.
        let mut small = RateControl::new(Config {
            profile: Profile::Two,
            q_range: (1, 255),
            ..cbr(352, 288, 1_000_000, 30)
        })
        .unwrap();
        take(&mut small, true, 150, 1000);
        small.avg_q.set(true, 150);
        let ac = |q: u8| step_at(steps(Profile::Two)[1], usize::from(q));
        let (best, _) = small.bounds(true, small.optimal);
        assert!(
            4 * ac(best) >= 3 * ac(70) && 4 * ac(best - 1) < 3 * ac(70),
            "{best}"
        );
    }

    #[test]
    fn a_frame_coded_again_keeps_its_weights() {
        let (mut rc, plan) = game(255);
        rc.queue = 2 * GAME_VBV;
        let weights = rc.plan(false, 0).pick.coarsest;
        assert_eq!(weights, weighed(255, 8, Profile::Zero));
        let again = rc.next_attempt(plan.target, &attempt(180, 8160), &took(4 * GAME_VBV, 0));
        assert_eq!(again.unwrap().coarsest, weights);
    }

    #[test]
    fn the_residual_model_is_libvpxs() {
        // vp9_model_rd_from_var_lapndz by hand: a squared error of 4096 over 2^12 samples at step
        // 1 is a normalized square of (2^22 + 2048) / 4096 = 1024, between the table's 992 (index
        // 40) and 1120, a quarter of the way: 2084 x 0.75 + 2001 x 0.25 = 2063 Q10 bits a sample,
        // (2063 << 12 + 1) >> 1 = 4,225,024 in 1/512 bits.
        assert_eq!(residual_rate(4096, 12, 1), 4_225_024);
        assert_eq!(residual_rate(0, 12, 50), 0);
        // Fewer bits at a coarser step, more for a larger error, none past the largest square.
        assert!(residual_rate(1 << 20, 12, 20) > residual_rate(1 << 20, 12, 40));
        assert!(residual_rate(1 << 22, 12, 20) > residual_rate(1 << 20, 12, 20));
        assert_eq!(residual_rate(1, 12, 228), 0);
        // libvpx's step: the AC quantizer over 8, at least 1.
        assert_eq!(residual_step(255, Profile::Zero), 228);
        assert_eq!(residual_step(0, Profile::Zero), 1);
        assert_eq!(residual_step(255, Profile::Two), 914);
        assert_eq!(residual_step(0, Profile::Two), 1);
        // A superblock's bits: luma over its cells x 64 samples and each chroma plane over cells
        // x 16, in bits.
        let sb = Superblock {
            sse: [4096 * 4, 0, 0],
            ..superblock(Change::Settled, 200, 0, 0)
        };
        let expected = residual_rate(4096 * 4, 12, residual_step(100, Profile::Zero)) / 512;
        assert_eq!(u64::from(residual_bits(&sb, 100, Profile::Zero)), expected);
        let half = Superblock { cells: 32, ..sb };
        let expected = residual_rate(4096 * 4, 11, residual_step(100, Profile::Zero)) / 512;
        assert_eq!(
            u64::from(residual_bits(&half, 100, Profile::Zero)),
            expected
        );
    }

    #[test]
    fn a_refinement_costs_at_least_its_residual_model() {
        // The same content prices alike at both depths, its squared errors 16 times as large at 10
        // bits.
        let eight = residual_model_prices(Profile::Zero, 1);
        let ten = residual_model_prices(Profile::Two, 16);
        assert!(ten.abs_diff(eight) * 50 < eight, "{eight} {ten}");
    }

    /// Checks the refinement of superblocks of `profile` whose squared errors are `errors` times
    /// 8-bit ones, and returns the model's price of one.
    fn residual_model_prices(profile: Profile, errors: u32) -> u32 {
        // A history that coded nothing prices a refinement at its re-coding alone; the residual's
        // model, weighted and outside the factor, sets the least it costs. A re-coding at its own
        // quantizer keeps its price, and so does a superblock whose history prices more.
        let pick = Pick {
            bits_per_mb: table(false, 1.0, profile),
            refinement_scale: 1 << 15,
            target: 0,
            choice: Choice::Regulate {
                best: 120,
                worst: 120,
                window: None,
                range: (1, 255),
                beyond_worst: false,
            },
            cap: i64::MAX,
            refresh_cells: 0,
            refresh_q: [0; 256],
            scene: Scene::Off,
            coarsest: Weights::default(),
            profile,
        };
        let tiny = Superblock {
            sse: [3_000_000, 200_000, 200_000].map(|sse| sse * errors),
            ..superblock(Change::Settled, 200, 40, 0)
        };
        let model = residual_price(&tiny, 120, profile);
        assert!(model > 100, "{model}");
        assert_eq!(
            model,
            u32::try_from((u64::from(residual_bits(&tiny, 120, profile)) * 27_525) >> 16).unwrap()
        );
        assert_eq!(refinement_bits(&pick, &tiny, 120), 0);
        assert_eq!(refinement_cost(&pick, &tiny, 120), model + 80);
        assert_eq!(residual_price(&tiny, 200, profile), 0);
        let rich = Superblock {
            history: History {
                bits: 200_000,
                from_q: 0,
            },
            ..tiny
        };
        let history = scaled_refinement(&pick, refinement_bits(&pick, &rich, 120));
        assert!(history > model, "{history} {model}");
        assert_eq!(refinement_cost(&pick, &rich, 120), history + 80);
        // The pick counts each refined superblock's bits on the side that priced it.
        let superblocks = [tiny, rich, superblock(Change::Changed, 200, 0, 0)];
        let mut coded = [false; 3];
        let unbounded = Pick {
            target: 10_000_000,
            ..pick
        };
        let picked = pick_frame(&unbounded, &superblocks, 0, &mut coded);
        assert!(coded[0] && coded[1], "{coded:?}");
        assert_eq!(picked.model_bits, residual_price(&tiny, picked.q, profile));
        assert_eq!(
            picked.refinement_bits,
            refinement_bits(&pick, &rich, picked.q)
        );
        model
    }

    #[test]
    fn the_refinement_factor_learns_where_its_history_prices() {
        // A frame whose refinement the model priced more than the history leaves the factor; one
        // whose history part is the larger corrects it by the whole price, the model's part
        // included.
        let mut rc = at_q_120(true);
        let factor = rc.refinement_factor();
        let parts = Parts {
            refinement_bits: 1_000,
            recoded_mbs: 10,
            model_bits: 5_000,
            ..Parts::default()
        };
        rc.correct_refinement(&parts, 20_000, 10_000);
        assert!((rc.refinement_factor() - factor).abs() < 1e-12);
        let parts = Parts {
            refinement_bits: 10_000,
            recoded_mbs: 10,
            model_bits: 2_000,
            ..Parts::default()
        };
        let projected = trunc(10_000.0 * factor) + 2_000 + 50;
        let mut expected = (factor, rc.refinement_damped);
        expected.0 = correct(expected.0, &mut expected.1, projected, 30_000).0;
        rc.correct_refinement(&parts, 30_000, 10_000);
        assert!((rc.refinement_factor() - expected.0).abs() < 1e-12);
    }

    #[test]
    fn the_refinement_factor_learns_where_the_budget_is_in_play() {
        // A frame whose refinement was priced under half its target, the small last step of a
        // refinement, leaves the factor; one priced at half its target corrects it (D271).
        let mut rc = at_q_120(true);
        let factor = rc.refinement_factor();
        let parts = Parts {
            refinement_bits: 10_000,
            recoded_mbs: 10,
            ..Parts::default()
        };
        let projected = trunc(10_000.0 * factor) + 50;
        rc.correct_refinement(&parts, projected / 2, 2 * projected + 2);
        assert!((rc.refinement_factor() - factor).abs() < 1e-12);
        let mut expected = (factor, rc.refinement_damped);
        expected.0 = correct(expected.0, &mut expected.1, projected, projected / 2).0;
        rc.correct_refinement(&parts, projected / 2, 2 * projected);
        assert!(
            (rc.refinement_factor() - expected.0).abs() < 1e-12 && expected.0 < factor,
            "{} from {factor}",
            rc.refinement_factor()
        );
    }

    /// Frames of HDR's size start a stream with the bits SDR's do (D335): each frame comes out at
    /// what the model gives its quantizer, in HDR at [`HDR_SIZE`] of it, and the first frames of
    /// both take as much.
    #[test]
    fn hdr_starts_from_its_own_sizes() {
        for mbps in [12, 20, 50, 100] {
            let starts = [false, true].map(|hdr| {
                let mut rc = RateControl::new(Config {
                    profile: Profile::Two,
                    q_range: (24, 255),
                    screen: false,
                    hdr,
                    ..cbr(1920, 1080, mbps * 1_000_000, 60)
                })
                .unwrap();
                let size = if hdr { HDR_SIZE } else { 1.0 };
                [0..1, 1..4, 4..12].map(|frames| {
                    let bits = frames.map(|n| {
                        let key = n == 0;
                        let plan = rc.plan(key, 0);
                        let q = pick_q(&plan.pick, 8160);
                        let per_mb = i64::from(bits_per_mb(key, q, size, Profile::Two));
                        let bytes =
                            u64::try_from((per_mb * 8160) >> BPER_MB_NORMBITS >> 3).unwrap();
                        rc.update(&Coded {
                            key,
                            q,
                            effective_mbs: 8160 << 8,
                            parts: None,
                            coded_bytes: bytes,
                            sent_bytes: bytes,
                            target: plan.target,
                        });
                        bytes
                    });
                    bits.sum::<u64>() as f64
                })
            });
            for (sdr, hdr) in starts[0].iter().zip(&starts[1]) {
                assert!((hdr / sdr - 1.0).abs() < 0.1, "{mbps} Mbps: {starts:?}");
            }
        }
        // SDR's averages start at the worst, wherever it is.
        for profile in [Profile::Zero, Profile::Two] {
            for worst in 1..=255 {
                let rc = RateControl::new(Config {
                    profile,
                    q_range: (1, worst),
                    ..cbr(1920, 1080, 20_000_000, 60)
                })
                .unwrap();
                assert_eq!((rc.avg_q.key, rc.avg_q.inter), (worst, worst));
            }
        }
    }

    #[test]
    fn configurations_out_of_range_are_refused() {
        let good = cbr(64, 64, 1_000_000, 30);
        assert!(RateControl::new(good).is_ok());
        type Change = fn(&mut Config);
        let cases: [(&str, Change); 8] = [
            ("size", |c| c.width = 0),
            ("frame_rate", |c| c.frame_rate = (30, 0)),
            ("q_range", |c| c.q_range = (0, 255)),
            ("q_range", |c| c.q_range = (100, 99)),
            ("cap", |c| c.cap = 0),
            ("bitrate", |c| c.mode = Mode::Cbr { bitrate: 0 }),
            ("vbv", |c| c.vbv = 0),
            ("vbv_initial", |c| c.vbv_initial = c.vbv + 1),
        ];
        for (field, change) in cases {
            let mut config = good;
            change(&mut config);
            assert_eq!(RateControl::new(config).unwrap_err(), ConfigError(field));
        }
        let mut config = good;
        config.mode = Mode::ConstantQ(0);
        assert_eq!(RateControl::new(config).unwrap_err(), ConfigError("q"));
        config.mode = Mode::ConstantQ(100);
        config.vbv = 0;
        assert!(RateControl::new(config).is_ok());
    }
}
