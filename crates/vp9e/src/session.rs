//! An encoding session: pictures in, VP9 frames out, on one GPU.
//!
//! [`Session::encode`] takes a picture in host memory, records the whole frame for the GPU in one
//! submission and returns a [`Ticket`] at once. [`Session::lock`] waits for that frame and gives
//! its bytes in place, in host-visible memory the session owns; they stay there, and the frame's
//! slot stays taken, until the [`Output`] is dropped. A session has a fixed number of slots, the
//! frames in flight: encoding while every slot is taken fails with [`Error::Busy`].
//!
//! Frames are of 8 bits a sample or, in profile 2, of 10 ([`SessionParams::profile`]), coded alike,
//! and those of 10 bits SDR or HDR ([`Color`]).
//!
//! Encoding and locking may run on different threads. Each slot owns everything its frame writes:
//! its upload, source picture, coded blocks, motion search, coded tiles and the staging memory
//! their parameters go through. A frame reads only the previous slot's source, reconstruction and
//! blocks, which the GPU, running submissions in order, has finished before it starts.
//!
//! The first frame, and any frame asked for, is a key frame; the others are P frames predicting
//! from the frame before, every block decided on the GPU from its motion search, with static
//! superblocks ([`crate::statics`]). After the application reports frames its viewer lost
//! ([`Session::invalidate`]), the next one predicts from an older frame instead, which the session
//! has kept for that ([`crate::recovery`]). Each frame's quantizer comes from the session's rate
//! control ([`crate::rate`]), which learns each frame's size when the frame is locked: a stream
//! depends on the order of the calls that make it, never on how fast the GPU is. A key frame's
//! quantizer is chosen on the host; a P frame's on the GPU, over the macroblocks of the superblocks
//! that changed, once the frame's change detection has found them ([`crate::pick`], D38). What the
//! change leaves of the frame's target refines unchanged superblocks last coded at a coarser
//! quantizer, coarsest first (D41, D45). For screen content a P frame that changes most of its
//! macroblocks also refreshes a rotating share of its changed superblocks at a finer quantizer, in
//! the refresh segment, as libvpx's cyclic refresh does (D137); the host writes that segment's
//! quantizer delta and the segment tree's probability into the header once the frame is done.
//!
//! A P frame that comes out over one and a half times the VBV would reach its viewer late, so
//! [`Session::lock`] codes it again, coarser, until it does not ([`FrameInfo::coded_again`], D279):
//! at the quantizer its own size says fits, from the same motion search, with what the last
//! attempt left in the static map undone. Only a frame that is the last one encoded: a later one
//! would predict from the attempt before.
//!
//! No frame comes out larger than the session's cap on frame size (D39): one that would is
//! replaced, a P frame by a frame that shows the previous one again, a key frame by a flat grey
//! key frame, and the GPU puts the state later frames read back as the decoder has it
//! ([`crate::replace`]).
//!
//! A session made on an application's Direct3D 11 device ([`Session::with_d3d11`]) also takes
//! textures of its adapter, registered once ([`Session::register_input`]), BGRA8 ones or, in HDR,
//! half-float and HDR10 ones: each frame copies its texture into device memory, after waiting on
//! the GPU for the application's fence, and sets a fence of the session's on the device once done
//! ([`Session::completion_event`]).

#[cfg(windows)]
use core::ffi::c_void;
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

use vp9e_core::WriteError;
use vp9e_core::bits::BitWriter;
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::cost;
use vp9e_core::frame::{Frame, write_uncompressed_header};
pub use vp9e_core::header::Profile;
use vp9e_core::header::write_show_existing;
use vp9e_core::header::{
    ColorConfig, ColorSpace, FrameHeader, FrameType, InterParams, InterpFilter, LoopFilter,
    LoopFilterDeltas, Quantization, RefSlot, Segmentation, TileLayout, tile_cols_log2_range,
};
use vp9e_core::loopfilter::{Deltas, levels};
use vp9e_core::modes::{BlockInfo, InterMode, IntraMode, Mv, Prediction, RefFrame};
use vp9e_core::probs::FrameContext;
use vp9e_core::quant::quantizer;
use vp9e_core::rate::{
    Choice, Coded, FramePick, History, Parts, Pick, RateControl, Scene, pick_q, refresh_q,
};
use vp9e_gpu::{Gpu, GpuBuffer, Memory, TextureFormat};
use vp9e_kernels::loop_filter::Levels;
use vp9e_kernels::rate_pick::Picked;

use crate::codec::Codec;
use crate::entropy::{EntropyCoder, EntropyFrame, EntropyOutput, HEADER_ROOM, byte_room};
use crate::estimate::SceneEstimate;
use crate::frame::{Decisions, FrameOutput};
use crate::inter::{InterCoder, InterFrameParams, Merge};
use crate::intra::kernel_quantizer;
use crate::intra::partition;
use crate::intra::{IntraCoder, IntraFrameParams};
use crate::loopfilter::{FilterParams, FrameFilter};
use crate::motion::{MotionOutput, MotionParams, MotionSearch, SearchDepth};
use crate::pick::{PickOutput, QuantizerPick, Table};
use crate::rate::{Rate, RateChange, RateMode};
use crate::recovery::{Base, Chain, KEPT, Kept, Sent};
use crate::replace::{FrameReplace, Restore, copy, fill, grey};
use crate::source::{
    Converter, GpuPicture, HdrConverter, HdrFormat, P010Converter, nv12_layout, p010_layout,
    packed_bytes, sample_bytes,
};
use crate::statics::{
    ChangeDetector, PLAIN_TREE_PROB, REFRESH_SEGMENT, REFRESH_TREE_PROB, StaticMap, segmentation,
};

/// The transform mode of a frame: the largest its blocks allow, up to 32x32, on key frames; on P
/// frames each block's own (TX_MODE_SELECT), which the inter coder chooses: 4x4 where the
/// block's source is mostly screen-like (few distinct values, as text and interface are), 8x8
/// elsewhere. A P frame's residual coded in 8x8 transforms took 6-37% fewer bits for the same
/// quality than in its blocks' largest on every kind of content measured, and screen content
/// takes 10-20% fewer again in 4x4, where games and video lose (D107). A block of 32x32 or 64x64
/// whose residual is not worth coding takes its largest where its average colour is corrected.
pub fn tx_mode(key: bool) -> TxMode {
    if key {
        TxMode::Allow32x32
    } else {
        TxMode::Select
    }
}

/// The P frames' interpolation filter.
const FILTER: InterpFilter = InterpFilter::Regular;

/// P frames code vectors in quarter samples: blocks choose their vectors side by side, before the
/// candidates that decide whether a NEWMV vector may keep an eighth are final.
const HIGH_PRECISION_MV: bool = false;

/// What P frames' merges of 16x16 blocks into 32x32 and 64x64 blocks must save ([`Merge`]): of 16
/// to 64 bits, these gained the most on games, scrolling and pans without costing text, desktops
/// or video (D89).
const MERGE: Merge = Merge {
    bits32: 48,
    bits64: 32,
};

/// The timestamps a frame records: before and after each of its six stages.
const TIMESTAMPS: usize = 7;

/// The largest frame width and height a session takes, the format's own limit.
pub const MAX_DIMENSION: usize = 65536;

/// The most frames a session keeps in flight.
pub const MAX_FRAMES_IN_FLIGHT: usize = 16;

/// Why a session call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The GPU failed.
    Gpu(vp9e_gpu::Error),
    /// A header could not be written.
    Header(WriteError),
    /// The runtime has no device at that index, or its driver is not installed.
    NoDevice,
    /// The session's parameters are out of range ([`SessionParams`]).
    InvalidParams,
    /// The picture is not of the session's size, or its rows do not fit its slices.
    InvalidInput,
    /// Every slot holds a frame not yet locked and dropped.
    Busy,
    /// The ticket is not a frame waiting to be locked or, to [`Session::unlock`], a frame locked
    /// by [`Session::lock_raw`], or, to [`Session::invalidate`], a frame encoded.
    UnknownTicket,
    /// The frame was not done within the time given; it may be locked again.
    Timeout,
    /// The session does not take this input: a picture of another bit depth or colour than its
    /// frames, a P010 picture to scale down, a texture of a format it has no pictures of, or a
    /// texture in a session not made on a Direct3D 11 device.
    Unsupported,
    /// The input is not a texture registered with the session.
    UnknownInput,
    /// A Direct3D 11 call failed with this HRESULT.
    Direct3d(i32),
    /// A call into the kernel's graphics thunks failed with this NTSTATUS.
    Kernel(i32),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(e) => write!(f, "the GPU failed: {e}"),
            Self::Header(e) => write!(f, "a header could not be written: {e}"),
            Self::NoDevice => f.write_str("no such device, or its driver is not installed"),
            Self::InvalidParams => f.write_str("the session parameters are out of range"),
            Self::InvalidInput => {
                f.write_str("the picture is not of the session's size, or its rows do not fit")
            }
            Self::Busy => f.write_str("every frame in flight is taken"),
            Self::UnknownTicket => f.write_str(
                "no frame of that ticket is waiting to be locked, locked to unlock, or encoded",
            ),
            Self::Timeout => f.write_str("the frame was not done in time"),
            Self::Unsupported => f.write_str("the session does not take this input"),
            Self::UnknownInput => f.write_str("no texture is registered as that input"),
            Self::Direct3d(hr) => write!(
                f,
                "Direct3D 11 failed with HRESULT {:#010x}",
                u32::from_ne_bytes(hr.to_ne_bytes())
            ),
            Self::Kernel(status) => write!(
                f,
                "a kernel graphics call failed with NTSTATUS {:#010x}",
                u32::from_ne_bytes(status.to_ne_bytes())
            ),
        }
    }
}

impl From<vp9e_gpu::Error> for Error {
    fn from(e: vp9e_gpu::Error) -> Self {
        Self::Gpu(e)
    }
}

impl From<WriteError> for Error {
    fn from(e: WriteError) -> Self {
        Self::Header(e)
    }
}

/// What a session codes, fixed for its life but for what [`Session::reconfigure`] changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionParams {
    /// The frame size, 1 to [`MAX_DIMENSION`] each way.
    pub width: usize,
    pub height: usize,
    /// The bitstream profile, by the frames' bit depth: [`Profile::Zero`] of 8 bits, coded from
    /// NV12 and BGRA8 pictures, or [`Profile::Two`] of 10, coded from P010 pictures of the frame
    /// size and, in HDR, from those of [`Color::Bt2020Pq`]. A bitrate's finest quantizer index
    /// should then be [`crate::rate::DEFAULT_MIN_Q_10`] or coarser, in HDR
    /// [`crate::rate::DEFAULT_MIN_Q_HDR`].
    pub profile: Profile,
    pub color: Color,
    /// The size of the pictures [`Session::encode`] takes, where larger than the frame size, up
    /// to [`MAX_DIMENSION`] each way: each is scaled down to the frame size on the GPU before it
    /// is converted, by area averaging (each pixel the mean of the input's over the area it
    /// covers; NV12's luma and chroma planes apart; vp9e-ref's `color::scale_down`; an HDR
    /// picture's light, `hdr::scale_hdr`). P010 pictures are not scaled, so 10-bit frames in SDR
    /// take none but theirs. `None` takes pictures of the frame size.
    pub input_size: Option<(usize, usize)>,
    /// How frames get their quantizer; lossless coding is not supported.
    pub rate: Rate,
    pub preset: Preset,
    pub tuning: Tuning,
    pub content: Content,
    /// How many frames may be encoded and not yet dropped at once, 2 to [`MAX_FRAMES_IN_FLIGHT`].
    pub frames_in_flight: usize,
    /// Read every frame's reconstruction and blocks back with it, for checks
    /// ([`Output::readback`]). It costs a copy of each, and host memory to hold it.
    pub readback: bool,
}

impl SessionParams {
    /// Frames of `width` by `height` at `rate`, of 8 bits in BT.709, with the default preset,
    /// tuning and content, two frames in flight and nothing read back.
    pub fn new(width: usize, height: usize, rate: Rate) -> Self {
        Self {
            width,
            height,
            profile: Profile::Zero,
            color: Color::default(),
            input_size: None,
            rate,
            preset: Preset::default(),
            tuning: Tuning::default(),
            content: Content::default(),
            frames_in_flight: 2,
            readback: false,
        }
    }

    /// The size of the pictures [`Session::encode`] takes: [`Self::input_size`], or the frame size.
    pub fn input(&self) -> (usize, usize) {
        self.input_size.unwrap_or((self.width, self.height))
    }
}

/// The colour of a session's frames, which every picture it takes comes in or is converted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Color {
    /// SDR: BT.709, limited range.
    #[default]
    Bt709,
    /// HDR, of 10-bit frames only: BT.2020 with PQ (SMPTE ST 2084), limited range, as HDR10 has
    /// it. The bitstream names BT.2020's matrix alone: its primaries and PQ reach a viewer beside
    /// the stream.
    Bt2020Pq,
}

/// Speed against quality, NVENC's way: P1 the fastest to P7 the best (D8, D292, D295). P1 to P3
/// search vectors less deeply than P4, the default: P3 leaves out the half-size refinement, P2
/// also refines to half samples only, and P1 keeps whole samples within +-32 samples and searches
/// no windows beyond. P4 lets the blocks choose their vectors in six rounds, not four. P5 to P7
/// code as P4 does for now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Preset {
    P1,
    P2,
    P3,
    #[default]
    P4,
    P5,
    P6,
    P7,
}

impl Preset {
    /// How deep the preset's motion search goes, and in how many rounds its blocks choose their
    /// vectors.
    pub(crate) fn search(self) -> (SearchDepth, u32) {
        let fast = SearchDepth {
            half_size: false,
            ..SearchDepth::FULL
        };
        match self {
            Self::P1 => (
                SearchDepth {
                    reach: 8,
                    finest: 8,
                    windows: false,
                    ..fast
                },
                4,
            ),
            Self::P2 => (SearchDepth { finest: 4, ..fast }, 4),
            Self::P3 => (fast, 4),
            Self::P4 | Self::P5 | Self::P6 | Self::P7 => (SearchDepth::FULL, 6),
        }
    }
}

/// The latency a session is tuned for, NVENC's tuning (D8). It changes nothing yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Tuning {
    LowLatency,
    #[default]
    UltraLowLatency,
}

/// What the frames show (D8): screen content takes libvpx's rate control for screen content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Content {
    /// Games and video.
    #[default]
    Default,
    Screen,
}

/// A picture of the session's input size ([`SessionParams::input`]).
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Picture<'a> {
    /// NV12: rows of luma, `luma_pitch` bytes apart, then rows of interleaved U and V samples,
    /// one pair per two luma samples, `uv_pitch` bytes apart. The last row of each need only be
    /// as long as its samples.
    Nv12 {
        luma: &'a [u8],
        luma_pitch: usize,
        uv: &'a [u8],
        uv_pitch: usize,
    },
    /// P010: NV12's planes with samples of 16 bits, little-endian, whose upper ten bits count, in
    /// the session's colour. Pitches are in bytes.
    P010 {
        luma: &'a [u8],
        luma_pitch: usize,
        uv: &'a [u8],
        uv_pitch: usize,
    },
    /// BGRA8, `pitch` bytes per row, converted to BT.709 studio range.
    Bgra { pixels: &'a [u8], pitch: usize },
    /// scRGB in half floats (`DXGI_FORMAT_R16G16B16A16_FLOAT`), what Windows gives an HDR desktop
    /// in, `pitch` bytes per row: R, G, B and A of linear light in BT.709's primaries, 1.0 at 80
    /// nits, negative where a colour lies outside them. Converted to [`Color::Bt2020Pq`], light
    /// past 10,000 nits held to them and a NaN taken as black.
    Rgba16f { pixels: &'a [u8], pitch: usize },
    /// HDR10's pixels (`DXGI_FORMAT_R10G10B10A2_UNORM`), `pitch` bytes per row: PQ in BT.2020's
    /// primaries, full range. Converted to [`Color::Bt2020Pq`].
    Rgb10a2 { pixels: &'a [u8], pitch: usize },
    /// A texture registered with the session ([`Session::register_input`]), converted like the
    /// picture of its format: `Bgra`, `Rgba16f` or `Rgb10a2`. The session waits on the GPU for the
    /// application's fence to reach `wait` before reading it; zero waits for nothing. The texture
    /// stays in use until the frame is done.
    Texture { input: InputId, wait: u64 },
}

/// A texture registered with a session as an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputId(pub u32);

/// A frame to encode.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    pub picture: Picture<'a>,
    /// The application's time for the frame, given back with its output. In ticks of the rate
    /// control's `ticks_per_second`, when that is set: the rate control follows the frame rate by
    /// it.
    pub timestamp: u64,
    /// Code a key frame.
    pub force_key: bool,
}

/// An encoded frame, by the order it was encoded in from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ticket(pub u64);

/// GPU time of each stage of a frame, in nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimes {
    /// The picture's conversion into the source.
    pub convert: u64,
    /// The search for static superblocks, and any copy of a frame kept for recovery.
    pub detect: u64,
    pub search: u64,
    /// Mode decision, prediction and residual coding.
    pub code: u64,
    pub filter: u64,
    /// Entropy coding and gathering the tiles.
    pub entropy: u64,
}

impl core::ops::AddAssign for StageTimes {
    fn add_assign(&mut self, other: Self) {
        self.convert += other.convert;
        self.detect += other.detect;
        self.search += other.search;
        self.code += other.code;
        self.filter += other.filter;
        self.entropy += other.entropy;
    }
}

/// What a frame is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    pub ticket: Ticket,
    /// The frame this one predicts from, which a decoder must have decoded first: the one before
    /// it, an older one after lost frames ([`Session::invalidate`]), or, for a key frame, itself.
    pub reference: Ticket,
    pub key: bool,
    pub base_q_idx: u8,
    /// The frame came out over the session's cap on frame size, or past the entropy coder's room,
    /// and its bytes are its replacement: a frame that shows the previous one again, or for a key
    /// frame a flat grey key frame. The rest describes the frame as it was coded.
    pub replaced: bool,
    /// The frame left something to gain from the same picture (D11, D41): superblocks it coded,
    /// which may not have settled, or last coded at a quantizer the rate control may still lower.
    /// Encoding the picture again refines it within the bitrate, so a capture that sends only
    /// changed frames sends its last one again while this holds. Every key frame and replaced
    /// frame sets it.
    pub refinement_pending: bool,
    /// The frame came out over one and a half times the VBV and was coded again, at a coarser
    /// quantizer (D279). The rest describes its last attempt.
    pub coded_again: bool,
    /// The input's timestamp.
    pub timestamp: u64,
    /// All its attempts' together, where the frame was coded again.
    pub times: StageTimes,
}

/// A frame's reconstruction and blocks as the GPU left them, for checks.
#[derive(Debug, Clone, Copy)]
pub struct Readback<'a> {
    /// The frame's header.
    pub header: FrameHeader,
    /// The loop filtered reconstruction's planes, padded to 64 luma samples, `strides[p]` bytes
    /// a row: a byte a sample, or at 10 bits a little-endian 16-bit word.
    pub recon: [&'a [u8]; 3],
    pub strides: [usize; 3],
    /// Each plane's coefficient levels, a little-endian 32-bit integer per sample position.
    pub levels: [&'a [u8]; 3],
    /// The mode-info cells and their motion vectors, a little-endian 32-bit word each per 8x8,
    /// as [`crate::frame::block_info`] reads them.
    pub cells: &'a [u8],
    pub mvs: &'a [u8],
}

/// An encoded frame locked by [`Session::lock_raw`], held in its slot until [`Session::unlock`].
#[derive(Debug, Clone, Copy)]
pub struct RawOutput {
    pub info: FrameInfo,
    /// The frame, as a decoder takes it, in the session's memory. It may be read until the frame
    /// is unlocked or the session dropped.
    pub bytes: *const [u8],
}

/// An encoded frame, held in its slot until dropped.
pub struct Output<'a, G: Gpu> {
    session: &'a Session<G>,
    slot: usize,
    info: FrameInfo,
    bytes: &'a [u8],
}

impl<G: Gpu> std::fmt::Debug for Output<'_, G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Output")
            .field("info", &self.info)
            .field("bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl<G: Gpu> Output<'_, G> {
    /// The frame, as a decoder takes it.
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }

    pub fn info(&self) -> &FrameInfo {
        &self.info
    }

    /// The frame's reconstruction and blocks, if the session reads them back.
    pub fn readback<'s>(&'s self) -> Result<Option<Readback<'s>>, Error> {
        let Some(slot) = self.session.slots.get(self.slot) else {
            return Err(Error::UnknownTicket);
        };
        let (Some(buffers), Some(header)) = (&slot.readback, slot.header()) else {
            return Ok(None);
        };
        // SAFETY: the slot is locked, so no GPU work in flight or recorded writes its buffers
        // while the output, and so the slices, live.
        let view = |b: &'s G::Buffer| -> Result<&'s [u8], vp9e_gpu::Error> {
            unsafe { b.host_bytes(0, b.size()) }
        };
        Ok(Some(Readback {
            header,
            recon: [
                view(&buffers.recon[0])?,
                view(&buffers.recon[1])?,
                view(&buffers.recon[2])?,
            ],
            strides: slot
                .out
                .recon
                .strides()
                .map(|samples| samples * sample_bytes(header.profile)),
            levels: [
                view(&buffers.levels[0])?,
                view(&buffers.levels[1])?,
                view(&buffers.levels[2])?,
            ],
            cells: view(&buffers.cells)?,
            mvs: view(&buffers.mvs)?,
        }))
    }
}

impl<G: Gpu> Drop for Output<'_, G> {
    fn drop(&mut self) {
        if let Some(slot) = self.session.slots.get(self.slot) {
            *slot.state() = SlotState::Free;
        }
    }
}

/// Where a slot's frame is.
enum SlotState<P> {
    Free,
    /// Submitted to the GPU, not yet locked.
    Pending {
        ticket: Ticket,
        pending: P,
        info: FrameInfo,
        header: FrameHeader,
        /// What the rate control charged the frame, and, for a key frame, the macroblocks its
        /// prediction is worth, in 256ths.
        target: i64,
        effective_mbs: u32,
        /// The GPU chose the frame's quantizer: its choice is in the slot's pick.
        picked: bool,
        /// An attempt before found a scene change, which the next does not look for.
        scene: bool,
    },
    /// Locked by an [`Output`], or by [`Session::lock_raw`] until unlocked. A replaced frame has
    /// no header.
    Locked {
        header: Option<FrameHeader>,
        /// The frame's ticket, if [`Session::lock_raw`] locked it.
        raw: Option<Ticket>,
    },
}

/// Host copies of a frame's reconstruction and blocks.
struct ReadbackBuffers<B> {
    recon: [B; 3],
    levels: [B; 3],
    cells: B,
    mvs: B,
}

/// What one frame in flight writes.
struct Slot<G: Gpu> {
    /// The input picture, in host memory.
    upload: G::Buffer,
    /// A texture input's picture, copied into device memory: sessions on a Direct3D 11 device
    /// only.
    texture_upload: Option<G::Buffer>,
    source: GpuPicture<G::Buffer>,
    out: FrameOutput<G::Buffer>,
    motion: MotionOutput<G::Buffer>,
    entropy: EntropyOutput<G::Buffer>,
    pick: PickOutput<G::Buffer>,
    readback: Option<ReadbackBuffers<G::Buffer>>,
    state: Mutex<SlotState<G::Pending>>,
}

impl<G: Gpu> Slot<G> {
    fn state(&self) -> MutexGuard<'_, SlotState<G::Pending>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Once the slot's frame is done: a P frame's bits by superblock, and what its pick, `chosen`,
    /// predicted of its refinement.
    fn parts(&self, chosen: &FramePick) -> Result<Parts, vp9e_gpu::Error> {
        let [changed_bits, refined_bits] = self.entropy.parts()?;
        Ok(Parts {
            changed_bits: changed_bits.into(),
            refined_bits: refined_bits.into(),
            refinement_bits: chosen.refinement_bits,
            recoded_mbs: chosen.recoded_mbs,
            model_bits: chosen.model_bits,
        })
    }

    /// The header of the slot's frame, once locked, unless it was replaced.
    fn header(&self) -> Option<FrameHeader> {
        match &*self.state() {
            SlotState::Locked { header, .. } => *header,
            _ => None,
        }
    }
}

/// The conversion of a session's pictures into frames of its profile.
enum Conversion<G: Gpu> {
    Eight(Converter<G::Kernel, G::Buffer>),
    Ten(P010Converter<G::Kernel>),
    Hdr(P010Converter<G::Kernel>, HdrConverter<G::Kernel, G::Buffer>),
}

/// The kernels and their tables.
struct Coders<G: Gpu> {
    conversion: Conversion<G>,
    intra: IntraCoder<G::Kernel, G::Buffer>,
    inter: InterCoder<G::Kernel, G::Buffer>,
    motion: MotionSearch<G::Kernel, G::Buffer>,
    changes: ChangeDetector<G::Kernel>,
    estimate: SceneEstimate<G::Kernel>,
    filter: FrameFilter<G::Kernel>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
    pick: QuantizerPick<G::Kernel, G::Buffer>,
    replace: FrameReplace<G::Kernel>,
}

/// What encoding carries from frame to frame.
struct State {
    /// The next frame's ticket.
    next: u64,
    /// What the next frame predicts from, and the frames kept.
    chain: Chain,
    /// The decoder's loop filter adjustments.
    deltas: Deltas,
}

/// An encoding session on one GPU (see the module's documentation).
pub struct Session<G: Gpu> {
    gpu: G,
    params: SessionParams,
    tiles: TileLayout,
    /// The blocks frames are coded from: the key frames' 16x16 squares, and the P frames' 16x16
    /// blocks, whose modes the GPU decides.
    key_blocks: Decisions<G::Buffer>,
    blocks: Decisions<G::Buffer>,
    coders: Coders<G>,
    statics: StaticMap<G::Buffer>,
    slots: Vec<Slot<G>>,
    /// What each slot's frame restores if it is replaced: as a P frame, then as a key frame.
    restores: Vec<[Restore<G::Buffer>; 2]>,
    /// The flat grey key frame's blocks, whose cells the restore tables copy from.
    #[expect(
        dead_code,
        reason = "held for the restore tables, which hold its addresses"
    )]
    grey_blocks: Decisions<G::Buffer>,
    /// The replacements' bytes: the frame that shows LAST again, one byte, then the grey key
    /// frame.
    replacements: Vec<u8>,
    /// The largest frame, in bytes.
    cap: usize,
    /// The frames kept for recovery, as `state`'s chain places them.
    kept: Vec<Kept<G::Buffer>>,
    sent: Sent,
    state: Mutex<State>,
    /// Taken last, after the state and a slot, and held for nothing else.
    rate: Mutex<RateControl>,
    /// The rate control's settings, which [`Session::reconfigure`] changes: taken before `rate`.
    settings: Mutex<Rate>,
    /// The application's Direct3D 11 device's textures and fences, for a session made on one.
    #[cfg(windows)]
    d3d11: Option<crate::d3d11::Link<G>>,
}

impl<G: Gpu> std::fmt::Debug for Session<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("gpu", &self.gpu.name())
            .field("params", &self.params)
            .field("tiles", &self.tiles)
            .finish_non_exhaustive()
    }
}

/// The loop filter of a frame of `profile` at quantizer `base_q_idx`: libvpx's realtime level for
/// it, with the default adjustments.
fn loop_filter(base_q_idx: u8, key: bool, profile: Profile) -> LoopFilter {
    LoopFilter {
        level: cost::filter_level(base_q_idx, key, profile),
        sharpness: 0,
        deltas: Some(LoopFilterDeltas::default()),
    }
}

fn quantization(base_q_idx: u8) -> Quantization {
    Quantization {
        base_q_idx,
        delta_q_y_dc: 0,
        delta_q_uv_dc: 0,
        delta_q_uv_ac: 0,
    }
}

/// The loop filter adjustments every P frame codes with: the defaults, which no frame changes.
fn p_frame_deltas() -> Deltas {
    let mut deltas = Deltas::DEFAULT;
    deltas.update(&loop_filter(0, false, Profile::Zero));
    deltas
}

/// What depends on the quantizer of a P frame of `profile`, at each index, for the GPU's choice of
/// it: the quantizers, rate costs and loop filter levels the host would give the kernels at that
/// index.
fn p_frame_table((best, worst): (u8, u8), profile: Profile) -> Box<Table> {
    let deltas = p_frame_deltas();
    let seg = segmentation();
    let entry = |q: u8| {
        let lf = loop_filter(q, false, profile);
        let quantization = quantization(q);
        Picked {
            quant_y: kernel_quantizer(quantizer(&quantization, 0, profile)),
            quant_uv: kernel_quantizer(quantizer(&quantization, 1, profile)),
            sad_per_bit: cost::sad_per_bit(q, profile),
            rdmult: cost::rdmult(q, profile),
            refresh_q: u32::from(refresh_q(q, best, worst, profile)),
            pad: 0,
            levels: Levels {
                lvl: levels(&lf, &deltas, seg.data.as_ref().filter(|_| seg.enabled))
                    .map(|r| r.map(|m| m.map(u32::from))),
            },
        }
    };
    let mut picked = [entry(0); 256];
    for (q, to) in (0..=u8::MAX).zip(picked.iter_mut()) {
        *to = entry(q);
    }
    Box::new(Table { picked })
}

/// The header of a frame of a session of `params`, in `tiles` at quantizer `base_q_idx`: shown,
/// coded with the default probabilities and refreshing none, loop filtered at libvpx's realtime
/// level for the quantizer with the default adjustments; P frames predict from LAST, store
/// themselves in its slot, and in the one of their `place` among the frames kept, and carry the
/// static segment. A recovery frame's LAST is the slot of the frame it starts from; it is error
/// resilient, and predicts no segment ids ([`crate::recovery`]).
fn frame_header(
    params: &SessionParams,
    tiles: TileLayout,
    base: Base,
    place: Option<usize>,
    base_q_idx: u8,
) -> FrameHeader {
    let SessionParams {
        width,
        height,
        profile,
        color,
        ..
    } = *params;
    let key = base == Base::Key;
    let slots = match base {
        Base::Kept(at) => [kept_slot(at); 3],
        _ => [0, 1, 2],
    };
    let frame_type = if key {
        FrameType::Key
    } else {
        FrameType::Inter(InterParams {
            refresh: 1 | place.map_or(0, |at| 1 << kept_slot(at)),
            refs: slots.map(|slot| RefSlot {
                slot,
                sign_bias: false,
            }),
            size_from_ref: Some(0),
            allow_high_precision_mv: HIGH_PRECISION_MV,
            interp_filter: FILTER,
        })
    };
    let recovers = matches!(base, Base::Kept(_));
    let mut segmentation = if key {
        Segmentation::default()
    } else {
        segmentation()
    };
    if recovers && let Some(map) = &mut segmentation.map {
        map.temporal = None;
    }
    FrameHeader {
        profile,
        frame_type,
        show_frame: true,
        error_resilient: recovers,
        color: ColorConfig {
            space: match color {
                Color::Bt709 => ColorSpace::Bt709,
                Color::Bt2020Pq => ColorSpace::Bt2020,
            },
            full_range: false,
        },
        width: u32::try_from(width).unwrap_or(u32::MAX),
        height: u32::try_from(height).unwrap_or(u32::MAX),
        render_size: None,
        reset_frame_context: 0,
        refresh_frame_context: false,
        frame_parallel_decoding: true,
        frame_context_idx: 0,
        loop_filter: loop_filter(base_q_idx, key, profile),
        quantization: quantization(base_q_idx),
        segmentation,
        tiles,
    }
}

/// The decoder's reference slot of the frame kept at `at`, after LAST's.
fn kept_slot(at: usize) -> u8 {
    u8::try_from(at + 1).unwrap_or(u8::MAX)
}

/// The flat grey key frame a key frame over the cap is replaced by: every 16x16 block predicted
/// DC with no residual, which with nothing to predict from is mid grey, and stays so, filtered
/// or not. Its blocks, and its bytes.
fn grey_key_frame(
    params: &SessionParams,
    tiles: TileLayout,
) -> Result<(Vec<BlockInfo>, Vec<u8>), Error> {
    let (mi_rows, mi_cols) = (params.height.div_ceil(8), params.width.div_ceil(8));
    let blocks: Vec<BlockInfo> = partition(mi_rows, mi_cols, BlockSize::B16x16)
        .into_iter()
        .map(|size| BlockInfo {
            size,
            skip: true,
            segment_id: 0,
            prediction: Prediction::Intra {
                y: IntraMode::Dc,
                uv: IntraMode::Dc,
            },
            tx_size: tx_mode(true).tx_size(size),
        })
        .collect();
    let frame = Frame {
        header: frame_header(params, tiles, Base::Key, None, 255),
        tx_mode: tx_mode(true),
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &blocks,
        levels: None,
        prev_blocks: None,
        prev_segment_ids: None,
    };
    // Headers, a skip and a mode or two per block, and the tiles' size markers.
    let mut bytes = vec![0; HEADER_ROOM + blocks.len() + 64];
    let len = frame.write(&mut bytes)?;
    bytes.truncate(len);
    Ok((blocks, bytes))
}

/// The room a tile's coded bytes get: twice its share of the raw picture, by the largest tile's; at
/// the highest quality, frames reach 1.4 times the raw size.
fn tile_capacity(width: usize, height: usize, tiles: TileLayout) -> usize {
    let (sb_cols, sb_rows) = (width.div_ceil(64), height.div_ceil(64));
    let widest = sb_cols.div_ceil(1 << tiles.log2_cols);
    let tallest = sb_rows.div_ceil(1 << tiles.log2_rows);
    2 * (widest * 64) * (tallest * 64) * 3 / 2
}

/// Copies `rows` rows of `row_bytes` from `data`, `pitch` apart, into `to` at `offset`, `to_pitch`
/// apart.
fn copy_rows<B: GpuBuffer>(
    to: &B,
    offset: usize,
    to_pitch: usize,
    data: &[u8],
    pitch: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(), Error> {
    if pitch < row_bytes {
        return Err(Error::InvalidInput);
    }
    for row in 0..rows {
        let start = row.checked_mul(pitch).ok_or(Error::InvalidInput)?;
        let end = start.checked_add(row_bytes).ok_or(Error::InvalidInput)?;
        let bytes = data.get(start..end).ok_or(Error::InvalidInput)?;
        to.write(offset + row * to_pitch, bytes)?;
    }
    Ok(())
}

impl<G: Gpu> Session<G> {
    /// A session on `gpu`, with every buffer it will need allocated.
    pub fn new(gpu: G, params: SessionParams) -> Result<Self, Error> {
        Self::create(gpu, params, false)
    }

    /// A session on `gpu` that also takes textures of its adapter, from any Direct3D 11 device
    /// on it ([`Picture::Texture`]). Each frame sets a fence of the session's on `device`
    /// once done ([`Session::completion_event`]). `fence`, if not null, is the application's,
    /// which it signals once a texture holds its picture.
    ///
    /// # Safety
    ///
    /// `device` is an `ID3D11Device` on `gpu`'s adapter, and `fence` is null or an
    /// `ID3D11Fence` created shared, on the same adapter.
    #[cfg(windows)]
    pub unsafe fn with_d3d11(
        gpu: G,
        params: SessionParams,
        device: *mut c_void,
        fence: *mut c_void,
    ) -> Result<Self, Error> {
        let mut session = Self::create(gpu, params, true)?;
        // SAFETY: as the caller promises.
        session.d3d11 = Some(unsafe { crate::d3d11::Link::new(&session.gpu, device, fence) }?);
        Ok(session)
    }

    /// A session on `gpu`, with every buffer it will need allocated, room for texture inputs if
    /// `textures`.
    fn create(gpu: G, params: SessionParams, textures: bool) -> Result<Self, Error> {
        let SessionParams {
            width,
            height,
            profile,
            color,
            rate,
            content,
            frames_in_flight,
            readback,
            ..
        } = params;
        let (input_width, input_height) = params.input();
        if !(1..=MAX_DIMENSION).contains(&width)
            || !(1..=MAX_DIMENSION).contains(&height)
            || !(width..=MAX_DIMENSION).contains(&input_width)
            || !(height..=MAX_DIMENSION).contains(&input_height)
            || !(2..=MAX_FRAMES_IN_FLIGHT).contains(&frames_in_flight)
        {
            return Err(Error::InvalidParams);
        }
        let (frame, input) = ((width, height), (input_width, input_height));
        match (profile, color) {
            (Profile::Zero, Color::Bt2020Pq) => return Err(Error::InvalidParams),
            // P010 pictures, all these frames are coded from, are not scaled.
            (Profile::Two, Color::Bt709) if input != frame => return Err(Error::InvalidParams),
            _ => {}
        }
        // As many tile columns as the width allows, up to four, and four tile rows from a
        // megapixel on: one GPU thread follows each tile from its start (entropy_walk).
        let (_, max_cols) =
            tile_cols_log2_range(u32::try_from(width).map_err(|_| Error::InvalidParams)?);
        let tiles = TileLayout {
            log2_cols: max_cols.min(2),
            log2_rows: if width * height >= 1 << 20 { 2 } else { 0 },
        };
        let (grey_blocks, grey_bytes) = grey_key_frame(&params, tiles)?;
        let mut replacements = [0u8; 4];
        let mut w = BitWriter::new(&mut replacements);
        write_show_existing(&mut w, profile, 0)?;
        let repeat = w.finish().map_err(WriteError::from)?;
        let mut replacements = replacements.get(..repeat).unwrap_or(&[]).to_vec();
        replacements.extend_from_slice(&grey_bytes);
        let mut config = rate
            .config(
                width,
                height,
                profile,
                content == Content::Screen,
                color == Color::Bt2020Pq,
            )
            .ok_or(Error::InvalidParams)?;
        // A cap a frame could not fit under at all would replace every frame: on the tiniest
        // frames, the raw picture is smaller than a frame's headers.
        config.cap = config
            .cap
            .max(4 * u64::try_from(grey_bytes.len()).unwrap_or(u64::MAX));
        let cap = usize::try_from(config.cap).map_err(|_| Error::InvalidParams)?;
        // A frame the entropy coder has no room for is replaced as one over the cap is, so the
        // quantizers keep a frame's predicted size within half of either.
        let room = u64::try_from(byte_room(width, height)).map_err(|_| Error::InvalidParams)?;
        config.cap = config.cap.min(room);
        let q_range = config.q_range;
        let rate = RateControl::new(config).map_err(|_| Error::InvalidParams)?;
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let blocks: Vec<BlockInfo> = partition(mi_rows, mi_cols, BlockSize::B16x16)
            .into_iter()
            .map(|size| BlockInfo {
                size,
                skip: false,
                segment_id: 0,
                prediction: Prediction::Inter {
                    reference: RefFrame::Last,
                    mode: InterMode::Zero,
                    mv: Mv::ZERO,
                },
                tx_size: tx_mode(false).tx_size(size),
            })
            .collect();
        let blocks = Decisions::new(&gpu, width, height, &blocks)?;
        let key_blocks = Decisions::partition(&gpu, width, height, BlockSize::B16x16)?;
        let conversion = match (profile, color) {
            (Profile::Zero, _) => Conversion::Eight(Converter::new(&gpu, frame, input)?),
            (Profile::Two, Color::Bt709) => Conversion::Ten(P010Converter::new(&gpu)?),
            (Profile::Two, Color::Bt2020Pq) => Conversion::Hdr(
                P010Converter::new(&gpu)?,
                HdrConverter::new(&gpu, frame, input)?,
            ),
        };
        let coders = Coders {
            conversion,
            intra: IntraCoder::new(&gpu, profile)?,
            inter: InterCoder::new(&gpu, profile)?,
            motion: MotionSearch::new(&gpu, profile)?,
            changes: ChangeDetector::new(&gpu, profile)?,
            estimate: SceneEstimate::new(&gpu, profile)?,
            filter: FrameFilter::new(&gpu, profile)?,
            entropy: EntropyCoder::new(&gpu, profile)?,
            pick: QuantizerPick::new(&gpu, &p_frame_table(q_range, profile), profile)?,
            replace: FrameReplace::new(&gpu)?,
        };
        let upload_bytes = match color {
            Color::Bt709 => packed_bytes(input_width, input_height, profile),
            // Half floats take the most room; P010 no more, its rows padded.
            Color::Bt2020Pq => HdrFormat::Rgba16f.pixel_bytes() * input_width * input_height,
        };
        let tile_count = 1 << (tiles.log2_cols + tiles.log2_rows);
        let capacity = tile_capacity(width, height, tiles);
        let slots = (0..frames_in_flight)
            .map(|_| {
                let out = FrameOutput::new(&gpu, width, height, profile)?;
                let readback = if readback {
                    let host = |b: &G::Buffer| gpu.alloc(b.size(), Memory::Host);
                    Some(ReadbackBuffers {
                        recon: [
                            host(&out.recon.planes[0])?,
                            host(&out.recon.planes[1])?,
                            host(&out.recon.planes[2])?,
                        ],
                        levels: [
                            host(&out.levels[0])?,
                            host(&out.levels[1])?,
                            host(&out.levels[2])?,
                        ],
                        cells: host(&out.grid)?,
                        mvs: host(&out.mvs)?,
                    })
                } else {
                    None
                };
                // The largest texture the session takes; 10-bit frames in SDR take none.
                let largest = match (profile, color) {
                    (Profile::Zero, _) => Some(TextureFormat::Bgra8),
                    (Profile::Two, Color::Bt2020Pq) => Some(TextureFormat::Rgba16f),
                    (Profile::Two, Color::Bt709) => None,
                };
                let texture_upload = match largest {
                    Some(format) if textures => {
                        let bytes = format.texel_bytes() * input_width * input_height;
                        Some(gpu.alloc(bytes, Memory::Device)?)
                    }
                    _ => None,
                };
                Ok(Slot {
                    upload: gpu.alloc(upload_bytes, Memory::Host)?,
                    texture_upload,
                    source: GpuPicture::new(&gpu, width, height, profile)?,
                    motion: MotionOutput::new(&gpu, width, height)?,
                    entropy: EntropyOutput::new(&gpu, width, height, tile_count, capacity)?,
                    pick: PickOutput::new(&gpu)?,
                    out,
                    readback,
                    state: Mutex::new(SlotState::Free),
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let statics = StaticMap::new(&gpu, width, height)?;
        let kept = (0..KEPT)
            .map(|_| Kept::new(&gpu, width, height, profile))
            .collect::<Result<Vec<_>, _>>()?;
        let grey_blocks = Decisions::new(&gpu, width, height, &grey_blocks)?;
        let restores = (0..slots.len())
            .map(|index| -> Result<_, Error> {
                let slot = slots.get(index).ok_or(Error::InvalidParams)?;
                let prev = slots
                    .get((index + slots.len() - 1) % slots.len())
                    .ok_or(Error::InvalidParams)?;
                // As a P frame: what the frame before left, and the counts of unchanged frames,
                // last quantizers and scene detection's average before this frame's change
                // detection and choice.
                let mut as_p = Vec::new();
                for (from, to) in prev.source.planes.iter().zip(&slot.source.planes) {
                    as_p.push(copy(from, to)?);
                }
                for (from, to) in prev.out.recon.planes.iter().zip(&slot.out.recon.planes) {
                    as_p.push(copy(from, to)?);
                }
                as_p.push(copy(&prev.out.grid, &slot.out.grid)?);
                as_p.push(copy(&prev.out.mvs, &slot.out.mvs)?);
                as_p.push(copy(&statics.saved, &statics.ages)?);
                as_p.push(copy(&statics.saved_q, &statics.last_q)?);
                as_p.push(copy(&statics.saved_history, &statics.history)?);
                as_p.push(copy(&statics.saved_scene, &statics.scene)?);
                // As a key frame: the grey frame, decoded and as its source. Its counts of
                // unchanged frames are restarted already; a grey picture it shows exactly, so its
                // superblocks are as fine as any frame codes, with nothing to refine, and coded
                // fresh for next to nothing (a bit: a fill cannot write 0).
                let mut as_key = Vec::new();
                for plane in slot.source.planes.iter().chain(&slot.out.recon.planes) {
                    as_key.push(fill(plane, grey(profile))?);
                }
                as_key.push(copy(&grey_blocks.cells, &slot.out.grid)?);
                as_key.push(copy(&grey_blocks.mvs, &slot.out.mvs)?);
                as_key.push(fill(&statics.last_q, 1)?);
                as_key.push(fill(
                    &statics.history,
                    History { bits: 1, from_q: 0 }.word(),
                )?);
                Ok([Restore::new(&gpu, &as_p)?, Restore::new(&gpu, &as_key)?])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            statics,
            gpu,
            params,
            tiles,
            key_blocks,
            blocks,
            coders,
            slots,
            restores,
            grey_blocks,
            replacements,
            cap,
            kept,
            sent: Sent::default(),
            state: Mutex::new(State {
                next: 0,
                chain: Chain::default(),
                deltas: Deltas::DEFAULT,
            }),
            rate: Mutex::new(rate),
            settings: Mutex::new(params.rate),
            #[cfg(windows)]
            d3d11: None,
        })
    }

    /// Registers `texture` as an input ([`Picture::Texture`]): a texture of the session's input
    /// size ([`SessionParams::input`]), created shareable by NT handle, on the session's adapter,
    /// and BGRA8 or, in HDR, `DXGI_FORMAT_R16G16B16A16_FLOAT` or `DXGI_FORMAT_R10G10B10A2_UNORM`.
    /// Other formats are [`Error::Unsupported`], and so is any texture in a session of 10-bit
    /// frames in SDR or one not made on a Direct3D 11 device.
    ///
    /// # Safety
    ///
    /// `texture` is an `ID3D11Texture2D` on the session's adapter.
    #[cfg(windows)]
    pub unsafe fn register_input(&self, texture: *mut c_void) -> Result<InputId, Error> {
        let link = self.d3d11.as_ref().ok_or(Error::Unsupported)?;
        let hdr = self.params.color == Color::Bt2020Pq;
        if self.params.profile == Profile::Two && !hdr {
            return Err(Error::Unsupported);
        }
        // SAFETY: as the caller promises.
        unsafe { link.register(&self.gpu, texture, self.params.input(), hdr) }
    }

    /// Unregisters an input, once the frames already submitted are done with it.
    #[cfg(windows)]
    pub fn unregister_input(&self, input: InputId) -> Result<(), Error> {
        self.d3d11
            .as_ref()
            .ok_or(Error::UnknownInput)?
            .unregister(input)
    }

    /// Sets the Win32 event `event` once the frame of `ticket` is done, in a session made on a
    /// Direct3D 11 device: its texture read and its bytes ready to lock. A frame already done sets
    /// it at once.
    ///
    /// # Safety
    ///
    /// `event` is an event handle that stays open until it is set or the session is dropped.
    #[cfg(windows)]
    pub unsafe fn completion_event(&self, ticket: Ticket, event: *mut c_void) -> Result<(), Error> {
        let link = self.d3d11.as_ref().ok_or(Error::Unsupported)?;
        // SAFETY: as the caller promises.
        unsafe { link.event_on_completion(ticket, event) }
    }

    /// The GPU the session runs on.
    pub fn gpu(&self) -> &G {
        &self.gpu
    }

    /// The parameters the session was made with.
    pub fn params(&self) -> &SessionParams {
        &self.params
    }

    /// What a viewer's decoder is configured with, as a codec string: [`Codec`]'s [`Display`]. Its
    /// level is that of the rates the session has now ([`Self::reconfigure`]).
    ///
    /// [`Display`]: std::fmt::Display
    pub fn codec(&self) -> Codec {
        let settings = self.settings.lock().unwrap_or_else(PoisonError::into_inner);
        Codec::new(&self.params, &settings)
    }

    /// Changes the bitrate, frame rate or VBV from the next frame encoded on, without a key frame
    /// (D281). The VBV keeps its unit: one of a frame stays one at the new rates. Frames encoded
    /// before keep their quantizers, but for one coded again when it is locked. At a constant
    /// quantizer, or with a value out of range, this is [`Error::InvalidParams`] and changes
    /// nothing.
    pub fn reconfigure(&self, change: &RateChange) -> Result<(), Error> {
        let mut settings = self.settings.lock().unwrap_or_else(PoisonError::into_inner);
        let rate = settings.changed(change).ok_or(Error::InvalidParams)?;
        let (RateMode::Cbr { bitrate }, Some((vbv, initial))) = (rate.mode, rate.vbv_bits()) else {
            return Err(Error::InvalidParams);
        };
        self.rate()
            .reconfigure(bitrate.into(), rate.frame_rate, vbv, initial)
            .map_err(|_| Error::InvalidParams)?;
        *settings = rate;
        Ok(())
    }

    fn rate(&self) -> MutexGuard<'_, RateControl> {
        self.rate.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The header of a frame of the session from `base`, kept at `place`, at quantizer
    /// `base_q_idx` ([`frame_header`]).
    fn header(&self, base: Base, place: Option<usize>, base_q_idx: u8) -> FrameHeader {
        frame_header(&self.params, self.tiles, base, place, base_q_idx)
    }

    /// Copies `picture` into `slot`'s upload, checking that the session takes it and that it fits.
    fn upload(&self, picture: &Picture<'_>, slot: &Slot<G>) -> Result<(), Error> {
        let (width, height) = self.params.input();
        let to = &slot.upload;
        let ten = self.params.profile == Profile::Two;
        let hdr = self.params.color == Color::Bt2020Pq;
        let taken = match picture {
            Picture::Nv12 { .. } | Picture::Bgra { .. } => !ten,
            Picture::Texture { .. } => !ten || hdr,
            Picture::P010 { .. } => {
                ten && (width, height) == (self.params.width, self.params.height)
            }
            Picture::Rgba16f { .. } | Picture::Rgb10a2 { .. } => hdr,
        };
        if !taken {
            return Err(Error::Unsupported);
        }
        match *picture {
            Picture::Nv12 {
                luma,
                luma_pitch,
                uv,
                uv_pitch,
            }
            | Picture::P010 {
                luma,
                luma_pitch,
                uv,
                uv_pitch,
            } => {
                let (layout, sample) = if ten {
                    (p010_layout(width, height), 2)
                } else {
                    (nv12_layout(width, height), 1)
                };
                let row = sample * width;
                copy_rows(to, 0, layout.luma_pitch, luma, luma_pitch, height, row)?;
                let (rows, row) = (height.div_ceil(2), 2 * sample * width.div_ceil(2));
                let at = layout.uv_offset;
                copy_rows(to, at, layout.uv_pitch, uv, uv_pitch, rows, row)
            }
            Picture::Bgra { pixels, pitch } | Picture::Rgb10a2 { pixels, pitch } => {
                copy_rows(to, 0, 4 * width, pixels, pitch, height, 4 * width)
            }
            Picture::Rgba16f { pixels, pitch } => {
                copy_rows(to, 0, 8 * width, pixels, pitch, height, 8 * width)
            }
            Picture::Texture { .. } => Ok(()),
        }
    }

    /// Records the conversion of `slot`'s upload, a picture in `picture`'s format, into its source;
    /// a texture input, `texture`, is first copied into device memory.
    fn convert(
        &self,
        batch: &mut G::Batch,
        picture: &Picture<'_>,
        texture: Option<&(G::Texture, TextureFormat)>,
        slot: &Slot<G>,
    ) -> Result<(), Error> {
        let (width, height) = self.params.input();
        let gpu = &self.gpu;
        match (picture, &self.coders.conversion) {
            (Picture::Nv12 { .. }, Conversion::Eight(converter)) => {
                let layout = nv12_layout(width, height);
                converter.nv12(gpu, batch, &slot.upload, layout, &slot.source)?;
            }
            (Picture::P010 { .. }, Conversion::Ten(converter) | Conversion::Hdr(converter, _)) => {
                let layout = p010_layout(width, height);
                converter.record(gpu, batch, &slot.upload, layout, &slot.source)?;
            }
            (Picture::Rgba16f { .. }, Conversion::Hdr(_, converter)) => {
                let format = HdrFormat::Rgba16f;
                converter.record(gpu, batch, format, &slot.upload, 8 * width, &slot.source)?;
            }
            (Picture::Rgb10a2 { .. }, Conversion::Hdr(_, converter)) => {
                let format = HdrFormat::Rgb10a2;
                converter.record(gpu, batch, format, &slot.upload, 4 * width, &slot.source)?;
            }
            (Picture::Bgra { .. }, Conversion::Eight(converter)) => {
                converter.bgra(gpu, batch, &slot.upload, 4 * width, &slot.source)?;
            }
            (Picture::Texture { .. }, conversion) => {
                let (texture, format) = texture.ok_or(Error::UnknownInput)?;
                let upload = slot.texture_upload.as_ref().ok_or(Error::Unsupported)?;
                let pitch = format.texel_bytes() * width;
                gpu.copy_texture(batch, texture, upload, 0, pitch)?;
                let to = &slot.source;
                match (conversion, format) {
                    (Conversion::Eight(converter), TextureFormat::Bgra8) => {
                        converter.bgra(gpu, batch, upload, pitch, to)?;
                    }
                    (Conversion::Hdr(_, converter), TextureFormat::Rgba16f) => {
                        converter.record(gpu, batch, HdrFormat::Rgba16f, upload, pitch, to)?;
                    }
                    (Conversion::Hdr(_, converter), TextureFormat::Rgb10a2) => {
                        converter.record(gpu, batch, HdrFormat::Rgb10a2, upload, pitch, to)?;
                    }
                    _ => return Err(Error::Unsupported),
                }
            }
            _ => return Err(Error::Unsupported),
        }
        Ok(())
    }

    /// The slot at `index`, and the one of the frame before its.
    fn slot_pair(&self, index: usize) -> Option<(&Slot<G>, &Slot<G>)> {
        let slots = self.slots.len();
        let prev = self.slots.get((index + slots - 1) % slots)?;
        Some((self.slots.get(index)?, prev))
    }

    /// Records a P frame with `header` in the slot at `index` up to its loop filter, with the
    /// timestamps between the stages: its change detection, its choice of quantizer by `pick`, its
    /// motion search, which a frame coded `again` has from its first attempt, and its blocks.
    fn record_inter(
        &self,
        batch: &mut G::Batch,
        index: usize,
        pick: &Pick,
        header: &FrameHeader,
        again: bool,
    ) -> Result<(), Error> {
        let (gpu, coders) = (&self.gpu, &self.coders);
        let (slot, prev) = self.slot_pair(index).ok_or(Error::InvalidParams)?;
        // The finest quantizer a refinement reaches, above which a superblock's residual is
        // priced (D163).
        let floor = match pick.choice {
            Choice::Fixed(q) => q,
            Choice::Regulate { range, .. } => range.0,
        };
        coders.changes.record(
            gpu,
            batch,
            &slot.source,
            &prev.source,
            &prev.out,
            &self.statics,
            floor,
        )?;
        // A scene change's measure, before the pick that detects it (D270).
        if pick.scene == Scene::Detect {
            coders.estimate.record(
                gpu,
                batch,
                &slot.source,
                &prev.out.recon,
                &self.statics,
                pick.scene,
            )?;
        }
        let mi = (
            self.params.height.div_ceil(8),
            self.params.width.div_ceil(8),
        );
        coders
            .pick
            .record(gpu, batch, &self.statics, pick, mi, &slot.pick)?;
        gpu.timestamp(batch)?;
        let (depth, choice_rounds) = self.params.preset.search();
        if !again {
            let search = MotionParams {
                filter: FILTER,
                allow_high_precision_mv: HIGH_PRECISION_MV,
                depth,
            };
            coders.motion.record(
                gpu,
                batch,
                &slot.source,
                &prev.out.recon,
                &search,
                Some(&self.statics),
                Some(&prev.out),
                &slot.motion,
            )?;
        }
        gpu.timestamp(batch)?;
        let params = InterFrameParams {
            decisions: &self.blocks,
            motion: Some(&slot.motion),
            statics: Some(&self.statics),
            last: &prev.out.recon,
            prev: (!header.error_resilient).then_some(&prev.out),
            tiles: self.tiles,
            tx_mode: tx_mode(false),
            quantization: header.quantization,
            picked: Some(&slot.pick.picked),
            filter: FILTER,
            allow_high_precision_mv: HIGH_PRECISION_MV,
            merge: Some(MERGE),
            choice_rounds,
        };
        coders
            .inter
            .record(gpu, batch, &slot.source, &params, &slot.out)?;
        Ok(())
    }

    /// Records the rest of the frame in the slot at `index` once its blocks are coded, with the
    /// timestamps between the stages: its loop filter, with the adjustments `deltas`, its entropy
    /// coding, its replacement if it comes out over the cap, and its readback.
    fn record_output(
        &self,
        batch: &mut G::Batch,
        index: usize,
        header: &FrameHeader,
        deltas: &Deltas,
    ) -> Result<(), Error> {
        let (gpu, coders) = (&self.gpu, &self.coders);
        let (slot, prev) = self.slot_pair(index).ok_or(Error::InvalidParams)?;
        let key = matches!(header.frame_type, FrameType::Key);
        let alone = key || header.error_resilient;
        gpu.timestamp(batch)?;
        let seg = &header.segmentation;
        let filter = FilterParams {
            levels: levels(
                &header.loop_filter,
                deltas,
                seg.data.as_ref().filter(|_| seg.enabled),
            ),
            sharpness: header.loop_filter.sharpness,
            tx_mode: tx_mode(key),
        };
        let picked_levels = if key {
            None
        } else {
            let at = u64::try_from(core::mem::offset_of!(Picked, levels))
                .map_err(|_| Error::InvalidParams)?;
            Some(slot.pick.picked.address() + at)
        };
        coders
            .filter
            .record_at(gpu, batch, &slot.out, &filter, picked_levels)?;
        gpu.timestamp(batch)?;
        let frame = EntropyFrame {
            header,
            tx_mode: tx_mode(key),
            blocks: &slot.out,
            prev: (!alone).then_some(&prev.out),
            map: Some(&self.statics),
        };
        // The uncompressed header's length, which neither the quantizer nor the compressed
        // header's length changes: the cap leaves the rest to the compressed header and the
        // tiles. The host writes it once the frame is done (`lock_slot`).
        let headers = write_uncompressed_header(header, 0, &mut [0u8; HEADER_ROOM])?;
        let limit = u32::try_from(self.cap.saturating_sub(headers)).unwrap_or(u32::MAX);
        coders
            .entropy
            .record_within(gpu, batch, &frame, &slot.entropy, limit)?;
        // LAST's slot may not hold what a recovery frame predicts from: it is replaced by the grey
        // key frame too.
        let restore = self
            .restores
            .get(index)
            .and_then(|r| r.get(usize::from(alone)))
            .ok_or(Error::InvalidParams)?;
        // An inter frame whose intra blocks went wrong (never) is replaced too.
        let status = (!key).then(|| slot.out.intra_status());
        coders
            .replace
            .record(gpu, batch, slot.entropy.length_address(), status, restore)?;
        gpu.timestamp(batch)?;
        if let Some(back) = &slot.readback {
            let out = &slot.out;
            let pairs = out.recon.planes.iter().zip(&back.recon);
            let pairs = pairs.chain(out.levels.iter().zip(&back.levels));
            for (from, to) in pairs.chain([(&out.grid, &back.cells), (&out.mvs, &back.mvs)]) {
                gpu.copy(batch, from, 0, to, 0, from.size())?;
            }
        }
        Ok(())
    }

    /// Encodes `input`: records the frame into the next slot and submits it, without waiting.
    pub fn encode(&self, input: &Input<'_>) -> Result<Ticket, Error> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let slots = self.slots.len();
        let index = usize::try_from(state.next % slots as u64).map_err(|_| Error::Busy)?;
        let slot = self.slots.get(index).ok_or(Error::Busy)?;
        let mut slot_state = slot.state();
        if !matches!(*slot_state, SlotState::Free) {
            return Err(Error::Busy);
        }
        // A texture input stays registered while its frame is recorded.
        #[cfg(windows)]
        let registry = match (&input.picture, &self.d3d11) {
            (Picture::Texture { .. }, Some(link)) => Some(link.textures()),
            (Picture::Texture { .. }, None) => return Err(Error::Unsupported),
            _ => None,
        };
        #[cfg(windows)]
        let texture = match (input.picture, &registry, &self.d3d11) {
            (Picture::Texture { input: id, wait }, Some(registry), Some(link)) => {
                // A wait needs the application's fence to wait for.
                if wait != 0 && link.input.is_none() {
                    return Err(Error::InvalidInput);
                }
                let index = usize::try_from(id.0).map_err(|_| Error::UnknownInput)?;
                let texture = registry.get(index).and_then(Option::as_ref);
                Some(texture.ok_or(Error::UnknownInput)?)
            }
            _ => None,
        };
        #[cfg(not(windows))]
        let texture: Option<&(G::Texture, TextureFormat)> = match input.picture {
            Picture::Texture { .. } => return Err(Error::Unsupported),
            _ => None,
        };
        // Before the rate control plans a frame that a picture it refuses would not make.
        self.upload(&input.picture, slot)?;

        let base = if input.force_key {
            Base::Key
        } else {
            state.chain.next()
        };
        let key = base == Base::Key;
        let place = state.chain.place(state.next, key);
        // A key frame codes every macroblock, and takes the host's quantizer. A P frame's header
        // carries it too, priced over the whole frame, until the GPU rewrites it.
        let (plan, mbs) = {
            let mut rate = self.rate();
            (rate.plan(key, input.timestamp), rate.mbs())
        };
        let header = self.header(base, place, pick_q(&plan.pick, mbs));
        if key {
            state.deltas = Deltas::DEFAULT;
        }
        let mut deltas = state.deltas;
        deltas.update(&header.loop_filter);
        debug_assert!(
            key || deltas == p_frame_deltas(),
            "the P frames' table holds"
        );

        let gpu = &self.gpu;
        let coders = &self.coders;
        let mut batch = gpu.batch()?;
        // Before any work: the CUDA stream waits where the wait is recorded.
        #[cfg(windows)]
        if let (Picture::Texture { wait, .. }, Some(link)) = (input.picture, &self.d3d11)
            && let Some(fence) = &link.input
            && wait != 0
        {
            gpu.wait_fence(&mut batch, fence, wait)?;
        }
        gpu.timestamp(&mut batch)?;
        self.convert(&mut batch, &input.picture, texture, slot)?;
        gpu.timestamp(&mut batch)?;
        let quantization = header.quantization;
        if !key {
            let (_, prev) = self.slot_pair(index).ok_or(Error::InvalidParams)?;
            let before = state.next.checked_sub(1).and_then(|t| state.chain.at(t));
            if let Some(kept) = before.and_then(|at| self.kept.get(at)) {
                kept.keep(gpu, &mut batch, &prev.source, &prev.out, &self.statics)?;
            }
            if let Base::Kept(at) = base {
                let kept = self.kept.get(at).ok_or(Error::InvalidParams)?;
                kept.restore(gpu, &mut batch, &prev.source, &prev.out, &self.statics)?;
            }
        }
        if key {
            // A key frame codes every superblock afresh. The session's first starts scene
            // detection's average, which the key frames after it keep (D156).
            self.statics
                .restart(gpu, &mut batch, quantization.base_q_idx)?;
            if state.next == 0 {
                self.statics.start_scene(gpu, &mut batch)?;
            }
            gpu.timestamp(&mut batch)?;
            gpu.timestamp(&mut batch)?;
            let params = IntraFrameParams {
                partition: &self.key_blocks,
                tx_mode: tx_mode(key),
                tiles: self.tiles,
                quantization,
            };
            coders
                .intra
                .record(gpu, &mut batch, &slot.source, &slot.out, &params)?;
        } else {
            self.record_inter(&mut batch, index, &plan.pick, &header, false)?;
        }
        self.record_output(&mut batch, index, &header, &deltas)?;
        #[cfg(windows)]
        if let Some(link) = &self.d3d11 {
            gpu.signal_fence(&mut batch, &link.completion_in, state.next + 1)?;
        }
        let pending = gpu.submit(batch)?;

        let ticket = Ticket(state.next);
        let reference = Ticket(state.chain.encoded(ticket.0, base, place));
        *slot_state = SlotState::Pending {
            ticket,
            pending,
            info: FrameInfo {
                ticket,
                reference,
                key,
                base_q_idx: quantization.base_q_idx,
                replaced: false,
                refinement_pending: true,
                coded_again: false,
                timestamp: input.timestamp,
                times: StageTimes::default(),
            },
            header,
            target: plan.target,
            effective_mbs: mbs << 8,
            picked: !key,
            scene: false,
        };
        state.next += 1;
        state.deltas = deltas;
        Ok(ticket)
    }

    /// Takes the frames `first` to `last` as ones the viewer does not have: lost, or not decoded
    /// for want of one that was. The next frame then predicts from an older one that it has, if
    /// the session still keeps one ([`crate::recovery`]), and is a key frame if not;
    /// [`FrameInfo::reference`] says which frame that was. An application that encodes only
    /// pictures that changed encodes its last one again for it. Frames already encoded still come
    /// out, and those that predict from a lost one are of no use to the viewer. Where the last
    /// frame rests on none of these, as when they are reported again, nothing changes.
    pub fn invalidate(&self, first: Ticket, last: Ticket) -> Result<(), Error> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if first > last || last.0 >= state.next {
            return Err(Error::UnknownTicket);
        }
        state.chain.invalidate(first.0, last.0, &self.sent);
        Ok(())
    }

    /// Waits up to `timeout` for the frame of `ticket`, and locks it in its slot until the output
    /// is dropped. A zero timeout only checks, a nonzero one shorter than a millisecond waits a
    /// millisecond, and `Duration::MAX` waits as long as it takes.
    ///
    /// A P frame that came out over one and a half times the VBV is coded again here, if no later
    /// frame has been encoded ([`FrameInfo::coded_again`]): the wait covers that too, and a lock
    /// that times out meanwhile leaves the frame to the next.
    pub fn lock(&self, ticket: Ticket, timeout: Duration) -> Result<Output<'_, G>, Error> {
        let (slot, info, bytes) = self.lock_slot(ticket, timeout, false)?;
        Ok(Output {
            session: self,
            slot,
            info,
            bytes,
        })
    }

    /// [`Session::lock`] for callers that cannot hold an [`Output`], such as the C ABI: the frame
    /// stays locked until [`Session::unlock`].
    pub fn lock_raw(&self, ticket: Ticket, timeout: Duration) -> Result<RawOutput, Error> {
        let (_, info, bytes) = self.lock_slot(ticket, timeout, true)?;
        Ok(RawOutput {
            info,
            bytes: std::ptr::from_ref(bytes),
        })
    }

    /// Unlocks the frame of `ticket`, locked by [`Session::lock_raw`], and frees its slot. Its
    /// bytes must not be read again.
    pub fn unlock(&self, ticket: Ticket) -> Result<(), Error> {
        let (_, slot) = self.slot(ticket)?;
        let mut state = slot.state();
        match *state {
            SlotState::Locked {
                raw: Some(locked), ..
            } if locked == ticket => {
                *state = SlotState::Free;
                Ok(())
            }
            _ => Err(Error::UnknownTicket),
        }
    }

    /// The slot of `ticket`'s frame, and its index.
    fn slot(&self, ticket: Ticket) -> Result<(usize, &Slot<G>), Error> {
        let slots = self.slots.len() as u64;
        let index = usize::try_from(ticket.0 % slots).map_err(|_| Error::UnknownTicket)?;
        let slot = self.slots.get(index).ok_or(Error::UnknownTicket)?;
        Ok((index, slot))
    }

    /// Waits up to `timeout` for the work of `ticket`'s frame, pending in `state`, and adds its
    /// stages' times to the frame's.
    fn wait_for(
        &self,
        ticket: Ticket,
        state: &mut SlotState<G::Pending>,
        timeout: Duration,
    ) -> Result<(), Error> {
        let SlotState::Pending {
            ticket: pending_ticket,
            pending,
            info,
            ..
        } = state
        else {
            return Err(Error::UnknownTicket);
        };
        if *pending_ticket != ticket {
            return Err(Error::UnknownTicket);
        }
        if !self.gpu.wait_timeout(pending, timeout)? {
            // A frame sets the completion fence at the end of its work, as the runtime's own end
            // comes: once the fence has the frame, the runtime has it a moment later, or its next
            // attempt, and a lock after the application's event never times out.
            #[cfg(windows)]
            let done = self.d3d11.as_ref().is_some_and(|link| link.done(ticket));
            #[cfg(not(windows))]
            let done = false;
            if !done {
                return Err(Error::Timeout);
            }
            self.gpu.wait(pending)?;
        }
        let mut times = [0u64; TIMESTAMPS];
        let count = self.gpu.timestamps(pending, &mut times)?;
        let t = times.get(..count).unwrap_or(&[]);
        let span = |i: usize| match (t.get(i), t.get(i + 1)) {
            (Some(a), Some(b)) => b.saturating_sub(*a),
            _ => 0,
        };
        info.times += StageTimes {
            convert: span(0),
            detect: span(1),
            search: span(2),
            code: span(3),
            filter: span(4),
            entropy: span(5),
        };
        Ok(())
    }

    /// Codes `ticket`'s frame, done and pending in `state`, again if it came out far over the VBV
    /// (D279, [`RateControl::next_attempt`]) and no later frame has been encoded: submits the
    /// attempt, which `state` then waits for, and returns whether it did.
    fn try_again(
        &self,
        ticket: Ticket,
        index: usize,
        state: &mut SlotState<G::Pending>,
    ) -> Result<bool, Error> {
        let slot = self.slots.get(index).ok_or(Error::UnknownTicket)?;
        // A later frame predicts from this attempt: one already encoded, or one another thread is
        // encoding now, which holds the session's state while it waits for this slot's.
        let encoder = match self.state.try_lock() {
            Ok(encoder) => encoder,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(false),
        };
        if encoder.next != ticket.0 + 1 {
            return Ok(false);
        }
        let (tried, pick) = match state {
            // A replaced frame's picture and state are the frame before's by now.
            SlotState::Pending {
                target,
                picked: true,
                ..
            } if slot.entropy.over()?.is_none() => {
                let tried = slot.pick.result()?;
                let parts = slot.parts(&tried)?;
                match self.rate().next_attempt(*target, &tried, &parts) {
                    Some(pick) => (tried, pick),
                    None => return Ok(false),
                }
            }
            _ => return Ok(false),
        };
        let SlotState::Pending {
            pending,
            mut info,
            header,
            target,
            effective_mbs,
            picked,
            scene,
            ..
        } = core::mem::replace(state, SlotState::Free)
        else {
            return Ok(false);
        };
        // The next attempt's batch takes the resources of this one's, whose work is done.
        drop(pending);
        let gpu = &self.gpu;
        let mut batch = gpu.batch()?;
        gpu.timestamp(&mut batch)?;
        self.statics.rewind(gpu, &mut batch)?;
        gpu.timestamp(&mut batch)?;
        self.record_inter(&mut batch, index, &pick, &header, true)?;
        self.record_output(&mut batch, index, &header, &p_frame_deltas())?;
        info.coded_again = true;
        *state = SlotState::Pending {
            ticket,
            pending: gpu.submit(batch)?,
            info,
            header,
            target,
            effective_mbs,
            picked,
            scene: scene || tried.scene,
        };
        Ok(true)
    }

    /// Waits for `ticket`'s frame and locks its slot, which `raw` leaves for [`Session::unlock`]
    /// to free: the slot's index, the frame's information and its bytes.
    fn lock_slot(
        &self,
        ticket: Ticket,
        timeout: Duration,
        raw: bool,
    ) -> Result<(usize, FrameInfo, &[u8]), Error> {
        let (index, slot) = self.slot(ticket)?;
        let mut state = slot.state();
        let timeout = if timeout.is_zero() {
            timeout
        } else {
            timeout.max(Duration::from_millis(1))
        };
        let deadline = Instant::now().checked_add(timeout);
        self.wait_for(ticket, &mut state, timeout)?;
        while self.try_again(ticket, index, &mut state)? {
            let left = deadline.map_or(Duration::MAX, |deadline| {
                deadline.saturating_duration_since(Instant::now())
            });
            self.wait_for(ticket, &mut state, left)?;
        }
        let SlotState::Pending {
            info,
            header,
            target,
            effective_mbs,
            picked,
            scene,
            ..
        } = &*state
        else {
            return Err(Error::UnknownTicket);
        };
        let (mut info, mut header, target) = (*info, *header, *target);
        let (mut effective_mbs, mut parts) = (*effective_mbs, None);
        if *picked {
            let chosen = slot.pick.result()?;
            info.base_q_idx = chosen.q;
            header.quantization.base_q_idx = chosen.q;
            header.loop_filter.level = loop_filter(chosen.q, false, header.profile).level;
            // The refresh of moved content (D137): its segment's quantizer delta and the tree's
            // probability, both present whether or not the frame refreshes.
            let refreshed = chosen.refreshed_mbs > 0;
            if let Some(map) = header.segmentation.map.as_mut() {
                map.tree_probs[1] = if refreshed {
                    REFRESH_TREE_PROB
                } else {
                    PLAIN_TREE_PROB
                };
            }
            if let Some(feature) = header
                .segmentation
                .data
                .as_mut()
                .and_then(|data| data.features.get_mut(usize::from(REFRESH_SEGMENT)))
            {
                feature.alt_q = Some(i16::from(chosen.refresh_q) - i16::from(chosen.q));
            }
            self.rate()
                .refreshed(chosen.refreshed_mbs, chosen.changed_mbs, chosen.refresh_q);
            // A scene change (D156): the rate control resets, as libvpx's does for one, at the
            // frame's quantizer (D270).
            if chosen.scene || *scene {
                self.rate().scene_changed(target, chosen.q);
            }
            effective_mbs = chosen.changed_mbs.saturating_mul(256);
            parts = Some(slot.parts(&chosen)?);
            info.refinement_pending = chosen.pending > 0;
        }
        // The uncompressed header, with the quantizer the frame was coded at and the length of
        // the compressed header the GPU wrote, before it.
        let compressed = slot.entropy.compressed_length()?;
        let mut uncompressed = [0u8; HEADER_ROOM];
        let size = u16::try_from(compressed).map_err(|_| Error::InvalidParams)?;
        let headers = write_uncompressed_header(&header, size, &mut uncompressed)?;
        let uncompressed = uncompressed.get(..headers).ok_or(Error::InvalidParams)?;
        // SAFETY: the frame's work is done, and no other is recorded into the slot until the
        // output, which borrows the bytes, drops and frees it, or until a raw lock is unlocked.
        let gathered = unsafe { slot.entropy.frame(uncompressed) }.and_then(|bytes| match bytes {
            Some(bytes) => Ok((bytes, bytes.len(), false)),
            // Over the cap, or past the entropy coder's room: the frame's replacement goes out,
            // and the rate control learns from the frame as it was coded, or would have been.
            None => {
                let tiles = slot.entropy.over()?.unwrap_or(0);
                let (repeat, grey) = self.replacements.split_at(1.min(self.replacements.len()));
                let coded = headers + compressed + tiles;
                let alone = info.key || header.error_resilient;
                Ok((if alone { grey } else { repeat }, coded, true))
            }
        });
        let (bytes, coded, replaced) = match gathered {
            Ok(gathered) => gathered,
            Err(e) => {
                *state = SlotState::Free;
                return Err(Error::Gpu(e));
            }
        };
        info.replaced = replaced;
        // A replaced frame's state is the frame before's, its picture still to be coded.
        info.refinement_pending |= replaced;
        if !replaced {
            self.sent.add(ticket.0);
        }
        let size = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
        self.rate().update(&Coded {
            key: info.key,
            q: info.base_q_idx,
            effective_mbs,
            parts,
            coded_bytes: size(coded),
            sent_bytes: size(bytes.len()),
            target,
        });
        *state = SlotState::Locked {
            header: (!info.replaced).then_some(header),
            raw: raw.then_some(ticket),
        };
        Ok((index, info, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From index 100 on a 10-bit step is within 2% of four 8-bit ones: what the kernels take at an
    /// index is then the 8-bit entry on the scale of 10-bit samples, 4 for a sum of differences and
    /// 16 for one of squares. An entry on another scale would still code frames that decode.
    #[test]
    fn the_p_frames_table_follows_the_depth() {
        let near = |ten: u32, eight: u32, scale: u32| ten.abs_diff(scale * eight) * 25 <= ten;
        let [eight, ten] = [(40, Profile::Zero), (46, Profile::Two)]
            .map(|(best, profile)| p_frame_table((best, 255), profile));
        for q in 100..256 {
            let (eight, ten) = (&eight.picked[q], &ten.picked[q]);
            for (a, b) in [(ten.quant_y, eight.quant_y), (ten.quant_uv, eight.quant_uv)] {
                let [a, b] = [a.dequant, b.dequant].map(|steps| steps.map(i32::unsigned_abs));
                assert!(near(a[0], b[0], 4) && near(a[1], b[1], 4), "{q}");
            }
            assert!(near(ten.rdmult, eight.rdmult, 16), "{q}");
            assert_eq!(ten.sad_per_bit, 4 * eight.sad_per_bit, "{q}");
            let levels = [ten, eight].map(|entry| entry.levels.lvl[0][0][0]);
            assert!(levels[0].abs_diff(levels[1]) <= 1, "{q}");
        }
        // At finer indices, where they part, each depth's own: at 50 a 10-bit step is 11% finer.
        let step = |table: &Table| table.picked[50].quant_y.dequant[1];
        assert!(step(&ten) * 10 < 37 * step(&eight));
        // The refresh quantizers are those the host's rate control picks by.
        for (table, best, profile) in [(&eight, 40, Profile::Zero), (&ten, 46, Profile::Two)] {
            let mut rate = Rate::cbr(4_000_000, (60, 1));
            rate.q_range = (best, 255);
            let config = rate.config(1920, 1080, profile, true, false).unwrap();
            let pick = RateControl::new(config).unwrap().plan(false, 0).pick;
            assert!(
                pick.refresh_q
                    .iter()
                    .zip(&table.picked)
                    .all(|(&q, entry)| u32::from(q) == entry.refresh_q)
            );
        }
    }
}
