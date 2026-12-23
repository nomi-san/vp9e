//! Frames coded on the GPU, on CUDA or Vulkan, each checkable against the CPU reference encoder
//! given the same decisions: the same motion vectors, skip flags, levels and loop filtered
//! reconstruction, and the same bytes. Each P frame predicts from the frame before it, which stays
//! on the GPU.
//!
//! - Test streams: the key frame on decisions of the GPU's own, the P frames on random decisions
//!   of the host's; the last P frame, which repeats its reference, is the CPU's.
//! - Sequences: raw pictures, coded by a [`Session`], each frame read back for the checks.

use std::time::Duration;

use vp9e::codec::Codec;
use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput, SymbolRoom};
use vp9e::frame::{Decisions, FrameOutput, block_info};
use vp9e::inter::{InterCoder, InterFrameParams};
use vp9e::intra::{IntraCoder, IntraFrameParams, partition};
use vp9e::loopfilter::{FilterParams, FrameFilter};
use vp9e::rate::{Rate, RateMode};
use vp9e::session::{
    Color, Content, Error as SessionError, Input, Picture as SessionPicture, Readback, Session,
    SessionParams, tx_mode,
};
use vp9e::source::GpuPicture;
use vp9e::statics::{REFRESH_SEGMENT, SETTLE_FRAMES, static_block};
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels, write_uncompressed_header};
use vp9e_core::header::{FrameHeader, FrameType, Profile};
use vp9e_core::loopfilter::{Deltas, levels};
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_core::rate::Change;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{
    Layout, Picture, encode_inter_frame, encode_key_frame, superblock_changes, tints,
};
use vp9e_ref::loopfilter::loop_filter;
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{
    DecoderState, GPU_INTRA_MODES, Rng, StreamConfig, TestStream, assign_segments, copy_frame,
    inter_header, key_header, key_tx_mode, random_gpu_inter_grid, random_gpu_segmentation,
    random_inter_params, random_loop_filter, synthetic_picture,
};

use crate::OracleStream;

/// What the GPU made of a frame, read back.
struct Coded<S> {
    recon: Picture<S>,
    levels: [Vec<i32>; 3],
    grid: Vec<BlockInfo>,
    /// The uncompressed header the host wrote, then the compressed header and the tiles the GPU
    /// coded.
    frame: Vec<u8>,
}

/// How `vp9e-cli encode` codes a sequence. Frame `n`'s timestamp is `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncodeSettings {
    pub width: usize,
    pub height: usize,
    pub rate: Rate,
    pub color: Color,
    pub content: Content,
    /// Check every frame against the CPU reference encoder given the same decisions.
    pub check: bool,
}

/// A frame: its bytes, its quantizer index, the MD5 of the picture a decoder shows for it, and
/// whether it came out over the cap and was replaced.
pub(crate) struct Encoded {
    pub bytes: Vec<u8>,
    pub q: u8,
    pub md5: [u8; 16],
    pub replaced: bool,
}

/// The MD5 of a flat grey picture's visible samples: a replaced key frame's.
fn grey_md5<S: Sample>(width: usize, height: usize) -> [u8; 16] {
    Picture::new(width, height, S::clip(1 << (S::BIT_DEPTH - 1))).md5()
}

/// The GPU's coders on one device.
pub(crate) trait GpuCoders {
    /// The test stream of `config`, its key frame in squares of `block`.
    fn stream(&self, config: &StreamConfig, block: BlockSize) -> Result<OracleStream, String>;
}

/// The coders of `profile`'s frames on `runtime`, `cuda` or `vulkan:N` for the loader's Nth Vulkan
/// device, and the device's name.
pub(crate) fn coders(
    runtime: &str,
    profile: Profile,
) -> Result<(Box<dyn GpuCoders>, String), String> {
    fn boxed<G: Gpu + 'static>(
        gpu: G,
        profile: Profile,
    ) -> Result<(Box<dyn GpuCoders>, String), String> {
        let name = gpu.name().to_owned();
        Ok((Box::new(Coders::new(gpu, profile)?), name))
    }
    match runtime.split_once(':') {
        None if runtime == "cuda" => boxed(CudaDevice::open(0).map_err(gpu_error)?, profile),
        Some(("vulkan", index)) => {
            let index: usize = index
                .parse()
                .map_err(|_| format!("no Vulkan device {index}"))?;
            let instance = VulkanInstance::new().map_err(gpu_error)?;
            let physical = instance.physical_devices().map_err(gpu_error)?;
            let device = *physical
                .get(index)
                .ok_or(format!("no Vulkan device {index}"))?;
            boxed(instance.open(device).map_err(gpu_error)?, profile)
        }
        _ => Err(format!("unknown GPU runtime {runtime}")),
    }
}

struct Coders<G: Gpu> {
    gpu: G,
    profile: Profile,
    intra: IntraCoder<G::Kernel, G::Buffer>,
    inter: InterCoder<G::Kernel, G::Buffer>,
    filter: FrameFilter<G::Kernel>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

/// A key frame and its partition policy, or an inter frame and its decisions.
enum Kind<'a, B> {
    Key(IntraFrameParams<'a, B>),
    Inter(InterFrameParams<'a, B>),
}

fn gpu_error(e: Error) -> String {
    format!("GPU: {e:?}")
}

/// How `header`'s frame is loop filtered, with `deltas` the adjustments in force before it, which
/// it updates, and the segment features the frame sends.
fn filter_params(header: &FrameHeader, deltas: &mut Deltas, tx_mode: TxMode) -> FilterParams {
    let lf = &header.loop_filter;
    deltas.update(lf);
    let seg = &header.segmentation;
    let segments = seg.data.as_ref().filter(|_| seg.enabled);
    FilterParams {
        levels: levels(lf, deltas, segments),
        sharpness: lf.sharpness,
        tx_mode,
    }
}

/// `recon`, a frame of `grid`'s blocks, loop filtered on the CPU as `filter` says.
fn cpu_filter<S: Sample>(
    recon: &mut Picture<S>,
    grid: &[BlockInfo],
    layout: &Layout,
    filter: &FilterParams,
) {
    loop_filter(recon, grid, layout, &filter.levels, filter.sharpness);
}

/// The bytes the CPU writer makes of a coded frame, after a frame with the grid `prev`, and with
/// `prev_segment_ids` the decoder's segment map before it.
fn cpu_bytes<S: Sample>(
    header: FrameHeader,
    tx_mode: TxMode,
    coded: &Coded<S>,
    prev: Option<&[BlockInfo]>,
    prev_segment_ids: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    });
    let (width, height) = (coded.recon.width, coded.recon.height);
    let mut bytes = vec![0; (1 << 16) + 16 * width * height];
    let len = Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &coded.grid,
        levels: Some(levels),
        prev_blocks: prev,
        prev_segment_ids,
    }
    .write(&mut bytes)
    .map_err(|e| format!("{e:?}"))?;
    bytes.truncate(len);
    Ok(bytes)
}

/// Codes `sources` through a session on `runtime`, `cuda` or `vulkan:N`, and returns each frame
/// with its reconstruction's MD5, the device's name and the stream's codec.
pub(crate) fn encode<S: Sample>(
    runtime: &str,
    settings: &EncodeSettings,
    sources: &mut dyn Iterator<Item = Result<Picture<S>, String>>,
) -> Result<(Vec<Encoded>, String, Codec), String> {
    match runtime.split_once(':') {
        None if runtime == "cuda" => {
            encode_on(CudaDevice::open(0).map_err(gpu_error)?, settings, sources)
        }
        Some(("vulkan", index)) => {
            let index: usize = index
                .parse()
                .map_err(|_| format!("no Vulkan device {index}"))?;
            let instance = VulkanInstance::new().map_err(gpu_error)?;
            let physical = instance.physical_devices().map_err(gpu_error)?;
            let device = *physical
                .get(index)
                .ok_or(format!("no Vulkan device {index}"))?;
            encode_on(instance.open(device).map_err(gpu_error)?, settings, sources)
        }
        _ => Err(format!("unknown GPU runtime {runtime}")),
    }
}

fn session_error(e: SessionError) -> String {
    format!("session: {e:?}")
}

/// The bytes of `samples` as sessions take them: NV12's, or P010's words, whose upper ten bits hold
/// a sample.
fn input_bytes<S: Sample>(samples: impl Iterator<Item = S>) -> Vec<u8> {
    match S::PROFILE {
        Profile::Zero => samples.flat_map(S::bytes).collect(),
        Profile::Two => samples
            .flat_map(|s| (s.value() << 6).to_le_bytes().into_iter().take(2))
            .collect(),
    }
}

/// [`encode`] on `gpu`: the session's NV12 or P010 input is the picture's luma as it is and its
/// chroma interleaved, and each frame is read back.
fn encode_on<S: Sample, G: Gpu>(
    gpu: G,
    settings: &EncodeSettings,
    sources: &mut dyn Iterator<Item = Result<Picture<S>, String>>,
) -> Result<(Vec<Encoded>, String, Codec), String> {
    let &EncodeSettings {
        width,
        height,
        rate,
        color,
        content,
        check,
    } = settings;
    let params = SessionParams {
        profile: S::PROFILE,
        color,
        content,
        readback: true,
        ..SessionParams::new(width, height, rate)
    };
    let session = Session::new(gpu, params).map_err(session_error)?;
    let name = session.gpu().name().to_owned();
    let constant_q = matches!(rate.mode, RateMode::ConstantQ(_));
    let mut checker = check.then(|| Checker::new(width, height, constant_q));
    let mut frames = Vec::new();
    for (n, source) in (0u64..).zip(sources) {
        let source = source?;
        if (source.width, source.height) != (width, height) {
            return Err(format!("frame {n} is not {width}x{height}"));
        }
        let (cw, ch) = source.plane_size(1);
        let luma = &input_bytes(source.planes[0].iter().copied());
        let uv = &input_bytes((0..ch).flat_map(|row| {
            let start = row * source.strides[1];
            let (u, v) = (&source.planes[1][start..], &source.planes[2][start..]);
            u.iter().zip(v).take(cw).flat_map(|(&u, &v)| [u, v])
        }));
        let luma_pitch = source.strides[0] * size_of::<S>();
        let uv_pitch = 2 * cw * size_of::<S>();
        let input = Input {
            picture: match S::PROFILE {
                Profile::Zero => SessionPicture::Nv12 {
                    luma,
                    luma_pitch,
                    uv,
                    uv_pitch,
                },
                Profile::Two => SessionPicture::P010 {
                    luma,
                    luma_pitch,
                    uv,
                    uv_pitch,
                },
            },
            timestamp: n,
            force_key: false,
        };
        let ticket = session.encode(&input).map_err(session_error)?;
        let output = session.lock(ticket, Duration::MAX).map_err(session_error)?;
        let info = *output.info();
        if info.replaced {
            // A P frame's replacement shows the frame before again, and the session's state is
            // that frame's, as the checker's still is. A key frame's is a grey frame, whose state
            // the checker does not model.
            let md5 = match frames.last() {
                Some(Encoded { md5, .. }) if !info.key => *md5,
                _ => grey_md5::<S>(width, height),
            };
            if info.key && checker.take().is_some() {
                eprintln!("frame {n}: a key frame over the cap was replaced; the checks end");
            }
            frames.push(Encoded {
                bytes: output.bytes().to_vec(),
                q: info.base_q_idx,
                md5,
                replaced: true,
            });
            continue;
        }
        let back = output
            .readback()
            .map_err(session_error)?
            .ok_or("the session read nothing back")?;
        let coded = coded_of::<S>(&back, width, height, output.bytes())?;
        if let Some(checker) = &mut checker {
            checker
                .check(&source, &coded, back.header)
                .map_err(|e| format!("frame {n}: {e}"))?;
        }
        frames.push(Encoded {
            bytes: coded.frame.clone(),
            q: info.base_q_idx,
            md5: coded.recon.md5(),
            replaced: false,
        });
    }
    Ok((frames, name, session.codec()))
}

/// A frame as the session read it back.
fn coded_of<S: Sample>(
    back: &Readback<'_>,
    width: usize,
    height: usize,
    frame: &[u8],
) -> Result<Coded<S>, String> {
    let words = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    };
    let mut recon = Picture::new(width, height, S::default());
    for (plane, from) in recon.planes.iter_mut().zip(back.recon) {
        let len = plane.len() * size_of::<S>();
        plane.copy_from_slice(&S::read(from.get(..len).ok_or("a short reconstruction")?));
    }
    let levels = back
        .levels
        .map(|l| words(l).into_iter().map(u32::cast_signed).collect());
    let tx_mode = tx_mode(matches!(back.header.frame_type, FrameType::Key));
    let grid = words(back.cells)
        .into_iter()
        .zip(words(back.mvs))
        .map(|(cell, mv)| block_info(cell, mv, tx_mode).ok_or("a malformed mode-info cell"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Coded {
        recon,
        levels,
        grid,
        frame: frame.to_vec(),
    })
}

/// What `encode --check` keeps from frame to frame: the CPU's view of the decoder's state and of
/// the session's.
struct Checker<S> {
    width: usize,
    height: usize,
    /// A constant quantizer: every superblock a frame may refine or settle is coded.
    constant_q: bool,
    /// The loop filter's adjustments.
    deltas: Deltas,
    /// Each superblock's count of unchanged frames, and the quantizer it was last coded at.
    ages: Vec<u32>,
    last_q: Vec<u8>,
    /// The P frames' blocks before decisions, and the static blocks.
    blocks: Vec<BlockSize>,
    largest: Vec<BlockSize>,
    /// The previous frame as the GPU coded it, and its source.
    prev: Option<(Coded<S>, Picture<S>)>,
}

impl<S: Sample> Checker<S> {
    fn new(width: usize, height: usize, constant_q: bool) -> Self {
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let superblocks = width.div_ceil(64) * height.div_ceil(64);
        Self {
            width,
            height,
            constant_q,
            deltas: Deltas::DEFAULT,
            ages: vec![0; superblocks],
            last_q: vec![0; superblocks],
            blocks: partition(mi_rows, mi_cols, BlockSize::B16x16),
            largest: partition(mi_rows, mi_cols, BlockSize::B64x64),
            prev: None,
        }
    }

    /// Checks that the CPU reference codes the GPU's decisions for `source` into `coded`, frame
    /// and bytes, and that the superblocks the GPU left static are ones it could: unchanged, and
    /// neither refined nor settling by the rule of `vp9e_core::rate::pick_frame`. Which of those
    /// a frame under a bitrate refines depends on its target, which the check does not have; at
    /// a constant quantizer it codes them all. Superblocks in the refresh segment must be ones
    /// the frame could refresh (D137): changed, last coded coarser than the segment's quantizer,
    /// in a frame that changes at least three quarters of its macroblocks; which of them the
    /// rotating scan took the check does not follow.
    fn check(
        &mut self,
        source: &Picture<S>,
        coded: &Coded<S>,
        header: FrameHeader,
    ) -> Result<(), String> {
        let key = matches!(header.frame_type, FrameType::Key);
        let tx_mode = tx_mode(key);
        let layout = Layout::new(self.width, self.height, header.tiles.log2_cols, tx_mode);
        let quantization = header.quantization;
        if key {
            self.deltas = Deltas::DEFAULT;
            self.ages.fill(0);
            self.last_q.fill(quantization.base_q_idx);
        }
        let filter = filter_params(&header, &mut self.deltas, tx_mode);
        let mut grid = coded.grid.clone();
        let (mut cpu, bytes) = match (&self.prev, key) {
            (Some((prev, prev_source)), false) => {
                let FrameType::Inter(inter) = header.frame_type else {
                    return Err("a P frame without inter parameters".into());
                };
                // Static superblocks hold static blocks, the others the 16x16 blocks, some merged
                // into 32x32 and 64x64 blocks.
                let changes = superblock_changes(
                    source,
                    prev_source,
                    &prev.grid,
                    &mut self.ages,
                    SETTLE_FRAMES,
                );
                let sb_cols = layout.mi_cols.div_ceil(8);
                let mut fixed = vec![true; changes.len()];
                for (i, block) in coded.grid.iter().enumerate() {
                    let (r, c) = (i / layout.mi_cols, i % layout.mi_cols);
                    let sb = r / 8 * sb_cols + c / 8;
                    if *block != static_block(self.largest[i]) {
                        fixed[sb] = false;
                    }
                }
                let q = quantization.base_q_idx;
                // The superblocks refreshed at the refresh segment's quantizer, in a frame that
                // changes at least three quarters of its macroblocks.
                let rq = quantization
                    .of_segment(&header.segmentation, REFRESH_SEGMENT)
                    .base_q_idx;
                let mut refreshed = vec![false; changes.len()];
                for (i, block) in coded.grid.iter().enumerate() {
                    if block.segment_id == REFRESH_SEGMENT {
                        refreshed[i / layout.mi_cols / 8 * sb_cols + i % layout.mi_cols / 8] = true;
                    }
                }
                if refreshed.contains(&true) {
                    let mbs = |sb: usize| {
                        let (row, col) = (sb / sb_cols * 8, sb % sb_cols * 8);
                        let rows = (layout.mi_rows - row).min(8);
                        let cols = (layout.mi_cols - col).min(8);
                        rows.div_ceil(2) * cols.div_ceil(2)
                    };
                    let all: usize = (0..changes.len()).map(mbs).sum();
                    let changed: usize = (0..changes.len())
                        .filter(|&sb| changes[sb] == Change::Changed)
                        .map(mbs)
                        .sum();
                    if changed * 4 < all * 3 || rq >= q {
                        return Err(format!(
                            "a frame changing {changed} of {all} macroblocks at q {q} refreshed \
                             at q {rq}"
                        ));
                    }
                }
                for (sb, ((change, &fixed), last)) in
                    changes.iter().zip(&fixed).zip(&mut self.last_q).enumerate()
                {
                    let candidate = *last > q || (*last == q && *change == Change::Unsettled);
                    let allowed = match change {
                        Change::Changed => !fixed && (!refreshed[sb] || *last > rq),
                        Change::Unsettled | Change::Settled => {
                            !refreshed[sb]
                                && (candidate || fixed)
                                && (!self.constant_q || !candidate || !fixed)
                        }
                    };
                    if !allowed {
                        return Err(format!(
                            "superblock {sb} ({change:?}, last q {last}, q {q}) is {}",
                            if refreshed[sb] {
                                "refreshed"
                            } else if fixed {
                                "static"
                            } else {
                                "coded"
                            }
                        ));
                    }
                    if refreshed[sb] {
                        *last = rq;
                    } else if !fixed {
                        *last = q;
                    }
                }
                let cells = coded.grid.iter().enumerate().all(|(i, block)| {
                    let (r, c) = (i / layout.mi_cols, i % layout.mi_cols);
                    let sb = r / 8 * sb_cols + c / 8;
                    let merged = self.blocks[i] == BlockSize::B16x16
                        && matches!(block.size, BlockSize::B32x32 | BlockSize::B64x64);
                    let segment = if refreshed[sb] { REFRESH_SEGMENT } else { 0 };
                    fixed[sb]
                        || (block.segment_id == segment && (block.size == self.blocks[i] || merged))
                });
                if !cells {
                    return Err("the coded superblocks hold other blocks".into());
                }
                let cpu = encode_inter_frame(
                    source,
                    &mut grid,
                    &layout,
                    &quantization,
                    &header.segmentation,
                    &inter,
                    &prev.recon,
                    Some(&prev.grid),
                    &tints(&coded.grid, &layout, &coded.levels, coded.recon.strides),
                    &changes
                        .iter()
                        .map(|&c| c != Change::Changed)
                        .collect::<Vec<_>>(),
                );
                // Every P frame updates the segment map, the key frame clears it.
                let map: Vec<u8> = prev.grid.iter().map(|b| b.segment_id).collect();
                (
                    cpu,
                    cpu_bytes(header, tx_mode, coded, Some(&prev.grid), Some(&map))?,
                )
            }
            _ => (
                encode_key_frame(source, &mut grid, &layout, &quantization),
                cpu_bytes(header, tx_mode, coded, None, None)?,
            ),
        };
        cpu_filter(&mut cpu.recon, &grid, &layout, &filter);
        if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
            return Err("the frame differs from the CPU reference's".into());
        }
        if bytes != coded.frame {
            return Err("the bytes differ from the CPU writer's".into());
        }
        self.prev = Some((
            Coded {
                recon: coded.recon.clone(),
                levels: coded.levels.clone(),
                grid: coded.grid.clone(),
                frame: Vec::new(),
            },
            source.clone(),
        ));
        Ok(())
    }
}

impl<G: Gpu> Coders<G> {
    fn new(gpu: G, profile: Profile) -> Result<Self, String> {
        Ok(Self {
            intra: IntraCoder::new(&gpu, profile).map_err(gpu_error)?,
            inter: InterCoder::new(&gpu, profile).map_err(gpu_error)?,
            filter: FrameFilter::new(&gpu, profile).map_err(gpu_error)?,
            entropy: EntropyCoder::new(&gpu, profile).map_err(gpu_error)?,
            profile,
            gpu,
        })
    }
}

impl<G: Gpu> GpuCoders for Coders<G> {
    fn stream(&self, config: &StreamConfig, block: BlockSize) -> Result<OracleStream, String> {
        match self.profile {
            Profile::Zero => self.stream_of::<u8>(config, block).map(OracleStream::from),
            Profile::Two => self.stream_of::<u16>(config, block).map(OracleStream::from),
        }
    }
}

impl<G: Gpu> Coders<G> {
    /// The test stream of `config`: its key frame coded by the GPU in squares of `block`, its P
    /// frames on the GPU for decisions of [`random_gpu_inter_grid`], each checked against the CPU
    /// reference, then the CPU's repeat P frame. Under `Select` the key frame takes `Allow32x32`.
    fn stream_of<S: Sample>(
        &self,
        config: &StreamConfig,
        block: BlockSize,
    ) -> Result<TestStream<S>, String> {
        let (width, height, tx_mode) = (config.width, config.height, config.tx_mode);
        let mut rng = Rng::new(config.seed);
        let layout = Layout::new(width, height, config.tiles.log2_cols, tx_mode);
        let key_layout = Layout {
            tx_mode: key_tx_mode(tx_mode),
            ..layout
        };
        let outputs = [
            FrameOutput::new(&self.gpu, width, height, self.profile).map_err(gpu_error)?,
            FrameOutput::new(&self.gpu, width, height, self.profile).map_err(gpu_error)?,
        ];

        let source = synthetic_picture::<S>(width, height, &mut rng);
        let mut header = key_header(width, height, config.tiles, config.base_q_idx);
        header.profile = S::PROFILE;
        header.loop_filter = random_loop_filter(&mut rng, config.base_q_idx);
        // A key frame resets what the decoder keeps: the loop filter's adjustments and the
        // segment map.
        let mut state = DecoderState::reset(layout.mi_rows * layout.mi_cols);
        let filter = filter_params(&header, &mut state.deltas, key_layout.tx_mode);
        let quantization = header.quantization;
        let partition = Decisions::partition(&self.gpu, width, height, block).map_err(gpu_error)?;
        let params = IntraFrameParams {
            partition: &partition,
            tx_mode: key_layout.tx_mode,
            tiles: config.tiles,
            quantization,
        };
        let kind = Kind::Key(params);
        let coded = self.code(
            &source,
            &header,
            key_layout.tx_mode,
            &kind,
            &filter,
            &outputs[0],
        )?;
        let mut grid = coded.grid.clone();
        let mut cpu = encode_key_frame(&source, &mut grid, &key_layout, &quantization);
        cpu_filter(&mut cpu.recon, &grid, &key_layout, &filter);
        if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
            return Err("the GPU's key frame differs from the CPU reference encoder's".into());
        }
        if coded.frame != cpu_bytes(header, key_layout.tx_mode, &coded, None, None)? {
            return Err("the GPU's key frame bytes differ from the CPU writer's".into());
        }
        let mut prev = coded;
        let mut stream = TestStream {
            frames: vec![prev.frame.clone()],
            pictures: vec![prev.recon.clone()],
        };

        for i in 0..config.inter_frames {
            if i + 1 == config.inter_frames {
                let (frame, _, picture) =
                    copy_frame(config, &mut rng, &prev.grid, &prev.recon, &mut state)
                        .map_err(|e| format!("{e:?}"))?;
                stream.frames.push(frame);
                stream.pictures.push(picture);
                break;
            }
            // A new picture, or LAST's again: then every block predicting with a zero vector is
            // left without residual.
            let source = if rng.below(2) == 0 {
                synthetic_picture(width, height, &mut rng)
            } else {
                prev.recon.clone()
            };
            let mut decisions = random_gpu_inter_grid(&layout, &mut rng);
            let inter = random_inter_params(&mut rng);
            let mut header = inter_header(width, height, config.tiles, config.base_q_idx, inter);
            header.profile = S::PROFILE;
            header.loop_filter = random_loop_filter(&mut rng, config.base_q_idx);
            // Segmentation updated in every GPU frame, so that its cells hold the decoder's map.
            header.segmentation = random_gpu_segmentation(&mut rng, false);
            assign_segments(
                &mut decisions,
                &layout,
                &header,
                &state.segment_ids,
                &GPU_INTRA_MODES,
                &mut rng,
            );
            let filter = filter_params(&header, &mut state.deltas, tx_mode);
            let (last, out) = (&outputs[i % 2], &outputs[(i + 1) % 2]);
            let params = InterFrameParams {
                decisions: &Decisions::new(&self.gpu, width, height, &decisions)
                    .map_err(gpu_error)?,
                motion: None,
                statics: None,
                last: &last.recon,
                prev: Some(last),
                tiles: config.tiles,
                tx_mode,
                quantization,
                picked: None,
                filter: inter.interp_filter,
                allow_high_precision_mv: inter.allow_high_precision_mv,
                merge: None,
                choice_rounds: 4,
            };
            let kind = Kind::Inter(params);
            let coded = self.code(&source, &header, tx_mode, &kind, &filter, out)?;
            let mut grid = decisions;
            let mut cpu = encode_inter_frame(
                &source,
                &mut grid,
                &layout,
                &quantization,
                &header.segmentation,
                &inter,
                &prev.recon,
                Some(&prev.grid),
                &[],
                &[],
            );
            cpu_filter(&mut cpu.recon, &grid, &layout, &filter);
            if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
                return Err(
                    "the GPU's inter frame differs from the CPU reference encoder's".into(),
                );
            }
            let map = Some(state.segment_ids.as_slice());
            if coded.frame != cpu_bytes(header, tx_mode, &coded, Some(&prev.grid), map)? {
                return Err("the GPU's inter frame bytes differ from the CPU writer's".into());
            }
            state.end_frame(&header, &coded.grid);
            stream.frames.push(coded.frame.clone());
            stream.pictures.push(coded.recon.clone());
            prev = coded;
        }
        Ok(stream)
    }

    /// Uploads `source`, codes it into `out`, loop filters it as `filter` says, and reads
    /// everything back.
    fn code<S: Sample>(
        &self,
        source: &Picture<S>,
        header: &FrameHeader,
        tx_mode: TxMode,
        kind: &Kind<'_, G::Buffer>,
        filter: &FilterParams,
        out: &FrameOutput<G::Buffer>,
    ) -> Result<Coded<S>, String> {
        let gpu = &self.gpu;
        let (width, height) = (source.width, source.height);
        let gpu_source = GpuPicture::new(gpu, width, height, self.profile).map_err(gpu_error)?;
        let tiles = 1 << (header.tiles.log2_cols + header.tiles.log2_rows);
        // Twice a tile's share of the frame at 16 bytes a pixel, which no tile comes near.
        let capacity = (1 << 16) + 32 * width * height / tiles;
        // The random streams' frames take up to 13 symbols a sample, and the smallest more, coded
        // past their edges; at 10 bits, up to twice as many.
        let symbols = if S::PROFILE == Profile::Two { 32 } else { 16 };
        let room = SymbolRoom::new((symbols * width * height).max(1 << 20));
        let tile_out = EntropyOutput::with_room(gpu, width, height, tiles, capacity, room)
            .map_err(gpu_error)?;
        let mut batch = gpu.batch().map_err(gpu_error)?;
        let mut keep = Vec::new();
        for (plane, dst) in source.planes.iter().zip(&gpu_source.planes) {
            let bytes: Vec<u8> = plane.iter().flat_map(|s| s.bytes()).collect();
            let host = gpu.alloc(bytes.len(), Memory::Host).map_err(gpu_error)?;
            host.write(0, &bytes).map_err(gpu_error)?;
            gpu.copy(&mut batch, &host, 0, dst, 0, bytes.len())
                .map_err(gpu_error)?;
            keep.push(host);
        }
        let prev = match kind {
            Kind::Key(params) => {
                self.intra
                    .record(gpu, &mut batch, &gpu_source, out, params)
                    .map_err(gpu_error)?;
                None
            }
            Kind::Inter(params) => {
                self.inter
                    .record(gpu, &mut batch, &gpu_source, params, out)
                    .map_err(gpu_error)?;
                params.prev
            }
        };
        self.filter
            .record(gpu, &mut batch, out, filter)
            .map_err(gpu_error)?;
        let entropy = EntropyFrame {
            header,
            tx_mode,
            blocks: out,
            prev,
            map: None,
        };
        self.entropy
            .record(gpu, &mut batch, &entropy, &tile_out)
            .map_err(gpu_error)?;
        let mut read = |buffer: &G::Buffer| -> Result<G::Buffer, String> {
            let host = gpu.alloc(buffer.size(), Memory::Host).map_err(gpu_error)?;
            gpu.copy(&mut batch, buffer, 0, &host, 0, buffer.size())
                .map_err(gpu_error)?;
            Ok(host)
        };
        let recon = out
            .recon
            .planes
            .iter()
            .map(&mut read)
            .collect::<Result<Vec<_>, _>>()?;
        let levels = out
            .levels
            .iter()
            .map(&mut read)
            .collect::<Result<Vec<_>, _>>()?;
        let grid = read(&out.grid)?;
        let mvs = read(&out.mvs)?;
        gpu.wait(&gpu.submit(batch).map_err(gpu_error)?)
            .map_err(gpu_error)?;

        let words = |buffer: &G::Buffer| -> Result<Vec<u32>, String> {
            let mut bytes = vec![0u8; buffer.size()];
            buffer.read(0, &mut bytes).map_err(gpu_error)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect())
        };
        let mut picture = Picture::new(width, height, S::default());
        for (plane, host) in picture.planes.iter_mut().zip(&recon) {
            let mut bytes = vec![0; host.size()];
            host.read(0, &mut bytes).map_err(gpu_error)?;
            *plane = S::read(&bytes);
        }
        let mut levels_read = Vec::with_capacity(3);
        for host in &levels {
            levels_read.push(words(host)?.into_iter().map(u32::cast_signed).collect());
        }
        let cells = words(&grid)?
            .into_iter()
            .zip(words(&mvs)?)
            .map(|(cell, mv)| block_info(cell, mv, tx_mode).ok_or("a malformed mode-info cell"))
            .collect::<Result<Vec<_>, _>>()?;

        let compressed = tile_out.compressed_length().map_err(gpu_error)?;
        let compressed = u16::try_from(compressed).map_err(|_| "a compressed header too long")?;
        let mut frame = vec![0; 1024];
        let len = write_uncompressed_header(header, compressed, &mut frame)
            .map_err(|e| format!("{e:?}"))?;
        frame.truncate(len);
        tile_out
            .read(&mut frame)
            .map_err(gpu_error)?
            .ok_or("a tile overflowed its slot")?;
        Ok(Coded {
            recon: picture,
            levels: levels_read
                .try_into()
                .map_err(|_| "three level planes".to_owned())?,
            grid: cells,
            frame,
        })
    }
}
