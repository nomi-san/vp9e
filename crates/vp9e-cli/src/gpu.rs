//! Frames coded on the GPU, on CUDA or Vulkan, each checkable against the CPU reference encoder
//! given the same decisions: the same motion vectors, skip flags, levels and loop filtered
//! reconstruction, and the same bytes. Each P frame predicts from the frame before it, which stays
//! on the GPU.
//!
//! - Test streams: the key frame on decisions of the GPU's own, the P frames on random decisions
//!   of the host's; the last P frame, which repeats its reference, is the CPU's.
//! - Sequences: raw pictures, the key frame in 16x16 blocks, the P frames in 16x16 blocks whose
//!   modes the GPU decides from its motion search, but for the superblocks whose source has not
//!   changed: those are static blocks in the static segment.

use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput};
use vp9e::frame::{FrameOutput, block_info};
use vp9e::inter::{InterCoder, InterFrameParams};
use vp9e::intra::{IntraCoder, IntraFrameParams, IntraPolicy, partition};
use vp9e::loopfilter::{FilterParams, FrameFilter};
use vp9e::motion::{MotionOutput, MotionParams, MotionSearch};
use vp9e::source::GpuPicture;
use vp9e::statics::{ChangeDetector, SETTLE_FRAMES, StaticMap, segmentation, static_block};
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::cost;
use vp9e_core::frame::{Frame, Levels, write_headers};
use vp9e_core::header::{
    FrameHeader, InterpFilter, LoopFilter, LoopFilterDeltas, Quantization, TileLayout,
    tile_cols_log2_range,
};
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame};
use vp9e_core::probs::FrameContext;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{
    Layout, Picture, encode_inter_frame, encode_key_frame, static_superblocks,
};
use vp9e_ref::loopfilter::{Deltas, levels, loop_filter};
use vp9e_ref::streams::{
    DecoderState, GPU_INTRA_MODES, Rng, StreamConfig, TestStream, assign_segments, copy_frame,
    inter_header, key_header, last_only, random_gpu_inter_grid, random_gpu_segmentation,
    random_inter_params, random_loop_filter, synthetic_picture,
};

/// What the GPU made of a frame, read back.
struct Coded {
    recon: Picture,
    levels: [Vec<i32>; 3],
    grid: Vec<BlockInfo>,
    /// The headers the host wrote, then the tiles the GPU coded.
    frame: Vec<u8>,
}

/// How `vp9e-cli encode` codes a sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncodeSettings {
    pub width: usize,
    pub height: usize,
    pub base_q_idx: u8,
    /// Check every frame against the CPU reference encoder given the same decisions.
    pub check: bool,
}

/// A frame's bytes, and the MD5 of its reconstruction's visible samples.
pub(crate) type Encoded = (Vec<u8>, [u8; 16]);

/// The GPU's coders on one device.
pub(crate) trait GpuCoders {
    /// The test stream of `config`, its key frame in squares of `block`.
    fn stream(&self, config: &StreamConfig, block: BlockSize) -> Result<TestStream, String>;

    /// Codes `sources`, the first as a key frame in 16x16 blocks, the others as P frames whose
    /// blocks, 16x16 too, the GPU decides from its motion search.
    fn encode(
        &self,
        settings: &EncodeSettings,
        sources: &mut dyn Iterator<Item = Result<Picture, String>>,
    ) -> Result<Vec<Encoded>, String>;
}

/// The coders on `runtime`, `cuda` or `vulkan:N` for the loader's Nth Vulkan device, and the
/// device's name.
pub(crate) fn coders(runtime: &str) -> Result<(Box<dyn GpuCoders>, String), String> {
    fn boxed<G: Gpu + 'static>(gpu: G) -> Result<(Box<dyn GpuCoders>, String), String> {
        let name = gpu.name().to_owned();
        Ok((Box::new(Coders::new(gpu)?), name))
    }
    match runtime.split_once(':') {
        None if runtime == "cuda" => boxed(CudaDevice::open(0).map_err(gpu_error)?),
        Some(("vulkan", index)) => {
            let index: usize = index
                .parse()
                .map_err(|_| format!("no Vulkan device {index}"))?;
            let instance = VulkanInstance::new().map_err(gpu_error)?;
            let physical = instance.physical_devices().map_err(gpu_error)?;
            let device = *physical
                .get(index)
                .ok_or(format!("no Vulkan device {index}"))?;
            boxed(instance.open(device).map_err(gpu_error)?)
        }
        _ => Err(format!("unknown GPU runtime {runtime}")),
    }
}

struct Coders<G: Gpu> {
    gpu: G,
    intra: IntraCoder<G::Kernel>,
    inter: InterCoder<G::Kernel, G::Buffer>,
    motion: MotionSearch<G::Kernel, G::Buffer>,
    changes: ChangeDetector<G::Kernel>,
    filter: FrameFilter<G::Kernel>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

/// A key frame and its partition policy, or an inter frame, its decisions, and with static
/// superblocks the previous frame's source, against which they are found.
enum Kind<'a, B> {
    Key(IntraFrameParams),
    Inter(InterFrameParams<'a, B>, Option<&'a Picture>),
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

/// A sequence frame's loop filter, as libvpx's realtime mode sets it: the level from the
/// quantizer ([`cost::filter_level`]), sharpness 0, and the default adjustments by reference
/// and mode, unchanged.
fn loop_filter_of(base_q_idx: u8, key_frame: bool) -> LoopFilter {
    LoopFilter {
        level: cost::filter_level(base_q_idx, key_frame),
        sharpness: 0,
        deltas: Some(LoopFilterDeltas::default()),
    }
}

/// `recon`, a frame of `grid`'s blocks, loop filtered on the CPU as `filter` says.
fn cpu_filter(recon: &mut Picture, grid: &[BlockInfo], layout: &Layout, filter: &FilterParams) {
    loop_filter(recon, grid, layout, &filter.levels, filter.sharpness);
}

/// The bytes the CPU writer makes of a coded frame, after a frame with the grid `prev`, and with
/// `prev_segment_ids` the decoder's segment map before it.
fn cpu_bytes(
    header: FrameHeader,
    tx_mode: TxMode,
    coded: &Coded,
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

impl<G: Gpu> Coders<G> {
    fn new(gpu: G) -> Result<Self, String> {
        Ok(Self {
            intra: IntraCoder::new(&gpu).map_err(gpu_error)?,
            inter: InterCoder::new(&gpu).map_err(gpu_error)?,
            motion: MotionSearch::new(&gpu).map_err(gpu_error)?,
            changes: ChangeDetector::new(&gpu).map_err(gpu_error)?,
            filter: FrameFilter::new(&gpu).map_err(gpu_error)?,
            entropy: EntropyCoder::new(&gpu).map_err(gpu_error)?,
            gpu,
        })
    }
}

impl<G: Gpu> GpuCoders for Coders<G> {
    /// The test stream of `config`: its key frame coded by the GPU in squares of `block`, its P
    /// frames on the GPU for decisions of [`random_gpu_inter_grid`], each checked against the CPU
    /// reference, then the CPU's repeat P frame.
    fn stream(&self, config: &StreamConfig, block: BlockSize) -> Result<TestStream, String> {
        let (width, height, tx_mode) = (config.width, config.height, config.tx_mode);
        let mut rng = Rng::new(config.seed);
        let layout = Layout::new(width, height, config.tiles.log2_cols, tx_mode);
        let outputs = [
            FrameOutput::new(&self.gpu, width, height).map_err(gpu_error)?,
            FrameOutput::new(&self.gpu, width, height).map_err(gpu_error)?,
        ];

        let source = synthetic_picture(width, height, &mut rng);
        let mut header = key_header(width, height, config.tiles, config.base_q_idx);
        header.loop_filter = random_loop_filter(&mut rng, config.base_q_idx);
        // A key frame resets what the decoder keeps: the loop filter's adjustments and the
        // segment map.
        let mut state = DecoderState::reset(layout.mi_rows * layout.mi_cols);
        let filter = filter_params(&header, &mut state.deltas, tx_mode);
        let quantization = header.quantization;
        let params = IntraFrameParams {
            policy: IntraPolicy { block, tx_mode },
            tiles: config.tiles,
            quantization,
        };
        let kind = Kind::Key(params);
        let coded = self.code(&source, &header, tx_mode, &kind, &filter, &outputs[0])?;
        let mut grid = coded.grid.clone();
        let mut cpu = encode_key_frame(&source, &mut grid, &layout, &quantization);
        cpu_filter(&mut cpu.recon, &grid, &layout, &filter);
        if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
            return Err("the GPU's key frame differs from the CPU reference encoder's".into());
        }
        if coded.frame != cpu_bytes(header, tx_mode, &coded, None, None)? {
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
                decisions: &decisions,
                motion: None,
                statics: None,
                last: &last.recon,
                prev: Some(last),
                tiles: config.tiles,
                tx_mode,
                quantization,
                filter: inter.interp_filter,
                allow_high_precision_mv: inter.allow_high_precision_mv,
            };
            let kind = Kind::Inter(params, None);
            let coded = self.code(&source, &header, tx_mode, &kind, &filter, out)?;
            let mut grid = decisions;
            let mut cpu = encode_inter_frame(
                &source,
                &mut grid,
                &layout,
                &quantization,
                &inter,
                &prev.recon,
                Some(&prev.grid),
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

    fn encode(
        &self,
        settings: &EncodeSettings,
        sources: &mut dyn Iterator<Item = Result<Picture, String>>,
    ) -> Result<Vec<Encoded>, String> {
        let &EncodeSettings {
            width,
            height,
            base_q_idx,
            check,
        } = settings;
        let tx_mode = TxMode::Allow32x32;
        // As many tile columns as the width allows, up to four, and four tile rows from a
        // megapixel on: one GPU thread codes each tile.
        let (_, max_cols) = tile_cols_log2_range(u32::try_from(width).unwrap_or(u32::MAX));
        let tiles = TileLayout {
            log2_cols: max_cols.min(2),
            log2_rows: if width * height >= 1 << 20 { 2 } else { 0 },
        };
        let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
        let quantization = Quantization {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        };
        // The partition: the kernel decides each block's modes and skip.
        let blocks: Vec<BlockInfo> = partition(layout.mi_rows, layout.mi_cols, BlockSize::B16x16)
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
            })
            .collect();
        let inter = last_only(InterpFilter::Regular, true);
        let outputs = [
            FrameOutput::new(&self.gpu, width, height).map_err(gpu_error)?,
            FrameOutput::new(&self.gpu, width, height).map_err(gpu_error)?,
        ];
        let motion = MotionOutput::new(&self.gpu, width, height).map_err(gpu_error)?;
        let statics = StaticMap::new(&self.gpu, width, height).map_err(gpu_error)?;
        // The CPU's counts of unchanged frames, for the check.
        let mut ages = vec![0; width.div_ceil(64) * height.div_ceil(64)];
        // The static blocks: the largest squares the frame's edges allow.
        let largest = partition(layout.mi_rows, layout.mi_cols, BlockSize::B64x64);
        // The loop filter's adjustments: the key frame, first, starts from the defaults.
        let mut deltas = Deltas::DEFAULT;
        let mut frames = Vec::new();
        let mut prev: Option<(Coded, Picture)> = None;
        for (n, source) in sources.enumerate() {
            let source = source?;
            if (source.width, source.height) != (width, height) {
                return Err(format!("frame {n} is not {width}x{height}"));
            }
            let coded = match &prev {
                None => {
                    // The key frame restarts the superblocks' counts of unchanged frames.
                    let gpu = &self.gpu;
                    let mut batch = gpu.batch().map_err(gpu_error)?;
                    statics.restart(gpu, &mut batch).map_err(gpu_error)?;
                    gpu.wait(&gpu.submit(batch).map_err(gpu_error)?)
                        .map_err(gpu_error)?;
                    ages.fill(0);
                    let mut header = key_header(width, height, tiles, base_q_idx);
                    header.loop_filter = loop_filter_of(base_q_idx, true);
                    let filter = filter_params(&header, &mut deltas, tx_mode);
                    let params = IntraFrameParams {
                        policy: IntraPolicy {
                            block: BlockSize::B16x16,
                            tx_mode,
                        },
                        tiles,
                        quantization,
                    };
                    let kind = Kind::Key(params);
                    let coded =
                        self.code(&source, &header, tx_mode, &kind, &filter, &outputs[0])?;
                    if check {
                        let mut grid = coded.grid.clone();
                        let mut cpu = encode_key_frame(&source, &mut grid, &layout, &quantization);
                        cpu_filter(&mut cpu.recon, &grid, &layout, &filter);
                        if grid != coded.grid
                            || cpu.levels != coded.levels
                            || cpu.recon != coded.recon
                            || coded.frame != cpu_bytes(header, tx_mode, &coded, None, None)?
                        {
                            return Err("frame 0 differs from the CPU reference's".into());
                        }
                    }
                    coded
                }
                Some((prev, prev_source)) => {
                    let mut header = inter_header(width, height, tiles, base_q_idx, inter);
                    header.loop_filter = loop_filter_of(base_q_idx, false);
                    header.segmentation = segmentation();
                    let filter = filter_params(&header, &mut deltas, tx_mode);
                    let (last, out) = (&outputs[(n - 1) % 2], &outputs[n % 2]);
                    let params = InterFrameParams {
                        decisions: &blocks,
                        motion: Some(&motion),
                        statics: Some(&statics),
                        last: &last.recon,
                        prev: Some(last),
                        tiles,
                        tx_mode,
                        quantization,
                        filter: inter.interp_filter,
                        allow_high_precision_mv: inter.allow_high_precision_mv,
                    };
                    let kind = Kind::Inter(params, Some(prev_source));
                    let coded = self.code(&source, &header, tx_mode, &kind, &filter, out)?;
                    if check {
                        // Static superblocks hold static blocks, the others the 16x16 blocks.
                        let found = static_superblocks(
                            &source,
                            prev_source,
                            &prev.grid,
                            &mut ages,
                            SETTLE_FRAMES,
                        );
                        let sb_cols = layout.mi_cols.div_ceil(8);
                        let cells = coded.grid.iter().enumerate().all(|(i, block)| {
                            let (r, c) = (i / layout.mi_cols, i % layout.mi_cols);
                            if found[r / 8 * sb_cols + c / 8] {
                                *block == static_block(largest[i])
                            } else {
                                block.segment_id == 0 && block.size == blocks[i].size
                            }
                        });
                        if !cells {
                            return Err(format!("frame {n}'s static superblocks differ"));
                        }
                        // The GPU's decisions, which the CPU must code to the same frame.
                        let mut grid = coded.grid.clone();
                        let mut cpu = encode_inter_frame(
                            &source,
                            &mut grid,
                            &layout,
                            &quantization,
                            &inter,
                            &prev.recon,
                            Some(&prev.grid),
                        );
                        cpu_filter(&mut cpu.recon, &grid, &layout, &filter);
                        // Every P frame updates the segment map, the key frame clears it.
                        let map: Vec<u8> = prev.grid.iter().map(|b| b.segment_id).collect();
                        if grid != coded.grid
                            || cpu.levels != coded.levels
                            || cpu.recon != coded.recon
                            || coded.frame
                                != cpu_bytes(header, tx_mode, &coded, Some(&prev.grid), Some(&map))?
                        {
                            return Err(format!("frame {n} differs from the CPU reference's"));
                        }
                    }
                    coded
                }
            };
            frames.push((coded.frame.clone(), coded.recon.md5()));
            prev = Some((coded, source));
        }
        Ok(frames)
    }
}

impl<G: Gpu> Coders<G> {
    /// Uploads `source`, codes it into `out`, loop filters it as `filter` says, and reads
    /// everything back.
    fn code(
        &self,
        source: &Picture,
        header: &FrameHeader,
        tx_mode: TxMode,
        kind: &Kind<'_, G::Buffer>,
        filter: &FilterParams,
        out: &FrameOutput<G::Buffer>,
    ) -> Result<Coded, String> {
        let gpu = &self.gpu;
        let (width, height) = (source.width, source.height);
        let gpu_source = GpuPicture::new(gpu, width, height).map_err(gpu_error)?;
        let tiles = 1 << (header.tiles.log2_cols + header.tiles.log2_rows);
        // Twice a tile's share of the frame at 16 bytes a pixel, which no tile comes near.
        let capacity = (1 << 16) + 32 * width * height / tiles;
        let tile_out = EntropyOutput::new(gpu, tiles, capacity).map_err(gpu_error)?;
        let mut batch = gpu.batch().map_err(gpu_error)?;
        let mut keep = Vec::new();
        let mut keep_pictures = Vec::new();
        for (plane, dst) in source.planes.iter().zip(&gpu_source.planes) {
            let host = gpu.alloc(plane.len(), Memory::Host).map_err(gpu_error)?;
            host.write(0, plane).map_err(gpu_error)?;
            gpu.copy(&mut batch, &host, 0, dst, 0, plane.len())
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
            Kind::Inter(params, prev_source) => {
                if let (Some(statics), Some(prev), Some(prev_frame)) =
                    (params.statics, prev_source, params.prev)
                {
                    let prev_gpu = GpuPicture::new(gpu, width, height).map_err(gpu_error)?;
                    for (plane, dst) in prev.planes.iter().zip(&prev_gpu.planes) {
                        let host = gpu.alloc(plane.len(), Memory::Host).map_err(gpu_error)?;
                        host.write(0, plane).map_err(gpu_error)?;
                        gpu.copy(&mut batch, &host, 0, dst, 0, plane.len())
                            .map_err(gpu_error)?;
                        keep.push(host);
                    }
                    self.changes
                        .record(gpu, &mut batch, &gpu_source, &prev_gpu, prev_frame, statics)
                        .map_err(gpu_error)?;
                    keep_pictures.push(prev_gpu);
                }
                if let Some(motion) = params.motion {
                    let search = MotionParams {
                        filter: params.filter,
                        allow_high_precision_mv: params.allow_high_precision_mv,
                    };
                    self.motion
                        .record(
                            gpu,
                            &mut batch,
                            &gpu_source,
                            params.last,
                            &search,
                            params.statics,
                            motion,
                        )
                        .map_err(gpu_error)?;
                }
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
        let mut picture = Picture::new(width, height, 0);
        for (plane, host) in picture.planes.iter_mut().zip(&recon) {
            host.read(0, plane).map_err(gpu_error)?;
        }
        let mut levels_read = Vec::with_capacity(3);
        for host in &levels {
            levels_read.push(words(host)?.into_iter().map(u32::cast_signed).collect());
        }
        let cells = words(&grid)?
            .into_iter()
            .zip(words(&mvs)?)
            .map(|(cell, mv)| block_info(cell, mv).ok_or("a malformed mode-info cell"))
            .collect::<Result<Vec<_>, _>>()?;

        let mut frame = vec![0; 1024];
        let len = write_headers(header, tx_mode, &mut frame).map_err(|e| format!("{e:?}"))?;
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
