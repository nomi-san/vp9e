//! GPU inter frames against the CPU reference encoder: for the same decisions, the host's or those
//! the GPU makes from its motion search, the reference must settle the same motion vectors and
//! compute the same skip flags, levels and reconstruction, the frames' bytes must be the CPU
//! writer's, and the stream must decode to the reconstructions. Each frame predicts from the one
//! before it, which stays on the GPU, as in the encoder. The GPU's decisions must follow known
//! motion, and be the same on every runtime. Where the search finds one vector for 16x16 blocks,
//! they must merge as the CPU reference merges them, and new content must take the shapes the
//! reference gives it. Superblocks whose source has not changed must be coded as static blocks. All
//! of it at 8 bits and at 10, the same picture decided much the same way at both.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput, SymbolRoom};
use vp9e::frame::{Decisions, FrameOutput, block_info};
use vp9e::inter::{InterCoder, InterFrameParams, Merge};
use vp9e::intra::{IntraCoder, IntraFrameParams, partition};
use vp9e::motion::{MotionOutput, MotionParams, MotionSearch, SearchDepth};
use vp9e::source::GpuPicture;
use vp9e::statics::{
    ChangeDetector, REFRESH_SEGMENT, SETTLE_FRAMES, StaticMap, segmentation, static_block,
};
use vp9e_core::block::{BlockSize, TxSize, TxType};
use vp9e_core::compressed::TxMode;
use vp9e_core::cost::{self, sad_per_bit};
use vp9e_core::frame::{Frame, Levels, write_uncompressed_header};
use vp9e_core::header::{
    FrameHeader, FrameType, InterParams, InterpFilter, Profile, Quantization, SegmentData,
    SegmentFeatures, SegmentMapUpdate, Segmentation, TileLayout, tile_cols_log2_range,
};
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame};
use vp9e_core::mvref::{MvRefContext, find_mv_refs};
use vp9e_core::probs::FrameContext;
use vp9e_core::quant::{Quantizer, quantizer};
use vp9e_core::rate::Change;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_kernels::rate_pick::Picked;
use vp9e_kernels::{inter_sb, intra_sb, loop_filter, param_bytes};
use vp9e_ref::encoder::{
    Layout, Picture, blocks_in_order, encode_inter_frame, encode_key_frame, merge_blocks,
    nonzero_maps, superblock_changes, tints,
};
use vp9e_ref::fdct::forward_transform;
use vp9e_ref::inter::{predict_inter, translate};
use vp9e_ref::quant::quantize;
use vp9e_ref::sample::Sample;
use vp9e_ref::shape::shape_intra_blocks;
use vp9e_ref::streams::{
    GPU_INTRA_MODES, Rng, STREAM_TX_MODES, inter_header, key_header, last_only,
    random_gpu_inter_grid, random_inter_params, random_tiles, synthetic_picture, textured_picture,
};
use vp9e_ref::transform::reconstruct;

struct Coders<G: Gpu> {
    intra: IntraCoder<G::Kernel, G::Buffer>,
    inter: InterCoder<G::Kernel, G::Buffer>,
    motion: MotionSearch<G::Kernel, G::Buffer>,
    changes: ChangeDetector<G::Kernel>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

impl<G: Gpu> Coders<G> {
    fn new(gpu: &G, profile: Profile) -> Self {
        Self {
            intra: IntraCoder::new(gpu, profile).unwrap(),
            inter: InterCoder::new(gpu, profile).unwrap(),
            motion: MotionSearch::new(gpu, profile).unwrap(),
            changes: ChangeDetector::new(gpu, profile).unwrap(),
            entropy: EntropyCoder::new(gpu, profile).unwrap(),
        }
    }
}

/// A coded frame, read back from the GPU.
struct Coded<S> {
    recon: Picture<S>,
    levels: [Vec<i32>; 3],
    nonzero: [Vec<u32>; 3],
    grid: Vec<BlockInfo>,
    /// The uncompressed header the host wrote, then the compressed header and the tiles the GPU
    /// coded.
    bytes: Vec<u8>,
}

fn bytes_of<G: Gpu>(buffer: &G::Buffer) -> Vec<u8> {
    let mut bytes = vec![0u8; buffer.size()];
    buffer.read(0, &mut bytes).unwrap();
    bytes
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
}

/// What a frame is: a key frame, or an inter frame and its decisions, predicting from the previous
/// frame; with `Searched`, the motion search's vectors given instead of searched, and its static
/// map's words as they are.
enum Kind<'a, B> {
    Key(IntraFrameParams),
    Inter(InterFrameParams<'a, B>),
    Searched(InterFrameParams<'a, B>, &'a [u32]),
}

impl<S: Sample> Coded<S> {
    /// The corrections of the average colour of the blocks the GPU decided ([`tints`]).
    fn tints(&self, layout: &Layout) -> Vec<[i32; 2]> {
        tints(&self.grid, layout, &self.levels, self.recon.strides)
    }
}

/// `header` at the samples' bit depth.
fn of_depth<S: Sample>(header: &FrameHeader) -> FrameHeader {
    FrameHeader {
        profile: S::PROFILE,
        ..*header
    }
}

/// Uploads `source`, codes it on the GPU into `out` and reads everything back. An inter frame
/// with static superblocks finds them against `prev_source`, the previous frame's source.
#[expect(
    clippy::too_many_arguments,
    reason = "the frame's pictures, header, coding and output"
)]
fn code_on_gpu<S: Sample, G: Gpu>(
    gpu: &G,
    coders: &Coders<G>,
    source: &Picture<S>,
    prev_source: Option<&Picture<S>>,
    header: &FrameHeader,
    tx_mode: TxMode,
    kind: &Kind<'_, G::Buffer>,
    out: &FrameOutput<G::Buffer>,
) -> Coded<S> {
    let header = &of_depth::<S>(header);
    let (width, height) = (source.width, source.height);
    let gpu_source = GpuPicture::new(gpu, width, height, S::PROFILE).unwrap();
    let tiles = 1 << (header.tiles.log2_cols + header.tiles.log2_rows);
    // Any tile fits in the frame's size at 16 bytes a pixel, and its symbols at 40 a pixel: noise in
    // 32x32 transforms takes up to 36 at the finest quantizers at 10 bits, 25 at 8. Those of the
    // smallest frames, coded past their edges, take more a pixel.
    let capacity = 4096 + 16 * width * height;
    let room = SymbolRoom::new((40 * width * height).max(1 << 20));
    let entropy_out = EntropyOutput::with_room(gpu, width, height, tiles, capacity, room).unwrap();
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    let upload = |batch: &mut G::Batch, keep: &mut Vec<G::Buffer>, plane: &[S], dst: &G::Buffer| {
        let bytes: Vec<u8> = plane.iter().flat_map(|s| s.bytes()).collect();
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        gpu.copy(batch, &host, 0, dst, 0, bytes.len()).unwrap();
        keep.push(host);
    };
    let prev_gpu = GpuPicture::new(gpu, width, height, S::PROFILE).unwrap();
    for (plane, dst) in source.planes.iter().zip(&gpu_source.planes) {
        upload(&mut batch, &mut keep, plane, dst);
    }
    let prev = match kind {
        Kind::Key(params) => {
            coders
                .intra
                .record(gpu, &mut batch, &gpu_source, out, params)
                .unwrap();
            None
        }
        Kind::Inter(params) | Kind::Searched(params, ..) => {
            if let (Kind::Inter(_), Some(statics)) = (kind, params.statics) {
                let prev = prev_source.expect("the previous frame's source");
                let prev_frame = params.prev.expect("the previous frame's blocks");
                for (plane, dst) in prev.planes.iter().zip(&prev_gpu.planes) {
                    upload(&mut batch, &mut keep, plane, dst);
                }
                // No quantizer choice reads the residual's errors here: any floor.
                coders
                    .changes
                    .record(
                        gpu,
                        &mut batch,
                        &gpu_source,
                        &prev_gpu,
                        prev_frame,
                        statics,
                        0,
                    )
                    .unwrap();
            }
            if let (Kind::Searched(_, vectors), Some(motion)) = (kind, params.motion) {
                let bytes: Vec<u8> = vectors.iter().flat_map(|w| w.to_le_bytes()).collect();
                let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
                host.write(0, &bytes).unwrap();
                gpu.copy(&mut batch, &host, 0, &motion.vectors, 0, bytes.len())
                    .unwrap();
                keep.push(host);
            } else if let Some(motion) = params.motion {
                let search = MotionParams {
                    filter: params.filter,
                    allow_high_precision_mv: params.allow_high_precision_mv,
                    depth: SearchDepth::FULL,
                };
                coders
                    .motion
                    .record(
                        gpu,
                        &mut batch,
                        &gpu_source,
                        params.last,
                        &search,
                        params.statics,
                        params.prev,
                        motion,
                    )
                    .unwrap();
            }
            coders
                .inter
                .record(gpu, &mut batch, &gpu_source, params, out)
                .unwrap();
            params.prev
        }
    };
    let entropy = EntropyFrame {
        header,
        tx_mode,
        blocks: out,
        prev,
        map: None,
    };
    coders
        .entropy
        .record(gpu, &mut batch, &entropy, &entropy_out)
        .unwrap();
    let mut read = |buffer: &G::Buffer| {
        let host = gpu.alloc(buffer.size(), Memory::Host).unwrap();
        gpu.copy(&mut batch, buffer, 0, &host, 0, buffer.size())
            .unwrap();
        host
    };
    let recon: Vec<_> = out.recon.planes.iter().map(&mut read).collect();
    let levels: Vec<_> = out.levels.iter().map(&mut read).collect();
    let nonzero: Vec<_> = out.nonzero.iter().map(&mut read).collect();
    let grid = read(&out.grid);
    let mvs = read(&out.mvs);
    let counters = read(&out.intra_counters);
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    if !matches!(kind, Kind::Key(_)) {
        // Every intra block was queued once its neighbours were coded, each counted down exactly
        // as often as PREPARE counted, and no wait ran out.
        let status = words(&bytes_of::<G>(&counters)).nth(inter_sb::INTRA_STATUS);
        assert_eq!(status, Some(0), "the intra blocks' status");
    }

    let mut picture = Picture::new(width, height, S::default());
    for (plane, host) in picture.planes.iter_mut().zip(&recon) {
        *plane = S::read(&bytes_of::<G>(host));
    }
    let compressed = u16::try_from(entropy_out.compressed_length().unwrap()).unwrap();
    let mut bytes = vec![0; 1024];
    let len = write_uncompressed_header(header, compressed, &mut bytes).unwrap();
    bytes.truncate(len);
    entropy_out
        .read(&mut bytes)
        .unwrap()
        .expect("the tiles fit their slots");
    Coded {
        recon: picture,
        levels: std::array::from_fn(|p| {
            words(&bytes_of::<G>(&levels[p]))
                .map(|w| w.cast_signed())
                .collect()
        }),
        nonzero: std::array::from_fn(|p| words(&bytes_of::<G>(&nonzero[p])).collect()),
        grid: words(&bytes_of::<G>(&grid))
            .zip(words(&bytes_of::<G>(&mvs)))
            .map(|(cell, mv)| block_info(cell, mv, tx_mode).unwrap())
            .collect(),
        bytes,
    }
}

/// The bytes the CPU writer makes of a coded frame, with `prev_segment_ids` the decoder's segment
/// map before it.
fn cpu_bytes<S: Sample>(
    header: FrameHeader,
    tx_mode: TxMode,
    coded: &Coded<S>,
    prev: Option<&[BlockInfo]>,
    prev_segment_ids: Option<&[u8]>,
) -> Vec<u8> {
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    });
    let (width, height) = (coded.recon.width, coded.recon.height);
    let mut out = vec![0; (1 << 16) + 16 * width * height];
    let len = Frame {
        header: of_depth::<S>(&header),
        tx_mode,
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &coded.grid,
        levels: Some(levels),
        prev_blocks: prev,
        prev_segment_ids,
    }
    .write(&mut out)
    .unwrap();
    out.truncate(len);
    out
}

/// Decodes a stream with rusty_vp9 and returns each frame's visible planes.
fn decode<S: Sample>(frames: &[Vec<u8>]) -> Vec<[Vec<S>; 3]> {
    let mut decoder = rusty_vp9::Vp9Decoder::new();
    frames
        .iter()
        .map(|data| {
            decoder.push(data, None).unwrap();
            let frame = decoder.next_frame().unwrap();
            let (w, h) = (frame.width as usize, frame.height as usize);
            let chroma = (w.div_ceil(2), h.div_ceil(2));
            let sizes = [(w, h), chroma, chroma];
            std::array::from_fn(|p| {
                let (pw, ph) = sizes[p];
                (0..ph)
                    .flat_map(|row| {
                        let start = row * frame.strides[p];
                        S::read(&frame.planes[p][start..start + pw * size_of::<S>()])
                    })
                    .collect()
            })
        })
        .collect()
}

/// Small and odd sizes; a tall one whose superblocks at the right edge hold one column of 8x8
/// cells; and two with up to two and four tile columns over several superblock rows, so that
/// many blocks have candidates across a tile's side.
const SIZES: [(usize, usize); 11] = [
    (8, 8),
    (17, 9),
    (64, 64),
    (65, 33),
    (130, 70),
    (352, 288),
    (520, 72),
    (1100, 40),
    (136, 264),
    (520, 264),
    (1100, 200),
];

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_inter_frames_match_the_reference_encoder() {
    let gpu = CudaDevice::open(0).unwrap();
    inter_frames_match_the_reference_encoder::<u8, _>(&gpu);
    inter_frames_match_the_reference_encoder::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_inter_frames_match_the_reference_encoder() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        inter_frames_match_the_reference_encoder::<u8, _>(&gpu);
        inter_frames_match_the_reference_encoder::<u16, _>(&gpu);
    }
}

fn inter_frames_match_the_reference_encoder<S: Sample, G: Gpu>(gpu: &G) {
    let coders = Coders::new(gpu, S::PROFILE);
    let mut rng = Rng::new(0x0069_6e74_6572);
    for (width, height) in SIZES {
        for tx_mode in STREAM_TX_MODES {
            let (min, max) = tile_cols_log2_range(width as u32);
            let tiles = TileLayout {
                log2_cols: min + rng.below(u64::from(max - min) + 1) as u8,
                log2_rows: rng.below(3) as u8,
            };
            // Lossless frames take the Walsh-Hadamard transform, which the GPU does not.
            let base_q_idx = 1 + rng.below(255) as u8;
            let quantization = Quantization {
                base_q_idx,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            };
            let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
            let key_layout = Layout {
                tx_mode: vp9e::session::tx_mode(true),
                ..layout
            };
            let what = format!(
                "{width}x{height} {tx_mode:?} q {base_q_idx} {tiles:?} on {}",
                gpu.name()
            );
            let outputs = [0, 1].map(|_| FrameOutput::new(gpu, width, height, S::PROFILE).unwrap());
            let motion = MotionOutput::new(gpu, width, height).unwrap();

            // The key frame, which the GPU's intra coder decides.
            let source: Picture<S> = synthetic_picture(width, height, &mut rng);
            let header = key_header(width, height, tiles, base_q_idx);
            let params = IntraFrameParams {
                tiles,
                quantization,
            };
            let mut coded = code_on_gpu(
                gpu,
                &coders,
                &source,
                None,
                &header,
                key_layout.tx_mode,
                &Kind::Key(params),
                &outputs[0],
            );
            let mut grid = coded.grid.clone();
            let cpu = encode_key_frame(&source, &mut grid, &key_layout, &quantization);
            assert!(
                grid == coded.grid && cpu.levels == coded.levels && cpu.recon == coded.recon,
                "{what}: the key frame differs"
            );
            assert!(
                coded.bytes == cpu_bytes(header, key_layout.tx_mode, &coded, None, None),
                "{what}: the key frame's bytes differ"
            );
            let mut frames = vec![coded.bytes.clone()];
            let mut pictures = vec![coded.recon.clone()];

            // Two frames on the host's decisions, then two the GPU decides.
            for n in 1..5 {
                let decide = n > 2;
                let mut decisions = random_gpu_inter_grid(&layout, &mut rng);
                let inter = random_inter_params(&mut rng);
                // A new picture; LAST's again, where every block predicting with a zero vector is
                // left without residual; or, for the GPU's decisions, LAST's moved by a vector,
                // which the motion search can find exactly, or tinted.
                let source = match rng.below(3) {
                    0 => synthetic_picture(width, height, &mut rng),
                    1 if decide => {
                        let mut component = || rng.below(161) as i16 - 80;
                        let mv = Mv {
                            row: component(),
                            col: component(),
                        };
                        translate(&coded.recon, mv, inter.interp_filter)
                    }
                    _ if decide => {
                        let most = quantizer(&quantization, 1, S::PROFILE).dequant[0] * 3 / 16;
                        tinted(&coded.recon, 32, most, &mut rng)
                    }
                    _ => coded.recon.clone(),
                };
                if !decide {
                    // Blocks marked skipped keep their prediction.
                    for cell in &mut decisions {
                        cell.skip = rng.below(4) == 0;
                    }
                }
                let header = inter_header(width, height, tiles, base_q_idx, inter);
                let (last, out) = (&outputs[(n - 1) % 2], &outputs[n % 2]);
                let params = InterFrameParams {
                    decisions: &Decisions::new(gpu, width, height, &decisions).unwrap(),
                    motion: decide.then_some(&motion),
                    statics: None,
                    last: &last.recon,
                    prev: Some(last),
                    tiles,
                    tx_mode,
                    quantization,
                    picked: None,
                    filter: inter.interp_filter,
                    allow_high_precision_mv: inter.allow_high_precision_mv,
                    merge: None,
                    choice_rounds: 4,
                    shape_intra: false,
                };
                let gpu_coded = code_on_gpu(
                    gpu,
                    &coders,
                    &source,
                    None,
                    &header,
                    tx_mode,
                    &Kind::Inter(params),
                    out,
                );
                // The GPU's decisions, which the CPU must code to the same frame.
                let mut grid = if decide {
                    gpu_coded.grid.clone()
                } else {
                    decisions.clone()
                };
                let tints = if decide {
                    gpu_coded.tints(&layout)
                } else {
                    Vec::new()
                };
                let cpu = encode_inter_frame(
                    &source,
                    &mut grid,
                    &layout,
                    &quantization,
                    &Segmentation::default(),
                    &inter,
                    &coded.recon,
                    Some(&coded.grid),
                    &tints,
                    &[],
                );
                let what = format!("{what}, inter frame {n}, decided {decide}");
                let differing = grid.iter().zip(&gpu_coded.grid).position(|(a, b)| a != b);
                assert!(
                    differing.is_none(),
                    "{what}: cell {differing:?} differs: CPU {:?}, GPU {:?}",
                    differing.map(|i| grid[i]),
                    differing.map(|i| gpu_coded.grid[i]),
                );
                assert!(cpu.levels == gpu_coded.levels, "{what}: levels differ");
                assert!(
                    gpu_coded.nonzero
                        == nonzero_maps(
                            &layout,
                            &grid,
                            &cpu.levels,
                            cpu.recon.strides,
                            0,
                            S::PROFILE
                        ),
                    "{what}: nonzero maps differ"
                );
                assert!(
                    cpu.recon == gpu_coded.recon,
                    "{what}: reconstruction differs"
                );
                if decide {
                    // Each decided inter block has the cheapest mode that gives its vector, under
                    // the default probabilities: NEARESTMV, then NEARMV, then ZEROMV, then NEWMV.
                    let [last, golden, altref] = inter.refs.map(|r| r.sign_bias);
                    for at in blocks_in_order(&gpu_coded.grid, &layout) {
                        let block = gpu_coded.grid[at.mi_row * layout.mi_cols + at.mi_col];
                        let Prediction::Inter {
                            reference,
                            mode,
                            mv,
                        } = block.prediction
                        else {
                            continue;
                        };
                        let cx = MvRefContext {
                            grid: &gpu_coded.grid,
                            prev: Some(&coded.grid),
                            mi_rows: layout.mi_rows,
                            mi_cols: layout.mi_cols,
                            tile_cols: at.tile_start..at.tile_end,
                            sign_bias: [false, last, golden, altref],
                            allow_high_precision_mv: inter.allow_high_precision_mv,
                        };
                        let refs = find_mv_refs(&cx, at.mi_row, at.mi_col, block.size, reference);
                        let cheapest = if mv == refs.nearest {
                            InterMode::Nearest
                        } else if mv == refs.near {
                            InterMode::Near
                        } else if mv == Mv::ZERO {
                            InterMode::Zero
                        } else {
                            InterMode::New
                        };
                        assert!(
                            mode == cheapest,
                            "{what}: {mode:?} at ({}, {}) for {mv:?}, {refs:?}",
                            at.mi_row,
                            at.mi_col
                        );
                    }
                }
                let FrameType::Inter(_) = header.frame_type else {
                    unreachable!()
                };
                assert!(
                    gpu_coded.bytes
                        == cpu_bytes(header, tx_mode, &gpu_coded, Some(&coded.grid), None),
                    "{what}: the frame's bytes differ"
                );
                frames.push(gpu_coded.bytes.clone());
                pictures.push(gpu_coded.recon.clone());
                coded = gpu_coded;
            }

            for (f, (decoded, picture)) in decode(&frames).iter().zip(&pictures).enumerate() {
                for (p, plane) in decoded.iter().enumerate() {
                    assert!(
                        picture.visible(p) == *plane,
                        "{what}: decoded frame {f} plane {p} differs"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_merged_blocks_follow_the_search() {
    let gpu = CudaDevice::open(0).unwrap();
    merged_blocks_follow_the_search::<u8, _>(&gpu);
    merged_blocks_follow_the_search::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_merged_blocks_follow_the_search() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        merged_blocks_follow_the_search::<u8, _>(&gpu);
        merged_blocks_follow_the_search::<u16, _>(&gpu);
    }
}

/// Vectors for a search made up: the first two differ below a whole sample only, which the merge
/// rounds away; the last points far past the edges of small frames, where the prediction clamps
/// it.
const MADE_UP: [Mv; 5] = [
    Mv { row: 16, col: -8 },
    Mv { row: 17, col: -11 },
    Mv { row: 12, col: 4 },
    Mv { row: -40, col: 24 },
    Mv {
        row: -1000,
        col: 1200,
    },
];

/// A motion search's vectors made up for the 16x16 blocks of `layout`'s frame, in raster order:
/// in each superblock, a vector of [`MADE_UP`] for every block, for every quadrant or, the first
/// two only, for the whole superblock.
fn made_up_vectors(layout: &Layout, rng: &mut Rng) -> Vec<Mv> {
    let (wide, tall) = (layout.mi_cols.div_ceil(2), layout.mi_rows.div_ceil(2));
    let mut vectors = vec![Mv::ZERO; wide * tall];
    for sb in 0..wide.div_ceil(4) * tall.div_ceil(4) {
        let (y0, x0) = (sb / wide.div_ceil(4) * 4, sb % wide.div_ceil(4) * 4);
        let kind = rng.below(3);
        let quadrants = [0; 4].map(|_| rng.pick(&MADE_UP));
        for k in 0..16 {
            let (y, x) = (y0 + k / 4, x0 + k % 4);
            if y < tall && x < wide {
                vectors[y * wide + x] = match kind {
                    0 => rng.pick(&MADE_UP),
                    1 => quadrants[k / 8 * 2 + k % 4 / 2],
                    _ => rng.pick(&MADE_UP[..2]),
                };
            }
        }
    }
    vectors
}

/// What the choice of a frame's quantizer leaves the kernels where it refreshes superblocks: the
/// quantizers and the costs at `qs`, the frame's index and the refreshed superblocks'.
fn picked<G: Gpu>(gpu: &G, qs: [u8; 2], profile: Profile) -> G::Buffer {
    let rows = qs.map(|base_q_idx| {
        let at = Quantization {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        };
        let [quant_y, quant_uv] = [0, 1].map(|plane| {
            let q = quantizer(&at, plane, profile);
            intra_sb::Quantizer {
                dequant: q.dequant,
                round: q.round,
                quant: q.quant,
            }
        });
        Picked {
            quant_y,
            quant_uv,
            sad_per_bit: sad_per_bit(base_q_idx, profile),
            rdmult: cost::rdmult(base_q_idx, profile),
            refresh_q: 0,
            pad: 0,
            levels: loop_filter::Levels {
                lvl: [[[0; 2]; 4]; 8],
            },
        }
    });
    let bytes: Vec<u8> = rows.iter().flat_map(param_bytes).copied().collect();
    let buffer = gpu.alloc(bytes.len(), Memory::Device).unwrap();
    upload(gpu, &bytes, &buffer);
    buffer
}

/// Writes `bytes` to the start of a device's buffer.
fn upload<G: Gpu>(gpu: &G, bytes: &[u8], buffer: &G::Buffer) {
    let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
    host.write(0, bytes).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.copy(&mut batch, &host, 0, buffer, 0, bytes.len())
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
}

fn is_intra(block: &BlockInfo) -> bool {
    matches!(block.prediction, Prediction::Intra { .. })
}

/// The intra blocks of a decided frame as CODE labels them, before they are shaped: where `coded`,
/// the finished frame, has intra cells, `grid`'s blocks by the modes with the least sum of absolute
/// differences plus rate when they predict from the source itself, in the transform the colour rule
/// gives. `per_bit` weighs the rate, in refreshed superblocks its second.
fn label_intra<S: Sample>(
    grid: &mut [BlockInfo],
    coded: &[BlockInfo],
    layout: &Layout,
    source: &Picture<S>,
    per_bit: [u32; 2],
) {
    let probs = &FrameContext::DEFAULT;
    let intra_bit = cost::bit(probs.is_inter[0], false);
    for at in blocks_in_order(grid, layout) {
        let first = at.mi_row * layout.mi_cols + at.mi_col;
        if !is_intra(&coded[first]) {
            continue;
        }
        let size = grid[first].size;
        let per_bit = per_bit[usize::from(grid[first].segment_id == REFRESH_SEGMENT)];
        let cells = size.mi_dimensions().0 as usize;
        // The sums of absolute differences of DC, V, H and TM over a plane of the block.
        let sads = |plane: usize| -> [u32; 4] {
            let (cell, stride) = (if plane == 0 { 8 } else { 4 }, source.strides[plane]);
            let n = cells * cell;
            let (x0, y0) = (at.mi_col * cell, at.mi_row * cell);
            let (max_x, max_y) = (layout.mi_cols * cell - 1, layout.mi_rows * cell - 1);
            let sample = |x: usize, y: usize| source.planes[plane][y * stride + x].value();
            let grey = 1 << (S::BIT_DEPTH - 1);
            let (have_above, have_left) = (at.mi_row > 0, at.mi_col > at.tile_start);
            let above: Vec<i32> = (0..n)
                .map(|i| match have_above {
                    true => sample((x0 + i).min(max_x), y0 - 1),
                    false => grey - 1,
                })
                .collect();
            let left: Vec<i32> = (0..n)
                .map(|i| match have_left {
                    true => sample(x0 - 1, (y0 + i).min(max_y)),
                    false => grey + 1,
                })
                .collect();
            let corner = match (have_above, have_left) {
                (true, true) => sample(x0 - 1, y0 - 1),
                (true, false) => grey + 1,
                (false, _) => grey - 1,
            };
            let edges = match (have_above, have_left) {
                (false, false) => vec![grey],
                (true, false) => above.clone(),
                (false, true) => left.clone(),
                (true, true) => [above.clone(), left.clone()].concat(),
            };
            let count = edges.len() as i32;
            let dc = (edges.iter().sum::<i32>() + count / 2) / count;
            let mut sads = [0; 4];
            for (y, x) in (0..n).flat_map(|y| (0..n).map(move |x| (y, x))) {
                let tm = above[x] + left[y] - corner;
                let guesses = [dc, above[x], left[y], S::clip(i64::from(tm)).value()];
                for (sad, guess) in sads.iter_mut().zip(guesses) {
                    *sad += sample(x0 + x, y0 + y).abs_diff(guess);
                }
            }
            sads
        };
        let least = |sads: [u32; 4], fixed: u32, costs: [u32; 10]| {
            let weighed = [0, 1, 2, 3].map(|m| {
                let rate = fixed + costs[GPU_INTRA_MODES[m] as usize];
                (sads[m] + ((rate * per_bit + 256) >> 9), m)
            });
            GPU_INTRA_MODES[weighed.into_iter().min().unwrap().1]
        };
        let group = [1, 2, 3, 3][cells.ilog2() as usize];
        let y = least(sads(0), intra_bit, cost::intra_modes(&probs.y_mode[group]));
        let (u, v) = (sads(1), sads(2));
        let both = [0, 1, 2, 3].map(|m| u[m] + v[m]);
        let uv = least(both, 0, cost::intra_modes(&probs.uv_mode[y as usize]));
        let tx_size = colour_rule(source, layout, at.mi_row, at.mi_col, size);
        for r in at.mi_row..(at.mi_row + cells).min(layout.mi_rows) {
            for c in at.mi_col..(at.mi_col + cells).min(layout.mi_cols) {
                let cell = &mut grid[r * layout.mi_cols + c];
                cell.prediction = Prediction::Intra { y, uv };
                cell.tx_size = tx_size;
            }
        }
    }
}

/// Decided P frames in 16x16 blocks that merge, the search's vectors [`made_up_vectors`] and the
/// source LAST moved by the first of them, which then predicts exactly away from the edges, or a
/// new picture, or LAST again; merges that must save nothing, a few bits, many, or that every
/// block makes that may. Every third size starts from a flat picture, which its first P frame
/// repeats at no bits saved: every sum is zero, so every price is met exactly. The frames' blocks
/// must be those [`merge_blocks`] makes, and the frames what the CPU reference codes of the GPU's
/// decisions, byte for byte, decoding to the reconstructions. Besides [`SIZES`], a frame of 27 by
/// 11 8x8 cells, whose last quadrants end in a column and a row of 8x8 blocks, as 1080p's last row
/// of superblocks does. The last three frames of a size shape their intra blocks, most of them
/// pictures of new squares among LAST's: those must take the shapes [`shape_intra_blocks`] gives
/// them. About half of these frames refresh a third of their superblocks, at a finer quantizer in
/// a segment of their own, and merge what saves nothing, whatever a bit costs there.
fn merged_blocks_follow_the_search<S: Sample, G: Gpu>(gpu: &G) {
    let coders = Coders::new(gpu, S::PROFILE);
    let mut rng = Rng::new(0x006d_6572_6765);
    let mut merged = [0; 2];
    // The shaped cells by block size, 8x8 to 32x32, by transform size and by luma mode.
    let mut shaped = [[0; 3], [0; 3]];
    let mut shaped_modes = [0; 10];
    let mut shaped_refreshed = 0;
    let sizes = SIZES.into_iter().chain([(210, 84), (336, 208)]);
    for (i, (width, height)) in sizes.enumerate() {
        let flat = i % 3 == 0;
        let tiles = random_tiles(width, &mut rng);
        // Under Select alone are blocks shaped: on the large frames, always.
        let tx_mode = if width * height > 1 << 13 {
            TxMode::Select
        } else {
            rng.pick(&STREAM_TX_MODES)
        };
        let base_q_idx = 1 + rng.below(255) as u8;
        let quantization = Quantization {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        };
        let per_bit = sad_per_bit(base_q_idx, S::PROFILE);
        let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
        let what = format!(
            "{width}x{height} {tx_mode:?} q {base_q_idx} {tiles:?} on {}",
            gpu.name()
        );
        let outputs = [0, 1].map(|_| FrameOutput::new(gpu, width, height, S::PROFILE).unwrap());
        let motion = MotionOutput::new(gpu, width, height).unwrap();
        let statics = StaticMap::new(gpu, width, height).unwrap();
        let source: Picture<S> = if flat {
            Picture::new(width, height, grey())
        } else {
            synthetic_picture(width, height, &mut rng)
        };
        let header = key_header(width, height, tiles, base_q_idx);
        let params = IntraFrameParams {
            tiles,
            quantization,
        };
        let mut coded = code_on_gpu(
            gpu,
            &coders,
            &source,
            None,
            &header,
            vp9e::session::tx_mode(true),
            &Kind::Key(params),
            &outputs[0],
        );
        let mut frames = vec![coded.bytes.clone()];
        let mut pictures = vec![coded.recon.clone()];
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
                tx_size: tx_mode.tx_size(size),
            })
            .collect();
        let decisions = Decisions::new(gpu, width, height, &blocks).unwrap();
        for n in 1..6 {
            let shape_intra = n > 2;
            let refresh_q = 1 + rng.below(u64::from(base_q_idx)) as u8;
            let refreshes = shape_intra && rng.below(2) == 0;
            let refreshed: Vec<bool> = (0..layout.mi_rows.div_ceil(8) * layout.mi_cols.div_ceil(8))
                .map(|_| refreshes && rng.below(3) == 0)
                .collect();
            let words: Vec<u8> = refreshed
                .iter()
                .flat_map(|&r| (4 * u32::from(r)).to_le_bytes())
                .collect();
            upload(gpu, &words, &statics.statics);
            let picked = picked(gpu, [base_q_idx, refresh_q], S::PROFILE);
            let mut segments = Segmentation::default();
            if refreshes {
                let mut features = [SegmentFeatures::default(); 8];
                features[usize::from(REFRESH_SEGMENT)].alt_q = Some(i16::from(refresh_q));
                segments = Segmentation {
                    enabled: true,
                    map: Some(SegmentMapUpdate {
                        tree_probs: [128; 7],
                        temporal: None,
                    }),
                    data: Some(SegmentData {
                        absolute: true,
                        features,
                    }),
                };
            }
            let inter = random_inter_params(&mut rng);
            let bits = [0, 8, 64, 1 << 16, u32::MAX];
            let merge = if refreshes || flat && n == 1 {
                Merge {
                    bits32: 0,
                    bits64: 0,
                }
            } else {
                Merge {
                    bits32: rng.pick(&bits),
                    bits64: rng.pick(&bits),
                }
            };
            let (penalty32, penalty64) = (
                merge.bits32.min(1 << 16) * per_bit,
                merge.bits64.min(1 << 16) * per_bit,
            );
            let vectors = made_up_vectors(&layout, &mut rng);
            let packed: Vec<u32> = vectors
                .iter()
                .map(|mv| {
                    u32::from(mv.row.cast_unsigned()) | u32::from(mv.col.cast_unsigned()) << 16
                })
                .collect();
            let source = match rng.below(3) {
                _ if flat && n == 1 => coded.recon.clone(),
                _ if shape_intra && rng.below(4) > 0 => {
                    let fresh = match rng.below(3) {
                        0 => synthetic_picture(width, height, &mut rng),
                        1 => textured_picture(width, height, &mut rng),
                        _ => two_level_picture(width, height, &mut rng),
                    };
                    let span = rng.pick(&[16, 32, 64]);
                    mixed(&coded.recon, &fresh, span, 3, &mut rng)
                }
                0 => translate(&coded.recon, MADE_UP[0], inter.interp_filter),
                1 => synthetic_picture(width, height, &mut rng),
                _ => coded.recon.clone(),
            };
            let mut header = inter_header(width, height, tiles, base_q_idx, inter);
            header.segmentation = segments;
            let (last, out) = (&outputs[(n - 1) % 2], &outputs[n % 2]);
            let params = InterFrameParams {
                decisions: &decisions,
                motion: Some(&motion),
                statics: refreshes.then_some(&statics),
                last: &last.recon,
                prev: Some(last),
                tiles,
                tx_mode,
                quantization,
                picked: refreshes.then_some(&picked),
                filter: inter.interp_filter,
                allow_high_precision_mv: inter.allow_high_precision_mv,
                merge: Some(merge),
                choice_rounds: 4,
                shape_intra,
            };
            let gpu_coded = code_on_gpu(
                gpu,
                &coders,
                &source,
                None,
                &header,
                tx_mode,
                &Kind::Searched(params, &packed),
                out,
            );
            let what = format!("{what}, inter frame {n}, {merge:?}");
            let mut expected = blocks.clone();
            for (i, block) in expected.iter_mut().enumerate() {
                let (r, c) = (i / layout.mi_cols, i % layout.mi_cols);
                if refreshed[r / 8 * layout.mi_cols.div_ceil(8) + c / 8] {
                    block.segment_id = REFRESH_SEGMENT;
                }
            }
            merge_blocks(
                &mut expected,
                &layout,
                &source,
                &coded.recon,
                &vectors,
                inter.interp_filter,
                penalty32,
                penalty64,
            );
            let shapes = shape_intra && tx_mode == TxMode::Select;
            if shapes {
                let per_bit = [per_bit, sad_per_bit(refresh_q, S::PROFILE)];
                label_intra(&mut expected, &gpu_coded.grid, &layout, &source, per_bit);
                shape_intra_blocks(
                    &mut expected,
                    &layout,
                    &source,
                    &gpu_coded.recon,
                    &quantization,
                    &segments,
                );
            }
            for (i, (block, want)) in gpu_coded.grid.iter().zip(&expected).enumerate() {
                let intra = shapes && is_intra(block);
                assert!(
                    (block.size, block.segment_id) == (want.size, want.segment_id)
                        && (!intra
                            || (block.tx_size, block.prediction)
                                == (want.tx_size, want.prediction)),
                    "{what}, shaped {shapes}: cell ({}, {}) is {block:?}, the reference's {want:?}",
                    i / layout.mi_cols,
                    i % layout.mi_cols,
                );
                if intra {
                    let sizes = [BlockSize::B8x8, BlockSize::B16x16, BlockSize::B32x32];
                    shaped[0][sizes.iter().position(|&s| s == block.size).unwrap()] += 1;
                    shaped[1][block.tx_size as usize] += 1;
                    shaped_refreshed += usize::from(block.segment_id == REFRESH_SEGMENT);
                    if let Prediction::Intra { y, .. } = block.prediction {
                        shaped_modes[y as usize] += 1;
                    }
                } else {
                    merged[0] += usize::from(block.size == BlockSize::B32x32);
                    merged[1] += usize::from(block.size == BlockSize::B64x64);
                }
            }
            // The GPU's decisions, which the CPU must code to the same frame.
            let mut grid = gpu_coded.grid.clone();
            let cpu = encode_inter_frame(
                &source,
                &mut grid,
                &layout,
                &quantization,
                &segments,
                &inter,
                &coded.recon,
                Some(&coded.grid),
                &gpu_coded.tints(&layout),
                &[],
            );
            assert!(
                grid == gpu_coded.grid
                    && cpu.levels == gpu_coded.levels
                    && cpu.recon == gpu_coded.recon,
                "{what}: the frame differs from the CPU reference's"
            );
            let ids: Vec<u8> = coded.grid.iter().map(|b| b.segment_id).collect();
            let bytes = cpu_bytes(header, tx_mode, &gpu_coded, Some(&coded.grid), Some(&ids));
            assert!(gpu_coded.bytes == bytes, "{what}: the frame's bytes differ");
            frames.push(gpu_coded.bytes.clone());
            pictures.push(gpu_coded.recon.clone());
            coded = gpu_coded;
        }
        for (f, (decoded, picture)) in decode(&frames).iter().zip(&pictures).enumerate() {
            for (p, plane) in decoded.iter().enumerate() {
                assert!(
                    picture.visible(p) == *plane,
                    "{what}: decoded frame {f} plane {p} differs"
                );
            }
        }
    }
    // Cells of merged 32x32 and 64x64 blocks.
    assert!(
        merged[0] > 1000 && merged[1] > 1000,
        "{}: {merged:?} merged cells",
        gpu.name()
    );
    let modes = GPU_INTRA_MODES.map(|m| shaped_modes[m as usize]);
    assert!(
        shaped.iter().flatten().chain(&modes).all(|&n| n > 200) && shaped_refreshed > 200,
        "{}: cells shaped by block and transform size {shaped:?}, by mode {modes:?}, \
         {shaped_refreshed} of them refreshed",
        gpu.name()
    );
}

/// Whether the 16x16 block at (bx, by) and every sample its prediction with `mv` reads lie inside
/// a `width` by `height` frame: the 8-tap filter reaches 3 samples before and 4 after.
fn clear_of_the_edges(bx: usize, by: usize, mv: Mv, width: usize, height: usize) -> bool {
    let inside = |start: usize, eighths: i16, extent: usize| {
        let first = (start * 8) as i64 + i64::from(eighths);
        first.div_euclid(8) - 3 >= 0 && first.div_euclid(8) + 15 + 4 < extent as i64
    };
    (bx + 1) * 16 <= width
        && (by + 1) * 16 <= height
        && inside(bx * 16, mv.col, width)
        && inside(by * 16, mv.row, height)
}

/// A key frame of `key` at quantizer `base_q_idx`, then P frames of the pictures `sources` makes of
/// its reconstruction, each predicting from the key frame in blocks of `size`, which the GPU merges
/// by `merge` and whose modes it decides, shaping the intra ones where `shape_intra` says so: every
/// frame as the GPU coded it.
#[expect(
    clippy::too_many_arguments,
    reason = "the GPU, the pictures and the decisions' terms"
)]
fn decided_frames<S: Sample, G: Gpu>(
    gpu: &G,
    coders: &Coders<G>,
    key: &Picture<S>,
    size: BlockSize,
    base_q_idx: u8,
    merge: Option<Merge>,
    shape_intra: bool,
    sources: impl FnOnce(&Picture<S>) -> Vec<Picture<S>>,
) -> Vec<Coded<S>> {
    let (width, height) = (key.width, key.height);
    let tiles = TileLayout {
        log2_cols: 0,
        log2_rows: 0,
    };
    let (key_mode, tx_mode) = (vp9e::session::tx_mode(true), vp9e::session::tx_mode(false));
    let quantization = Quantization {
        base_q_idx,
        delta_q_y_dc: 0,
        delta_q_uv_dc: 0,
        delta_q_uv_ac: 0,
    };
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let outputs = [0, 1].map(|_| FrameOutput::new(gpu, width, height, S::PROFILE).unwrap());
    let motion = MotionOutput::new(gpu, width, height).unwrap();
    let header = key_header(width, height, tiles, base_q_idx);
    let params = IntraFrameParams {
        tiles,
        quantization,
    };
    let first = code_on_gpu(
        gpu,
        coders,
        key,
        None,
        &header,
        key_mode,
        &Kind::Key(params),
        &outputs[0],
    );
    let inter: InterParams = last_only(InterpFilter::Regular, true);
    let header = inter_header(width, height, tiles, base_q_idx, inter);
    let blocks: Vec<BlockInfo> = partition(layout.mi_rows, layout.mi_cols, size)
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
            tx_size: tx_mode.tx_size(size),
        })
        .collect();
    let blocks = Decisions::new(gpu, width, height, &blocks).unwrap();
    let mut frames = Vec::new();
    for source in sources(&first.recon) {
        let params = InterFrameParams {
            decisions: &blocks,
            motion: Some(&motion),
            statics: None,
            last: &outputs[0].recon,
            prev: Some(&outputs[0]),
            tiles,
            tx_mode,
            quantization,
            picked: None,
            filter: inter.interp_filter,
            allow_high_precision_mv: inter.allow_high_precision_mv,
            merge,
            choice_rounds: 4,
            shape_intra,
        };
        let kind = Kind::Inter(params);
        frames.push(code_on_gpu(
            gpu,
            coders,
            &source,
            None,
            &header,
            tx_mode,
            &kind,
            &outputs[1],
        ));
    }
    std::iter::once(first).chain(frames).collect()
}

/// Whole samples, quarters (the vectors the GPU decides keep no eighths), and no motion.
const MOVES: [Mv; 3] = [Mv { row: 24, col: -40 }, Mv { row: 6, col: -2 }, Mv::ZERO];

/// The peak signal-to-noise ratio of `coded`'s luma against `source`'s, in dB.
fn psnr_y<S: Sample>(coded: &Picture<S>, source: &Picture<S>) -> f64 {
    let (a, b) = (coded.visible(0), source.visible(0));
    let error: u64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| u64::from(x.value().abs_diff(y.value())).pow(2))
        .sum();
    let peak = f64::from((1 << S::BIT_DEPTH) - 1);
    10.0 * (peak.powi(2) * a.len() as f64 / error.max(1) as f64).log10()
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_decisions_follow_the_content() {
    let gpu = CudaDevice::open(0).unwrap();
    decisions_follow_the_content::<u8, _>(&gpu);
    decisions_follow_the_content::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_decisions_follow_the_content() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        decisions_follow_the_content::<u8, _>(&gpu);
        decisions_follow_the_content::<u16, _>(&gpu);
    }
}

/// The middle of the samples' range.
fn grey<S: Sample>() -> S {
    S::clip(1 << (S::BIT_DEPTH - 1))
}

/// Text-like luma: each 2x2 square dark or light at random, and flat chroma.
fn two_level_picture<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Picture<S> {
    let scale = S::BIT_DEPTH - 8;
    let mut picture = Picture::new(width, height, grey());
    let stride = picture.strides[0];
    let (w, h) = picture.plane_size(0);
    let squares: Vec<bool> = (0..w.div_ceil(2) * h.div_ceil(2))
        .map(|_| rng.below(2) == 0)
        .collect();
    for y in 0..h {
        for x in 0..w {
            let dark = squares[(y / 2) * w.div_ceil(2) + x / 2];
            picture.planes[0][y * stride + x] = S::clip(if dark { 30 } else { 220 } << scale);
        }
    }
    picture
}

/// Luma whose 8x8 cells each hold 1 to 64 distinct values, many near the colour rule's bound of 8,
/// and flat chroma; at 10 bits the values' two low bits are random, which the rule leaves out.
/// `width` and `height` are multiples of 8.
fn counted_picture<S: Sample>(width: usize, height: usize, rng: &mut Rng) -> Picture<S> {
    let scale = S::BIT_DEPTH - 8;
    let mut picture = Picture::new(width, height, grey());
    let stride = picture.strides[0];
    for cy in 0..height / 8 {
        for cx in 0..width / 8 {
            let values = rng.pick(&[1usize, 4, 7, 8, 9, 10, 16, 64]);
            let base = rng.below(67) as usize;
            for i in 0..64 {
                let value = ((base + 3 * (i % values)) << scale) as i64;
                picture.planes[0][(cy * 8 + i / 8) * stride + cx * 8 + i % 8] =
                    S::clip(value + rng.below(1 << scale) as i64);
            }
        }
    }
    picture
}

/// The coding kernels' colour rule, for a block that codes its transform size: 4x4 where most of
/// its 8x8 cells inside the frame hold at most 8 distinct luma values in `source`, by their eight
/// high bits, else 8x8.
fn colour_rule<S: Sample>(
    source: &Picture<S>,
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    size: BlockSize,
) -> TxSize {
    let (w, h) = size.mi_dimensions();
    let (mut cells, mut screen) = (0, 0);
    for r in mi_row..(mi_row + h as usize).min(layout.mi_rows) {
        for c in mi_col..(mi_col + w as usize).min(layout.mi_cols) {
            let mut seen = [false; 256];
            for k in 0..64 {
                let at = (r * 8 + k / 8) * source.strides[0] + c * 8 + k % 8;
                let high = source.planes[0][at].value() >> (S::BIT_DEPTH - 8);
                seen[usize::try_from(high).unwrap()] = true;
            }
            cells += 1;
            screen += usize::from(seen.iter().filter(|&&s| s).count() <= 8);
        }
    }
    if screen * 2 > cells {
        TxSize::Tx4x4
    } else {
        TxSize::Tx8x8
    }
}

/// P frames after a textured key frame, the GPU deciding their modes:
/// - the key frame's reconstruction moved by each of [`MOVES`]: every block clear of the edges
///   predicts with the vector, exactly, and is skipped;
/// - a flat grey picture, which LAST's texture predicts badly and intra well: intra blocks;
/// - another textured picture: coded nearly as well as the key frame was, within 3 dB, inter blocks
///   rounding their levels down further than intra ones;
/// - and of the last two and a text-like picture, every block that codes its transform size
///   takes 4x4 where its source holds few values (flat grey, text) and 8x8 elsewhere; of a
///   picture of cells around the rule's bound, the size the colour rule gives.
fn decisions_follow_the_content<S: Sample, G: Gpu>(gpu: &G) {
    let (width, height) = (352, 288);
    let mut rng = Rng::new(0x006b_6e6f_776e);
    let key: Picture<S> = textured_picture(width, height, &mut rng);
    let fresh = textured_picture(width, height, &mut rng);
    let flat = Picture::new(width, height, grey());
    let text = two_level_picture(width, height, &mut rng);
    let counted = counted_picture(width, height, &mut rng);
    let size = BlockSize::B16x16;
    let frames = decided_frames(
        gpu,
        &Coders::new(gpu, S::PROFILE),
        &key,
        size,
        100,
        None,
        false,
        |recon| {
            let mut sources = MOVES
                .map(|mv| translate(recon, mv, InterpFilter::Regular))
                .to_vec();
            sources.extend([flat.clone(), fresh.clone(), text.clone(), counted.clone()]);
            sources
        },
    );
    let what = gpu.name();
    let mi_cols = width.div_ceil(8);
    for (frame, mv) in frames[1..].iter().zip(MOVES) {
        let mut checked = 0;
        for by in 0..height / 16 {
            for bx in 0..width / 16 {
                if !clear_of_the_edges(bx, by, mv, width, height) {
                    continue;
                }
                checked += 1;
                let block = frame.grid[by * 2 * mi_cols + bx * 2];
                let found = match block.prediction {
                    Prediction::Inter { mv, .. } => Some(mv),
                    Prediction::Intra { .. } => None,
                };
                assert!(
                    found == Some(mv) && block.skip,
                    "{what}: {mv:?}, block ({bx}, {by}): {block:?}"
                );
            }
        }
        assert!(checked > 100, "{mv:?}: {checked} blocks checked");
    }

    let blocks = || (0..height / 16).flat_map(|by| (0..width / 16).map(move |bx| (bx, by)));
    let intra = blocks()
        .filter(|&(bx, by)| {
            let block = frames[4].grid[by * 2 * mi_cols + bx * 2];
            matches!(block.prediction, Prediction::Intra { .. })
        })
        .count();
    let count = blocks().count();
    assert!(
        intra * 10 >= count * 9,
        "{what}: {intra} intra blocks of {count} on flat grey"
    );
    let (key_psnr, fresh_psnr) = (
        psnr_y(&frames[0].recon, &key),
        psnr_y(&frames[5].recon, &fresh),
    );
    assert!(
        fresh_psnr > key_psnr - 3.0,
        "{what}: new texture at {fresh_psnr:.2} dB, the key frame at {key_psnr:.2} dB"
    );
    for (frame, expected) in [(4, TxSize::Tx4x4), (5, TxSize::Tx8x8), (6, TxSize::Tx4x4)] {
        let coded = blocks()
            .map(|(bx, by)| frames[frame].grid[by * 2 * mi_cols + bx * 2])
            .filter(|b| !b.skip || matches!(b.prediction, Prediction::Intra { .. }))
            .collect::<Vec<_>>();
        assert!(
            coded.len() * 2 > count,
            "{what}: frame {frame} codes {} blocks",
            coded.len()
        );
        let wrong = coded.iter().filter(|b| b.tx_size != expected).count();
        assert!(
            wrong == 0,
            "{what}: frame {frame}: {wrong} blocks not in {expected:?}"
        );
    }
    let layout = Layout::new(width, height, 0, TxMode::Select);
    let mut sizes = [0; 2];
    for at in blocks_in_order(&frames[7].grid, &layout) {
        let block = frames[7].grid[at.mi_row * layout.mi_cols + at.mi_col];
        if block.skip && matches!(block.prediction, Prediction::Inter { .. }) {
            continue;
        }
        let expected = colour_rule(&counted, &layout, at.mi_row, at.mi_col, block.size);
        assert_eq!(
            block.tx_size, expected,
            "{what}: block at ({}, {})",
            at.mi_row, at.mi_col
        );
        sizes[usize::from(expected == TxSize::Tx8x8)] += 1;
    }
    assert!(
        sizes[0] > 50 && sizes[1] > 50,
        "{what}: {sizes:?} blocks in 4x4 and 8x8"
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_both_depths_decide_alike() {
    both_depths_decide_alike(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_both_depths_decide_alike() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        both_depths_decide_alike(&instance.open(device).unwrap());
    }
}

/// `last` with each 32x32 block moved by a vector of its own near a common one, under noise that
/// grows from none on the left: somewhere every choice of a vector, a merge, a residual or a skip
/// is a close call.
fn close_calls(last: &Picture, rng: &mut Rng) -> Picture {
    let layout = Layout::new(last.width, last.height, 0, TxMode::Select);
    let mut out = last.clone();
    for mi_row in (0..layout.mi_rows).step_by(4) {
        for mi_col in (0..layout.mi_cols).step_by(4) {
            let mut near = |v: i16| v + 2 * (rng.below(5) as i16 - 2);
            let mv = Mv {
                row: near(12),
                col: near(-20),
            };
            let (size, filter) = (BlockSize::B32x32, InterpFilter::Regular);
            predict_inter(&mut out, last, &layout, mi_row, mi_col, size, mv, filter);
        }
    }
    for p in 0..3 {
        let stride = out.strides[p];
        for (i, sample) in out.planes[p].iter_mut().enumerate() {
            let most = (24 * (i % stride) / stride) as u64;
            let moved = i64::from(*sample) + rng.below(2 * most + 1) as i64 - most as i64;
            *sample = u8::clip(moved);
        }
    }
    out
}

/// The same P frame in 8-bit samples and in 10-bit ones, each four times the other's, at quantizers
/// whose steps are too: the GPU must merge and skip its blocks much alike and code it to about the
/// same size. A cost weighed on the wrong scale at one depth fails no other test, as its frames
/// decode exactly, only larger or worse than they could be. A sad_per_bit four times too large or too
/// small leaves blocks of the same size in 40% of the cells at quantizer 220, the right one in 80%;
/// an rdmult four times too large halves the frame. A frame of new content follows, whose blocks
/// must be shaped much alike: 92% of the cells are at quantizer 100, 84% where one depth weighs its
/// errors sixteen times too little.
fn both_depths_decide_alike<G: Gpu>(gpu: &G) {
    let mut rng = Rng::new(0x0061_6c69_6b65_3130);
    let (width, height) = (352, 288);
    let key: Picture = textured_picture(width, height, &mut rng);
    let source = close_calls(&key, &mut rng);
    let fresh: Picture = textured_picture(width, height, &mut rng);
    let ten = |p: &Picture| Picture::<u16> {
        width,
        height,
        planes: p
            .planes
            .each_ref()
            .map(|plane| plane.iter().map(|&s| 4 * u16::from(s)).collect()),
        strides: p.strides,
    };
    let coders8 = Coders::new(gpu, Profile::Zero);
    let coders10 = Coders::new(gpu, Profile::Two);
    let merge = Some(Merge {
        bits32: 48,
        bits64: 32,
    });
    let size = BlockSize::B16x16;
    // The least percentages of the cells whose blocks have the same size and the same skip flag,
    // and of the new content's in blocks of the same size and transform size.
    for (q, same_size, same_skip, same_shape) in [(100, 90, 95, 88), (220, 60, 70, 75)] {
        let a = decided_frames(gpu, &coders8, &key, size, q, merge, true, |_| {
            vec![source.clone(), fresh.clone()]
        });
        let b = decided_frames(gpu, &coders10, &ten(&key), size, q, merge, true, |_| {
            vec![ten(&source), ten(&fresh)]
        });
        let percent = |frame: usize, same: fn(&BlockInfo, &BlockInfo) -> bool| {
            let cells = a[frame].grid.iter().zip(&b[frame].grid);
            100 * cells.filter(|(a, b)| same(a, b)).count() / a[frame].grid.len()
        };
        let (sizes, skips, shapes) = (
            percent(1, |a, b| a.size == b.size),
            percent(1, |a, b| a.skip == b.skip),
            percent(2, |a, b| (a.size, a.tx_size) == (b.size, b.tx_size)),
        );
        let bytes = [1, 2].map(|frame| (a[frame].bytes.len(), b[frame].bytes.len()));
        let what = format!(
            "q {q} on {}: sizes {sizes}%, skips {skips}%, shapes {shapes}%, bytes {bytes:?}",
            gpu.name()
        );
        assert!(
            sizes >= same_size && skips >= same_skip && shapes >= same_shape,
            "{what}"
        );
        for (eight, ten) in bytes {
            assert!(10 * eight.abs_diff(ten) <= eight, "{what}");
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_average_colours_are_corrected() {
    let gpu = CudaDevice::open(0).unwrap();
    average_colours_are_corrected::<u8, _>(&gpu);
    average_colours_are_corrected::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_average_colours_are_corrected() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        average_colours_are_corrected::<u8, _>(&gpu);
        average_colours_are_corrected::<u16, _>(&gpu);
    }
}

/// `picture` with each plane of each square of `size` luma samples moved by up to `most`
/// sixteenths of a level on average: each sample by the whole level below that or above, at random.
fn tinted<S: Sample>(picture: &Picture<S>, size: usize, most: i32, rng: &mut Rng) -> Picture<S> {
    let mut picture = picture.clone();
    for p in 0..3 {
        let (stride, side) = (picture.strides[p], if p == 0 { size } else { size / 2 });
        let moves: Vec<i32> = (0..picture.planes[p].len() / (side * side))
            .map(|_| rng.below(2 * u64::from(most.unsigned_abs()) + 1) as i32 - most)
            .collect();
        for (i, sample) in picture.planes[p].iter_mut().enumerate() {
            let square = i / stride / side * (stride / side) + i % stride / side;
            let moved = (moves[square] + rng.below(16) as i32).div_euclid(16);
            *sample = S::clip(i64::from(sample.value() + moved));
        }
    }
    picture
}

/// By cell, the levels at U's and V's DC that the inter blocks of 32x32 and 64x64 whose residual
/// `coded` leaves out should have: what quantizer `q` leaves of the residual's sum, as the DC
/// coefficients of the transforms the residual would take give it, where the inverse transform of
/// that brings the average nearer.
fn corrections<S: Sample>(
    coded: &Coded<S>,
    source: &Picture<S>,
    last: &Picture<S>,
    layout: &Layout,
    q: &Quantizer,
) -> Vec<[i32; 2]> {
    let mut levels = vec![[0; 2]; coded.grid.len()];
    let mut prediction = Picture::new(source.width, source.height, S::default());
    for at in blocks_in_order(&coded.grid, layout) {
        let (row, col, cell) = (at.mi_row, at.mi_col, at.mi_row * layout.mi_cols + at.mi_col);
        let block = coded.grid[cell];
        let Prediction::Inter { mv, .. } = block.prediction else {
            continue;
        };
        if !block.skip && block.tx_size <= TxSize::Tx8x8 {
            continue;
        }
        let filter = InterpFilter::Regular;
        predict_inter(
            &mut prediction,
            last,
            layout,
            row,
            col,
            block.size,
            mv,
            filter,
        );
        let small = colour_rule(source, layout, row, col, block.size);
        let (n, side) = (small.width(), block.size.mi_dimensions().0 as usize * 4);
        let (chroma, scale) = match block.size {
            BlockSize::B64x64 => (TxSize::Tx32x32, 64),
            BlockSize::B32x32 => (TxSize::Tx16x16, 16),
            _ => continue,
        };
        levels[cell] = [1, 2].map(|p| {
            let stride = source.strides[p];
            // Eight times the sum: each transform's DC coefficient times its side.
            let mut sum = 0;
            for k in 0..(side / n).pow(2) {
                let (x, y) = (col * 4 + k % (side / n) * n, row * 4 + k / (side / n) * n);
                if x >= layout.mi_cols * 4 || y >= layout.mi_rows * 4 {
                    continue;
                }
                let residual: Vec<i32> = (0..n * n)
                    .map(|k| (y + k / n) * stride + x + k % n)
                    .map(|i| source.planes[p][i].value() - prediction.planes[p][i].value())
                    .collect();
                let mut dct = vec![0; n * n];
                forward_transform(&residual, n, small, TxType::DctDct, false, &mut dct);
                sum += dct[0] * n as i32;
            }
            // The coefficient, 128 times the average, and what its level adds to every sample.
            let (dc, width) = (sum / scale, chroma.width());
            let mut level = vec![0; width * width];
            quantize(&[dc], chroma, q, S::PROFILE, &mut level[..1]);
            let mut flat = vec![grey::<S>(); width * width];
            let [dc_q, ac_q] = q.dequant;
            let dct = TxType::DctDct;
            reconstruct(&level, chroma, dct, false, dc_q, ac_q, &mut flat, width).unwrap();
            let added = flat[0].value() - grey::<S>().value();
            if added != 0 && dc.abs() > 64 * added.abs() {
                level[0]
            } else {
                0
            }
        });
    }
    levels
}

/// P frames of LAST with each 32x32 or 64x64 square tinted, in blocks of 32x32 and 64x64: of a
/// textured picture, up to about where an 8x8 transform sees the tint, and of a flat one, whose
/// residual takes 4x4 transforms, up to about where these do; at quantizers from where most levels
/// add nothing to the samples to the coarsest, at some of which each rounding of the inverse
/// transform moves some tints. The blocks whose residual is not coded have their [`corrections`],
/// and the frame is what the CPU reference codes of the GPU's decisions and decodes to its
/// reconstruction.
fn average_colours_are_corrected<S: Sample, G: Gpu>(gpu: &G) {
    let coders = Coders::new(gpu, S::PROFILE);
    let (width, height) = (200, 136);
    let layout = Layout::new(width, height, 0, TxMode::Select);
    let inter = last_only(InterpFilter::Regular, true);
    let mut rng = Rng::new(0x0074_696e_7473);
    let textured: Picture<S> = textured_picture(width, height, &mut rng);
    let flat = Picture::new(width, height, grey());
    let mut found = [0; 8];
    for base_q_idx in [50, 75, 100, 123, 150, 199, 231, 255] {
        let quantization = Quantization {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        };
        let q = quantizer(&quantization, 1, S::PROFILE);
        for (key, halves) in [(&textured, 3), (&flat, 5)] {
            for size in [BlockSize::B32x32, BlockSize::B64x64] {
                let what = format!("{size:?} at q {base_q_idx} on {}", gpu.name());
                // In halves of the 16x16 transform's smallest step.
                let most = halves * q.dequant[0] / 16;
                let mut sources = Vec::new();
                let frames =
                    decided_frames(gpu, &coders, key, size, base_q_idx, None, false, |recon| {
                        sources = [32, 64]
                            .map(|square| tinted(recon, square, most, &mut rng))
                            .to_vec();
                        sources.clone()
                    });
                let last = &frames[0];
                for (source, coded) in sources.iter().zip(&frames[1..]) {
                    let tints = coded.tints(&layout);
                    let expected = corrections(coded, source, &last.recon, &layout, &q);
                    assert!(tints == expected, "{what}: the corrections differ");
                    for level in tints.iter().flatten() {
                        found[level.unsigned_abs().min(7) as usize] += 1;
                    }
                    let mut grid = coded.grid.clone();
                    let cpu = encode_inter_frame(
                        source,
                        &mut grid,
                        &layout,
                        &quantization,
                        &Segmentation::default(),
                        &inter,
                        &last.recon,
                        Some(&last.grid),
                        &tints,
                        &[],
                    );
                    let nonzero = nonzero_maps(
                        &layout,
                        &grid,
                        &cpu.levels,
                        cpu.recon.strides,
                        0,
                        S::PROFILE,
                    );
                    assert!(
                        grid == coded.grid
                            && cpu.levels == coded.levels
                            && nonzero == coded.nonzero
                            && cpu.recon == coded.recon,
                        "{what}: the frame differs from the CPU reference's"
                    );
                    let decoded = decode(&[last.bytes.clone(), coded.bytes.clone()]);
                    for (p, plane) in decoded[1].iter().enumerate() {
                        let same = coded.recon.visible(p) == *plane;
                        assert!(same, "{what}: decoded plane {p} differs");
                    }
                }
            }
        }
    }
    // Levels by magnitude; from 5 up they have extra bits.
    assert!(
        found[1..=5].iter().all(|&n| n > 0),
        "{}: {found:?} levels",
        gpu.name()
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU and Vulkan"]
fn every_runtime_decides_alike() {
    runtimes_decide_alike::<u8>();
    runtimes_decide_alike::<u16>();
}

fn runtimes_decide_alike<S: Sample>() {
    let mut rng = Rng::new(0x0061_6c69_6b65);
    let (width, height) = (640, 360);
    // Gradients, two-level patterns and noise, which leave many blocks with ties.
    let key: Picture<S> = synthetic_picture(width, height, &mut rng);
    let fresh = synthetic_picture(width, height, &mut rng);
    let sources = |recon: &Picture<S>| {
        vec![
            translate(recon, Mv { row: 13, col: -21 }, InterpFilter::Regular),
            fresh.clone(),
            recon.clone(),
        ]
    };
    let cuda = CudaDevice::open(0).unwrap();
    let size = BlockSize::B16x16;
    let expected = decided_frames(
        &cuda,
        &Coders::new(&cuda, S::PROFILE),
        &key,
        size,
        100,
        None,
        true,
        sources,
    );
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        let frames = decided_frames(
            &gpu,
            &Coders::new(&gpu, S::PROFILE),
            &key,
            size,
            100,
            None,
            true,
            sources,
        );
        for (n, (a, b)) in expected.iter().zip(&frames).enumerate() {
            assert!(
                a.bytes == b.bytes,
                "frame {n} on {} differs from CUDA",
                gpu.name()
            );
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_static_superblocks_are_coded_static() {
    let gpu = CudaDevice::open(0).unwrap();
    static_superblocks_are_coded_static::<u8, _>(&gpu);
    static_superblocks_are_coded_static::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_static_superblocks_are_coded_static() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        static_superblocks_are_coded_static::<u8, _>(&gpu);
        static_superblocks_are_coded_static::<u16, _>(&gpu);
    }
}

/// `prev` with its squares of `size` luma samples, `share` of them to each it keeps, taken from
/// `fresh`, a picture of the same size.
fn mixed<S: Sample>(
    prev: &Picture<S>,
    fresh: &Picture<S>,
    size: usize,
    share: u64,
    rng: &mut Rng,
) -> Picture<S> {
    let cols = prev.strides[0].div_ceil(size);
    let taken: Vec<bool> = (0..cols * prev.height.next_multiple_of(64).div_ceil(size))
        .map(|_| rng.below(share + 1) > 0)
        .collect();
    let mut out = prev.clone();
    for p in 0..3 {
        let span = if p == 0 { size } else { size / 2 };
        let stride = prev.strides[p];
        for (i, sample) in out.planes[p].iter_mut().enumerate() {
            if taken[i / stride / span * cols + i % stride / span] {
                *sample = fresh.planes[p][i];
            }
        }
    }
    out
}

/// Six P frames after a key frame, the GPU deciding their blocks with the static superblocks it
/// finds: the first and the fourth keep about half of the previous picture's superblocks and take
/// the others from a new picture, and the frames after each repeat their picture, so that the
/// unchanged superblocks settle. Static superblocks, those the CPU reference finds, must hold
/// static blocks, the largest squares the edges allow; the others, the GPU's decisions in segment
/// 0, their intra blocks shaped. Every frame must be the CPU reference's, written as the CPU
/// writer writes it against the previous segment map, and decode to its reconstruction. Some
/// superblocks must turn static.
fn static_superblocks_are_coded_static<S: Sample, G: Gpu>(gpu: &G) {
    let coders = Coders::new(gpu, S::PROFILE);
    let mut rng = Rng::new(0x0073_7461_7469_6373);
    let (key_mode, tx_mode) = (vp9e::session::tx_mode(true), vp9e::session::tx_mode(false));
    let quantization = Quantization {
        base_q_idx: 100,
        delta_q_y_dc: 0,
        delta_q_uv_dc: 0,
        delta_q_uv_ac: 0,
    };
    let inter = last_only(InterpFilter::Regular, true);
    for (width, height) in [
        (65, 33),
        (130, 70),
        (352, 288),
        (520, 72),
        (1100, 40),
        (136, 264),
    ] {
        // As many tile columns as the width allows: the segment map's contexts stop at their
        // edges.
        let tiles = TileLayout {
            log2_cols: tile_cols_log2_range(width as u32).1,
            log2_rows: rng.below(3) as u8,
        };
        let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
        let what = format!("{width}x{height} {tiles:?} on {}", gpu.name());
        let outputs = [0, 1].map(|_| FrameOutput::new(gpu, width, height, S::PROFILE).unwrap());
        let motion = MotionOutput::new(gpu, width, height).unwrap();
        let statics = StaticMap::new(gpu, width, height).unwrap();
        // The key frame restarts the superblocks' counts of unchanged frames.
        let mut batch = gpu.batch().unwrap();
        statics
            .restart(gpu, &mut batch, quantization.base_q_idx)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        let mut ages = vec![0; width.div_ceil(64) * height.div_ceil(64)];
        let header = key_header(width, height, tiles, quantization.base_q_idx);
        let params = IntraFrameParams {
            tiles,
            quantization,
        };
        let mut source: Picture<S> = synthetic_picture(width, height, &mut rng);
        let mut coded = code_on_gpu(
            gpu,
            &coders,
            &source,
            None,
            &header,
            key_mode,
            &Kind::Key(params),
            &outputs[0],
        );
        let mut frames = vec![coded.bytes.clone()];
        let mut pictures = vec![coded.recon.clone()];
        // The decoder's segment map, which the key frame cleared.
        let mut map = vec![0u8; layout.mi_rows * layout.mi_cols];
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
                tx_size: tx_mode.tx_size(size),
            })
            .collect();
        let decisions = Decisions::new(gpu, width, height, &blocks).unwrap();
        let largest = partition(layout.mi_rows, layout.mi_cols, BlockSize::B64x64);
        let mut fixed_superblocks = 0;
        for n in 1..7 {
            let next = if n % 3 == 1 {
                let fresh = synthetic_picture(width, height, &mut rng);
                mixed(&source, &fresh, 64, 1, &mut rng)
            } else {
                source.clone()
            };
            let mut header = inter_header(width, height, tiles, quantization.base_q_idx, inter);
            header.segmentation = segmentation();
            let (last, out) = (&outputs[(n - 1) % 2], &outputs[n % 2]);
            let params = InterFrameParams {
                decisions: &decisions,
                motion: Some(&motion),
                statics: Some(&statics),
                last: &last.recon,
                prev: Some(last),
                tiles,
                tx_mode,
                quantization,
                picked: None,
                filter: inter.interp_filter,
                allow_high_precision_mv: inter.allow_high_precision_mv,
                merge: None,
                choice_rounds: 4,
                shape_intra: true,
            };
            let gpu_coded = code_on_gpu(
                gpu,
                &coders,
                &next,
                Some(&source),
                &header,
                tx_mode,
                &Kind::Inter(params),
                out,
            );
            let what = format!("{what}, frame {n}");
            // Without a quantizer choice, the settled superblocks are the static ones.
            let changes = superblock_changes(&next, &source, &coded.grid, &mut ages, SETTLE_FRAMES);
            let found: Vec<bool> = changes.iter().map(|&c| c == Change::Settled).collect();
            // Whose source is unchanged keep libvpx's rounding (vp9e_core::quant::inter_quantizer).
            let unchanged: Vec<bool> = changes.iter().map(|&c| c != Change::Changed).collect();
            fixed_superblocks += found.iter().filter(|&&f| f).count();
            let sb_cols = layout.mi_cols.div_ceil(8);
            for (i, block) in gpu_coded.grid.iter().enumerate() {
                let (r, c) = (i / layout.mi_cols, i % layout.mi_cols);
                let fixed = found[r / 8 * sb_cols + c / 8];
                assert!(
                    if fixed {
                        *block == static_block(largest[i])
                    } else {
                        block.segment_id == 0 && (is_intra(block) || block.size == blocks[i].size)
                    },
                    "{what}: cell ({r}, {c}) of a {} superblock: {block:?}",
                    if fixed { "static" } else { "coded" }
                );
            }
            // The CPU reference codes the GPU's decisions to the same frame.
            let mut grid = gpu_coded.grid.clone();
            let cpu = encode_inter_frame(
                &next,
                &mut grid,
                &layout,
                &quantization,
                &segmentation(),
                &inter,
                &coded.recon,
                Some(&coded.grid),
                &gpu_coded.tints(&layout),
                &unchanged,
            );
            assert!(
                grid == gpu_coded.grid
                    && cpu.levels == gpu_coded.levels
                    && cpu.recon == gpu_coded.recon,
                "{what}: the frame differs from the CPU reference's"
            );
            let bytes = cpu_bytes(header, tx_mode, &gpu_coded, Some(&coded.grid), Some(&map));
            assert!(gpu_coded.bytes == bytes, "{what}: the frame's bytes differ");
            map = gpu_coded.grid.iter().map(|b| b.segment_id).collect();
            frames.push(gpu_coded.bytes.clone());
            pictures.push(gpu_coded.recon.clone());
            source = next;
            coded = gpu_coded;
        }
        for (f, (decoded, picture)) in decode(&frames).iter().zip(&pictures).enumerate() {
            for (p, plane) in decoded.iter().enumerate() {
                assert!(
                    picture.visible(p) == *plane,
                    "{what}: decoded frame {f} plane {p} differs"
                );
            }
        }
        assert!(fixed_superblocks > 0, "{what}: no superblock turned static");
    }
}
