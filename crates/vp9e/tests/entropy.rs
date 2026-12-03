//! The GPU entropy coder against the CPU frame writer, on frames the CPU reference encoder coded
//! from random decisions: rectangular blocks and directional modes, which the GPU's coders do not
//! choose, under every transform mode and tile layout; key frames, and inter frames with every
//! inter mode, with the previous frame's motion vectors; segment ids, coded by the tree, against
//! the previous frame's map or not at all, and what segments imply. The bits of the changed and
//! the refined superblocks a static map names come out as the CPU writer counts them, and each
//! coded superblock's history as `vp9e_core::rate::History` keeps it. Every frame is coded by both
//! paths: the parallel one, with room for its symbols, and the serial one, with none.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput};
use vp9e::frame::{FrameOutput, cell_words};
use vp9e::statics::StaticMap;
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels, write_headers};
use vp9e_core::header::{FrameHeader, TileLayout};
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_core::rate::History;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{CodedFrame, Layout, encode_inter_frame, encode_key_frame, nonzero_maps};
use vp9e_ref::streams::{
    INTRA_MODES, Rng, TX_MODES, assign_segments, inter_header, key_header, random_gpu_segmentation,
    random_inter_grid, random_inter_params, random_intra_grid, random_tiles, synthetic_picture,
};

/// A frame the CPU reference encoder coded, and the bytes the CPU writer made of it.
struct RandomFrame {
    width: usize,
    height: usize,
    header: FrameHeader,
    tx_mode: TxMode,
    grid: Vec<BlockInfo>,
    /// The previous frame's grid, for an inter frame.
    prev: Option<Vec<BlockInfo>>,
    levels: [Vec<i32>; 3],
    strides: [usize; 3],
    bytes: Vec<u8>,
    /// Each superblock's bits, raster order, as the CPU writer counts them.
    superblock_bits: Vec<u32>,
}

fn write(
    header: FrameHeader,
    tx_mode: TxMode,
    grid: &[BlockInfo],
    coded: &CodedFrame,
    prev: Option<&[BlockInfo]>,
    prev_segment_ids: Option<&[u8]>,
) -> (Vec<u8>, Vec<u32>) {
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    });
    let (width, height) = (coded.recon.width, coded.recon.height);
    let mut bytes = vec![0; (1 << 16) + 16 * width * height];
    let mut bits = vec![0; width.div_ceil(64) * height.div_ceil(64)];
    let len = Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: grid,
        levels: Some(levels),
        prev_blocks: prev,
        prev_segment_ids,
    }
    .write_counting(&mut bytes, &mut bits)
    .unwrap();
    bytes.truncate(len);
    (bytes, bits)
}

/// How the coded frame sends its blocks' segment ids. With segmentation, every frame of the
/// sequence has it, and those before the coded frame update the map, as the GPU's frames do: each
/// frame's grid then holds the decoder's map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ids {
    /// No segmentation in the sequence.
    Off,
    /// By the segment tree.
    Tree,
    /// Against the ids the previous map predicts: inter frames only.
    Temporal,
    /// Not at all, without a map update: the blocks take the ids the previous map predicts.
    Predicted,
}

/// A key frame of random partitions and intra modes, then, with `inter`, two inter frames of
/// random decisions after it; the last frame coded, its segment ids sent as `ids` says.
fn random_frame(
    width: usize,
    height: usize,
    base_q_idx: u8,
    inter: bool,
    ids: Ids,
    rng: &mut Rng,
) -> RandomFrame {
    let tx_mode = rng.pick(&TX_MODES);
    let tiles = random_tiles(width, rng);
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let source = synthetic_picture(width, height, rng);
    let mut grid = random_intra_grid(&layout, rng, false);
    let mut header = key_header(width, height, tiles, base_q_idx);
    // The decoder's segment map, which the key frame clears.
    let mut map = vec![0u8; grid.len()];
    let segment = |header: &mut FrameHeader,
                   grid: &mut [BlockInfo],
                   map: &[u8],
                   key: bool,
                   last: bool,
                   rng: &mut Rng| {
        if ids == Ids::Off {
            return;
        }
        header.segmentation = random_gpu_segmentation(rng, key);
        if last {
            if ids == Ids::Predicted {
                header.segmentation.map = None;
            } else if let Some(update) = &mut header.segmentation.map {
                update.temporal = (ids == Ids::Temporal)
                    .then(|| std::array::from_fn(|_| 1 + rng.below(255) as u8));
            }
        }
        assign_segments(grid, &layout, header, map, &INTRA_MODES, rng);
    };
    segment(&mut header, &mut grid, &map, true, !inter, rng);
    let mut coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
    if header.segmentation.enabled && header.segmentation.map.is_some() {
        map = grid.iter().map(|b| b.segment_id).collect();
    }
    let mut prev = None;
    let mut prev_map = None;
    for i in 0..if inter { 2 } else { 0 } {
        let source = synthetic_picture(width, height, rng);
        let mut next = random_inter_grid(&layout, rng);
        let params = random_inter_params(rng);
        header = inter_header(width, height, tiles, base_q_idx, params);
        segment(&mut header, &mut next, &map, false, i == 1, rng);
        coded = encode_inter_frame(
            &source,
            &mut next,
            &layout,
            &header.quantization,
            &params,
            &coded.recon,
            Some(&grid),
        );
        prev_map = Some(map.clone());
        if header.segmentation.enabled && header.segmentation.map.is_some() {
            map = next.iter().map(|b| b.segment_id).collect();
        }
        prev = Some(std::mem::replace(&mut grid, next));
    }
    let (bytes, superblock_bits) = write(
        header,
        tx_mode,
        &grid,
        &coded,
        prev.as_deref(),
        prev_map.as_deref(),
    );
    RandomFrame {
        width,
        height,
        header,
        tx_mode,
        grid,
        prev,
        strides: coded.recon.strides,
        levels: coded.levels,
        bytes,
        superblock_bits,
    }
}

/// Each plane's nonzero map as the frame coding kernels write it. Units that no coded transform
/// block covers, past the frame's edge, are set, which the entropy coder must not read.
fn frame_nonzero_maps(frame: &RandomFrame) -> [Vec<u32>; 3] {
    let layout = Layout::new(
        frame.width,
        frame.height,
        frame.header.tiles.log2_cols,
        frame.tx_mode,
    );
    nonzero_maps(&layout, &frame.grid, &frame.levels, frame.strides, 1)
}

/// A static map's words as a frame's entropy coding finds them: each superblock's kind after the
/// quantizer choice, its last quantizer before the frame and after it, and its history.
struct MapWords {
    statics: Vec<u32>,
    saved_q: Vec<u32>,
    last_q: Vec<u32>,
    history: Vec<u32>,
}

impl MapWords {
    /// Changed, refined and static superblocks at random, a third of the coded unchanged ones
    /// settling at their own quantizer.
    fn random(superblocks: usize, rng: &mut Rng) -> Self {
        let kinds = [0, 2, 3];
        let statics = (0..superblocks)
            .map(|_| kinds[rng.below(3) as usize])
            .collect();
        let saved_q: Vec<u32> = (0..superblocks)
            .map(|_| 1 + rng.below(255) as u32)
            .collect();
        let last_q = saved_q
            .iter()
            .map(|&q| {
                if rng.below(3) == 0 {
                    q
                } else {
                    1 + rng.below(255) as u32
                }
            })
            .collect();
        let history = (0..superblocks).map(|_| rng.next_u64() as u32).collect();
        Self {
            statics,
            saved_q,
            last_q,
            history,
        }
    }
}

/// The paths that code a frame: the parallel one, with room for any frame's symbols (64 a sample),
/// and the serial one, with room for none.
const PATHS: [(&str, usize); 2] = [("parallel", 64), ("serial", 0)];

/// What [`code_on_gpu`] reads back.
struct Coded {
    /// The frame's bytes, `None` if a tile did not fit.
    bytes: Option<Vec<u8>>,
    /// The bits of its changed and of its refined superblocks.
    parts: [u32; 2],
    /// The histories the map holds after it.
    history: Option<Vec<u32>>,
    /// Whether its symbols were generated side by side.
    parallel: bool,
}

/// Codes `frame`'s tiles on the GPU, `capacity` bytes for each, after the headers the host
/// writes, with room for `symbols` bool symbols a sample and `map` the static map.
fn code_on_gpu<G: Gpu>(
    gpu: &G,
    coder: &EntropyCoder<G::Kernel, G::Buffer>,
    frame: &RandomFrame,
    capacity: usize,
    symbols: usize,
    map: Option<&MapWords>,
) -> Coded {
    let tiles = frame.header.tiles;
    let (width, height) = (frame.width, frame.height);
    let blocks = FrameOutput::new(gpu, width, height).unwrap();
    let prev = FrameOutput::new(gpu, width, height).unwrap();
    let out = EntropyOutput::with_symbols(
        gpu,
        width,
        height,
        1 << (tiles.log2_cols + tiles.log2_rows),
        capacity,
        symbols * width * height,
    )
    .unwrap();
    let statics = map.map(|_| StaticMap::new(gpu, frame.width, frame.height).unwrap());
    let maps = frame_nonzero_maps(frame);
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    let mut upload = |bytes: Vec<u8>, to: &G::Buffer| {
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        gpu.copy(&mut batch, &host, 0, to, 0, bytes.len()).unwrap();
        keep.push(host);
    };
    let mut upload_grid = |grid: &[BlockInfo], out: &FrameOutput<G::Buffer>| {
        let words: Vec<[u32; 2]> = grid.iter().map(cell_words).collect();
        upload(
            words.iter().flat_map(|w| w[0].to_le_bytes()).collect(),
            &out.grid,
        );
        upload(
            words.iter().flat_map(|w| w[1].to_le_bytes()).collect(),
            &out.mvs,
        );
    };
    upload_grid(&frame.grid, &blocks);
    if let Some(grid) = &frame.prev {
        upload_grid(grid, &prev);
    }
    for p in 0..3 {
        let levels = frame.levels[p].iter().flat_map(|l| l.to_le_bytes());
        upload(levels.collect(), &blocks.levels[p]);
        let map = maps[p].iter().flat_map(|u| u.to_le_bytes());
        upload(map.collect(), &blocks.nonzero[p]);
    }
    if let (Some(words), Some(statics)) = (map, &statics) {
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
        upload(bytes(&words.statics), &statics.statics);
        upload(bytes(&words.saved_q), &statics.saved_q);
        upload(bytes(&words.last_q), &statics.last_q);
        upload(bytes(&words.history), &statics.history);
    }
    let entropy = EntropyFrame {
        header: &frame.header,
        tx_mode: frame.tx_mode,
        blocks: &blocks,
        prev: frame.prev.as_ref().map(|_| &prev),
        map: statics.as_ref(),
    };
    coder.record(gpu, &mut batch, &entropy, &out).unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

    let mut bytes = vec![0; 1024];
    let len = write_headers(&frame.header, frame.tx_mode, &mut bytes).unwrap();
    bytes.truncate(len);
    let parts = out.parts().unwrap();
    let history = statics.map(|statics| {
        let host = gpu.alloc(statics.history.size(), Memory::Host).unwrap();
        let mut batch = gpu.batch().unwrap();
        gpu.copy(
            &mut batch,
            &statics.history,
            0,
            &host,
            0,
            statics.history.size(),
        )
        .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        let mut bytes = vec![0; statics.history.size()];
        host.read(0, &mut bytes).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    });
    Coded {
        bytes: out.read(&mut bytes).unwrap().map(|_| bytes),
        parts,
        history,
        parallel: out.parallel().unwrap(),
    }
}

/// The sizes of the key frame test, and a tall one whose superblocks at the right edge hold one
/// column of 8x8 cells: blocks there cross the frame's edge below others that do not.
const SIZES: [(usize, usize); 9] = [
    (8, 8),
    (17, 9),
    (64, 64),
    (65, 33),
    (130, 70),
    (352, 288),
    (520, 72),
    (1100, 40),
    (136, 264),
];

/// The frames coded at each size: key frames and inter frames without segmentation, with ids
/// coded by the tree and with none sent; and three inter frames with ids coded against the
/// previous map, the coding with the most cases: the prediction and its flag's contexts meet the
/// frame's and the tiles' edges.
const CASES: [(bool, Ids); 9] = [
    (false, Ids::Off),
    (false, Ids::Tree),
    (false, Ids::Predicted),
    (true, Ids::Off),
    (true, Ids::Tree),
    (true, Ids::Predicted),
    (true, Ids::Temporal),
    (true, Ids::Temporal),
    (true, Ids::Temporal),
];

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_tiles_match_the_cpu_writer_on_random_frames() {
    tiles_match_the_cpu_writer_on_random_frames(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_tiles_match_the_cpu_writer_on_random_frames() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        tiles_match_the_cpu_writer_on_random_frames(&instance.open(device).unwrap());
    }
}

fn tiles_match_the_cpu_writer_on_random_frames<G: Gpu>(gpu: &G) {
    let coder = EntropyCoder::new(gpu).unwrap();
    let mut rng = Rng::new(0x0065_6e74_726f_7079);
    for (width, height) in SIZES {
        for (inter, ids) in CASES {
            // Lossless frames take the Walsh-Hadamard transform, which the GPU does not.
            let q = 1 + rng.below(255) as u8;
            let frame = random_frame(width, height, q, inter, ids, &mut rng);
            // Any tile fits in the frame's size at 16 bytes a pixel.
            let capacity = 4096 + 16 * width * height;
            // Inter frames: changed, refined and static superblocks at random; key frames count
            // every superblock as changed, whatever the map says.
            let map = MapWords::random(frame.superblock_bits.len(), &mut rng);
            for (path, symbols) in PATHS {
                let Coded {
                    bytes,
                    parts,
                    history,
                    parallel,
                } = code_on_gpu(gpu, &coder, &frame, capacity, symbols, Some(&map));
                assert_eq!(
                    parallel,
                    symbols != 0,
                    "{width}x{height} {:?} on {}, {path}: the path taken",
                    frame.header.tiles,
                    gpu.name()
                );
                let first = bytes.as_ref().map(|b| {
                    b.iter()
                        .zip(&frame.bytes)
                        .position(|(x, y)| x != y)
                        .unwrap_or(b.len().min(frame.bytes.len()))
                });
                assert!(
                    bytes.as_ref() == Some(&frame.bytes),
                    "{width}x{height} {} {:?} {:?} ids {ids:?} q {q} on {}, {path}: the frame's bytes \
                 differ: {:?} bytes against {}, first at {first:?}",
                    if frame.prev.is_some() { "inter" } else { "key" },
                    frame.tx_mode,
                    frame.header.tiles,
                    gpu.name(),
                    bytes.as_ref().map(Vec::len),
                    frame.bytes.len(),
                );
                let mut expected = [0u32; 2];
                let mut histories = map.history.clone();
                for (i, &bits) in frame.superblock_bits.iter().enumerate() {
                    let kind = if inter { map.statics[i] } else { 0 };
                    match kind {
                        0 => expected[0] += bits,
                        2 => expected[1] += bits,
                        _ => {}
                    }
                    if kind != 3 {
                        let q = |words: &[u32]| u8::try_from(words[i]).unwrap();
                        histories[i] = History::from_word(map.history[i])
                            .coded(kind == 0, q(&map.saved_q), q(&map.last_q), bits)
                            .word();
                    }
                }
                assert_eq!(
                    parts,
                    expected,
                    "{width}x{height} {:?} ids {ids:?} on {}, {path}: changed and refined bits",
                    frame.header.tiles,
                    gpu.name()
                );
                assert!(
                    history.as_ref() == Some(&histories),
                    "{width}x{height} {:?} ids {ids:?} on {}, {path}: the histories",
                    frame.header.tiles,
                    gpu.name()
                );
            }
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_tiles_that_overflow_their_slots_are_reported() {
    tiles_that_overflow_their_slots_are_reported(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_tiles_that_overflow_their_slots_are_reported() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        tiles_that_overflow_their_slots_are_reported(&instance.open(device).unwrap());
    }
}

fn tiles_that_overflow_their_slots_are_reported<G: Gpu>(gpu: &G) {
    let coder = EntropyCoder::new(gpu).unwrap();
    let mut rng = Rng::new(0x6f76_6572);
    let mut frame = random_frame(64, 64, 40, false, Ids::Off, &mut rng);
    let tiles = frame.header.tiles;
    for (path, symbols) in PATHS {
        frame.header.tiles = tiles;
        let fits = code_on_gpu(gpu, &coder, &frame, 1 << 16, symbols, None).bytes;
        assert!(fits.as_ref() == Some(&frame.bytes), "{path}");
        for log2_rows in [0, 1] {
            // Of two tile rows, the first holds no superblock row: that empty tile fits in 8
            // bytes, the other does not.
            frame.header.tiles = TileLayout {
                log2_rows,
                ..frame.header.tiles
            };
            let over = code_on_gpu(gpu, &coder, &frame, 8, symbols, None).bytes;
            assert!(over.is_none(), "{path}, tile rows {log2_rows}");
        }
    }
}
