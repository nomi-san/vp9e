//! The GPU entropy coder against the CPU frame writer, on frames the CPU reference encoder coded
//! from random decisions: rectangular blocks and directional modes, which the GPU's coders do not
//! choose, under every transform mode and tile layout; key frames, and inter frames with every
//! inter mode, with the previous frame's motion vectors; segment ids, coded by the tree, against
//! the previous frame's map or not at all, and what segments imply. The bits of the changed and
//! the refined superblocks a static map names come out as the CPU writer counts them, and each
//! coded superblock's history as `vp9e_core::rate::History` keeps it. Every frame is coded by both
//! paths: the parallel one, with room for its symbols, in the bool coder's chunks and in small
//! ones, and the serial one, with none; through outputs that code frame after frame. A frame whose
//! symbols fit has them counted, and its probabilities updated where they pay, even where its
//! coded bytes do not fit and the serial path codes it; one whose symbols do not fit codes with
//! the defaults.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;

use vp9e::entropy::{
    CHUNK_WORDS, EntropyCoder, EntropyFrame, EntropyOutput, GROUP_CHUNKS, SymbolRoom,
};
use vp9e::frame::{FrameOutput, cell_words};
use vp9e::statics::StaticMap;
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels, write_uncompressed_header};
use vp9e_core::header::{FrameHeader, TileLayout};
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_core::rate::History;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_kernels::{entropy_output, entropy_spec, param_bytes, tile_entropy};
use vp9e_ref::encoder::{CodedFrame, Layout, encode_inter_frame, encode_key_frame, nonzero_maps};
use vp9e_ref::streams::{
    INTRA_MODES, Rng, STREAM_TX_MODES, assign_segments, inter_header, key_header, key_tx_mode,
    random_gpu_segmentation, random_inter_grid, random_inter_params, random_intra_grid,
    random_tiles, synthetic_picture,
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
    /// The CPU writer's bytes, and each superblock's bits, raster order, as it counts them: with
    /// the probabilities the frame's own counts choose, and with the defaults.
    updated: (Vec<u8>, Vec<u32>),
    defaults: (Vec<u8>, Vec<u32>),
}

impl RandomFrame {
    /// What the CPU writer makes of the frame, updated where the GPU has the frame's symbols to
    /// count.
    fn expected(&self, counted: bool) -> &(Vec<u8>, Vec<u32>) {
        if counted {
            &self.updated
        } else {
            &self.defaults
        }
    }
}

fn write(
    header: FrameHeader,
    tx_mode: TxMode,
    grid: &[BlockInfo],
    coded: &CodedFrame,
    prev: Option<&[BlockInfo]>,
    prev_segment_ids: Option<&[u8]>,
    updates: bool,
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
        updates,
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
    tiles: Option<TileLayout>,
    rng: &mut Rng,
) -> RandomFrame {
    let tx_mode = rng.pick(&STREAM_TX_MODES);
    let tiles = tiles.unwrap_or_else(|| random_tiles(width, rng));
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let key_layout = Layout {
        tx_mode: key_tx_mode(tx_mode),
        ..layout
    };
    let source = synthetic_picture(width, height, rng);
    let mut grid = random_intra_grid(&key_layout, rng, false);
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
    let mut coded = encode_key_frame(&source, &mut grid, &key_layout, &header.quantization);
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
            &header.segmentation,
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
    // The last frame's transform mode.
    let tx_mode = if inter { tx_mode } else { key_layout.tx_mode };
    let [updated, defaults] = [true, false].map(|updates| {
        write(
            header,
            tx_mode,
            &grid,
            &coded,
            prev.as_deref(),
            prev_map.as_deref(),
            updates,
        )
    });
    RandomFrame {
        width,
        height,
        header,
        tx_mode,
        grid,
        prev,
        strides: coded.recon.strides,
        levels: coded.levels,
        updated,
        defaults,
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
    /// Changed (refreshed or not), refined and static superblocks at random, a third of the coded
    /// unchanged ones settling at their own quantizer.
    fn random(superblocks: usize, rng: &mut Rng) -> Self {
        let kinds = [0, 2, 3, 4];
        let statics = (0..superblocks)
            .map(|_| kinds[rng.below(4) as usize])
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

/// A path that codes a frame: room for `symbols` bool symbols and `bytes` coded bytes a sample,
/// and the bool coder's chunk and group sizes.
struct Path {
    name: &'static str,
    symbols: usize,
    bytes: usize,
    chunk_words: usize,
    group_chunks: usize,
}

impl Path {
    /// Whether the path generates and codes the frame's symbols side by side.
    fn parallel(&self) -> bool {
        self.symbols != 0 && self.bytes != 0
    }

    /// Whether the frame's symbols, generated side by side, are counted: whatever codes them.
    fn counted(&self) -> bool {
        self.symbols != 0
    }
}

/// The paths that code a frame: the parallel one, with room for any frame's symbols (the random
/// frames take 13 a sample at most) and bytes, in the coder's chunks and groups, and in small
/// ones, which the runs, carries and superblocks of every frame cross; and the serial one, for a
/// frame whose symbols do not fit, and for one whose symbols fit and whose bytes do not.
const PATHS: [Path; 4] = [
    Path {
        name: "parallel",
        symbols: 64,
        bytes: 32,
        chunk_words: CHUNK_WORDS,
        group_chunks: GROUP_CHUNKS,
    },
    Path {
        name: "parallel, small chunks",
        symbols: 16,
        bytes: 8,
        chunk_words: 8,
        group_chunks: 2,
    },
    Path {
        name: "serial",
        symbols: 0,
        bytes: 0,
        chunk_words: CHUNK_WORDS,
        group_chunks: GROUP_CHUNKS,
    },
    Path {
        name: "serial, its bytes past the room",
        symbols: 64,
        bytes: 0,
        chunk_words: CHUNK_WORDS,
        group_chunks: GROUP_CHUNKS,
    },
];

/// Room for `frame`'s tiles, `capacity` bytes each, on `path`.
fn output<G: Gpu>(
    gpu: &G,
    frame: &RandomFrame,
    capacity: usize,
    path: &Path,
) -> EntropyOutput<G::Buffer> {
    let tiles = frame.header.tiles;
    let room = SymbolRoom {
        symbols: path.symbols * frame.width * frame.height,
        bytes: path.bytes * frame.width * frame.height,
        chunk_words: path.chunk_words,
        group_chunks: path.group_chunks,
    };
    let count = 1 << (tiles.log2_cols + tiles.log2_rows);
    EntropyOutput::with_room(gpu, frame.width, frame.height, count, capacity, room).unwrap()
}

/// What [`code_on_gpu`] reads back.
struct Coded {
    /// The frame's bytes, `None` if a tile did not fit.
    bytes: Option<Vec<u8>>,
    /// The bits of its changed and of its refined superblocks.
    parts: [u32; 2],
    /// The histories the map holds after it.
    history: Option<Vec<u32>>,
    /// Whether its symbols were generated side by side, and whether they were counted.
    parallel: bool,
    counted: bool,
}

/// Codes `frame`'s tiles and compressed header on the GPU into `out`, after the uncompressed header
/// the host writes, with `map` the static map.
fn code_on_gpu<G: Gpu>(
    gpu: &G,
    coder: &EntropyCoder<G::Kernel, G::Buffer>,
    frame: &RandomFrame,
    out: &EntropyOutput<G::Buffer>,
    map: Option<&MapWords>,
) -> Coded {
    let (width, height) = (frame.width, frame.height);
    let blocks = FrameOutput::new(gpu, width, height).unwrap();
    let prev = FrameOutput::new(gpu, width, height).unwrap();
    let statics = map.map(|_| StaticMap::new(gpu, frame.width, frame.height).unwrap());
    let maps = frame_nonzero_maps(frame);
    let mut batch = gpu.batch().unwrap();
    // Bytes the coder leaves unwritten show as 0xff.
    let slots = out.slots();
    gpu.fill(&mut batch, slots, 0, slots.size(), u32::MAX)
        .unwrap();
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
        // The segment tree's probability 1 the quantizer choice would have written: the
        // header's, which the CPU writer codes with.
        let second = frame
            .header
            .segmentation
            .map
            .map_or(255, |m| u32::from(m.tree_probs[1]));
        upload(bytes(&[0, second]), &statics.refresh);
    }
    let entropy = EntropyFrame {
        header: &frame.header,
        tx_mode: frame.tx_mode,
        blocks: &blocks,
        prev: frame.prev.as_ref().map(|_| &prev),
        map: statics.as_ref(),
    };
    coder.record(gpu, &mut batch, &entropy, out).unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

    let compressed = u16::try_from(out.compressed_length().unwrap()).unwrap();
    let mut bytes = vec![0; 1024];
    let len = write_uncompressed_header(&frame.header, compressed, &mut bytes).unwrap();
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
        counted: out.counted().unwrap(),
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
        // Any tile fits in the frame's size at 16 bytes a pixel.
        let capacity = 4096 + 16 * width * height;
        // Per path and tile count, an output that codes frame after frame, as a session's does.
        let mut outputs = HashMap::new();
        for (inter, ids) in CASES {
            // Lossless frames take the Walsh-Hadamard transform, which the GPU does not.
            let q = 1 + rng.below(255) as u8;
            let frame = random_frame(width, height, q, inter, ids, None, &mut rng);
            // Inter frames: changed, refined and static superblocks at random; key frames count
            // every superblock as changed, whatever the map says.
            let map = MapWords::random(frame.updated.1.len(), &mut rng);
            for (i, path) in PATHS.iter().enumerate() {
                let tiles = frame.header.tiles;
                let out = outputs
                    .entry((i, tiles.log2_cols, tiles.log2_rows))
                    .or_insert_with(|| output(gpu, &frame, capacity, path));
                let Coded {
                    bytes,
                    parts,
                    history,
                    parallel,
                    counted,
                } = code_on_gpu(gpu, &coder, &frame, out, Some(&map));
                assert_eq!(counted, path.counted(), "{width}x{height}: counted");
                let expected = path.parallel();
                let (cpu_bytes, superblock_bits) = frame.expected(path.counted());
                let path = path.name;
                assert_eq!(
                    parallel,
                    expected,
                    "{width}x{height} {:?} on {}, {path}: the path taken",
                    frame.header.tiles,
                    gpu.name()
                );
                let first = bytes.as_ref().map(|b| {
                    b.iter()
                        .zip(cpu_bytes)
                        .position(|(x, y)| x != y)
                        .unwrap_or(b.len().min(cpu_bytes.len()))
                });
                assert!(
                    bytes.as_ref() == Some(cpu_bytes),
                    "{width}x{height} {} {:?} {:?} ids {ids:?} q {q} on {}, {path}: the frame's bytes \
                 differ: {:?} bytes against {}, first at {first:?}",
                    if frame.prev.is_some() { "inter" } else { "key" },
                    frame.tx_mode,
                    frame.header.tiles,
                    gpu.name(),
                    bytes.as_ref().map(Vec::len),
                    cpu_bytes.len(),
                );
                let mut expected = [0u32; 2];
                let mut histories = map.history.clone();
                for (i, &bits) in superblock_bits.iter().enumerate() {
                    // A refreshed superblock (bit 2) counts as changed.
                    let kind = if inter { map.statics[i] & 3 } else { 0 };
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
    let mut frame = random_frame(64, 64, 40, false, Ids::Off, None, &mut rng);
    let tiles = frame.header.tiles;
    for path in &PATHS {
        let name = path.name;
        frame.header.tiles = tiles;
        let out = output(gpu, &frame, 1 << 16, path);
        let fits = code_on_gpu(gpu, &coder, &frame, &out, None).bytes;
        assert!(
            fits.as_ref() == Some(&frame.expected(path.counted()).0),
            "{name}"
        );
        for log2_rows in [0, 1] {
            // Of two tile rows, the first holds no superblock row: that empty tile fits in 8
            // bytes, the other does not.
            frame.header.tiles = TileLayout {
                log2_rows,
                ..frame.header.tiles
            };
            let out = output(gpu, &frame, 8, path);
            let over = code_on_gpu(gpu, &coder, &frame, &out, None).bytes;
            assert!(over.is_none(), "{name}, tile rows {log2_rows}");
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_a_frame_of_256_superblocks_codes_alike() {
    a_frame_of_256_superblocks_codes_alike(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_a_frame_of_256_superblocks_codes_alike() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        a_frame_of_256_superblocks_codes_alike(&instance.open(device).unwrap());
    }
}

/// A frame of exactly 256 superblocks, in one row: the entropy scan's threads take one each, and
/// the last tile ends where the last thread's superblock does.
fn a_frame_of_256_superblocks_codes_alike<G: Gpu>(gpu: &G) {
    let coder = EntropyCoder::new(gpu).unwrap();
    let mut rng = Rng::new(0x0100);
    // The fewest tile columns 256 superblock columns take.
    let tiles = TileLayout {
        log2_cols: 2,
        log2_rows: 0,
    };
    let frame = random_frame(64 * 255 + 1, 8, 100, false, Ids::Off, Some(tiles), &mut rng);
    let capacity = 4096 + 16 * frame.width * frame.height;
    for path in &PATHS {
        let out = output(gpu, &frame, capacity, path);
        let coded = code_on_gpu(gpu, &coder, &frame, &out, None);
        let name = path.name;
        assert!(
            coded.bytes.as_ref() == Some(&frame.expected(path.counted()).0),
            "{name} on {}",
            gpu.name()
        );
        assert_eq!(coded.parallel, path.parallel(), "{name} on {}", gpu.name());
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_tile_bytes_take_their_carries() {
    tile_bytes_take_their_carries(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_tile_bytes_take_their_carries() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        tile_bytes_take_their_carries(&instance.open(device).unwrap());
    }
}

/// The words of the bool coder's tile and frame layouts that entropy_output reads (lib/coder).
const TILE_WORDS: usize = 10;
const TILE_LENGTH: usize = 6;
const TILE_FIRST_DIGIT: usize = 7;
const TILE_FIRST_OUTPUT: usize = 8;
const LAYOUT_DIGITS: usize = 5;
const LAYOUT_OUTPUT: usize = 6;

/// A tile's bytes from its digits, each the sum of a byte's contributions before carries,
/// carried one byte at a time from the last: the first `length`, and the padding byte after a last
/// byte that looks like a superframe index's marker.
fn carried(digits: &[u32], length: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; digits.len()];
    let mut carry = 0;
    for (byte, digit) in bytes.iter_mut().zip(digits).rev() {
        let value = digit + carry;
        *byte = value as u8;
        carry = value >> 8;
    }
    bytes.truncate(length);
    if bytes.last().is_some_and(|b| b & 0xe0 == 0xc0) {
        bytes.push(0);
    }
    bytes
}

fn host_words<G: Gpu>(gpu: &G, words: &[u32]) -> G::Buffer {
    let buffer = gpu.alloc(4 * words.len().max(1), Memory::Host).unwrap();
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    buffer.write(0, &bytes).unwrap();
    buffer
}

/// entropy_output alone, on tiles of digits made to carry: runs of bytes of 255 that carries pass
/// through, which coded frames almost never have; digits up to the 2^17 the coder keeps them
/// under; last bytes that take the padding byte, at lengths of every remainder modulo 4; and a
/// tile at its slot's capacity, which the padding byte takes past it. The slots start as 0xff, so a
/// byte the kernel does not write shows.
fn tile_bytes_take_their_carries<G: Gpu>(gpu: &G) {
    let kernel = gpu.load(&entropy_output::KERNEL).unwrap();
    let mut rng = Rng::new(0x6361_7272);
    let (tiles, capacity) = (8, 1024);
    for round in 0..32 {
        let mut digits = Vec::new();
        let mut layout = vec![0u32; TILE_WORDS * tiles];
        let mut expected = Vec::new();
        let mut words = 0;
        for t in 0..tiles {
            let length = if t + 1 == tiles {
                capacity - round % 2
            } else {
                4 * (1 + rng.below(200) as usize) + t % 4
            };
            // A digit per byte and one past the last, which only low bytes reach; then a 0.
            let mut tile: Vec<u32> = (0..=length)
                .map(|_| match rng.below(10) {
                    0..=5 => 255,
                    6 => 256 + rng.below(256) as u32,
                    7 => rng.below(1 << 17) as u32,
                    _ => rng.below(256) as u32,
                })
                .collect();
            tile.push(0);
            if (round + t) % 2 == 0 {
                tile[length - 1] = 0xc0 + rng.below(32) as u32;
                tile[length] = rng.below(256) as u32;
            }
            let at = TILE_WORDS * t;
            layout[at + TILE_LENGTH] = length as u32;
            layout[at + TILE_FIRST_DIGIT] = digits.len() as u32;
            layout[at + TILE_FIRST_OUTPUT] = words;
            words += length as u32 / 4 + 1;
            expected.push(carried(&tile, length));
            digits.extend(tile);
        }
        let mut frame_layout = [0u32; 7];
        frame_layout[1] = 1;
        frame_layout[LAYOUT_DIGITS] = digits.len() as u32;
        frame_layout[LAYOUT_OUTPUT] = words;
        let slots = host_words(gpu, &vec![u32::MAX; tiles * capacity / 4]);
        let sizes = host_words(gpu, &[0; 8]);
        let (digits, tile_layout) = (host_words(gpu, &digits), host_words(gpu, &layout));
        let layout = host_words(gpu, &frame_layout);
        let frame = tile_entropy::Frame {
            output: slots.address(),
            sizes: sizes.address(),
            layout: layout.address(),
            tile_layout: tile_layout.address(),
            digits: digits.address(),
            tile_cols_log2: 3,
            capacity: capacity as u32,
            ..Default::default()
        };
        let params = gpu
            .alloc(size_of::<tile_entropy::Frame>(), Memory::Host)
            .unwrap();
        params.write(0, param_bytes(&frame)).unwrap();
        // Fewer threads than words: each takes its turns.
        let stride = entropy_spec::Params {
            frame: params.address(),
            stride: 2 * entropy_output::KERNEL.group[0],
            pad: 0,
        };
        let mut batch = gpu.batch().unwrap();
        gpu.dispatch(&mut batch, &kernel, [2, 1, 1], &stride)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        let mut size_bytes = [0u8; 32];
        sizes.read(0, &mut size_bytes).unwrap();
        for (t, want) in expected.iter().enumerate() {
            let size = u32::from_le_bytes(size_bytes[4 * t..4 * t + 4].try_into().unwrap());
            if want.len() > capacity {
                assert_eq!(size, u32::MAX, "round {round} tile {t} on {}", gpu.name());
                continue;
            }
            assert_eq!(
                size as usize,
                want.len(),
                "round {round} tile {t} on {}",
                gpu.name()
            );
            let mut got = vec![0; want.len()];
            slots.read(t * capacity, &mut got).unwrap();
            assert!(
                &got == want,
                "round {round} tile {t} on {}: the bytes",
                gpu.name()
            );
        }
    }
}
