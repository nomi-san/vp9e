//! The GPU entropy coder against the CPU frame writer, on key frames the CPU reference encoder
//! coded from random partitions and modes: rectangular blocks and directional modes, which the
//! GPU's intra coder does not choose, under every transform mode and tile layout.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::entropy::{EntropyCoder, EntropyOutput};
use vp9e::intra::{IntraFrameParams, IntraOutput, IntraPolicy};
use vp9e_core::block::BlockSize;
use vp9e_core::frame::{Frame, Levels, write_headers};
use vp9e_core::modes::{BlockInfo, Prediction};
use vp9e_core::probs::FrameContext;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Layout, blocks_in_order, encode_key_frame, tx_blocks};
use vp9e_ref::streams::{
    Rng, TX_MODES, key_header, random_intra_grid, random_tiles, synthetic_picture,
};

/// A key frame the CPU reference encoder coded, and the bytes the CPU writer made of it.
struct RandomFrame {
    width: usize,
    height: usize,
    params: IntraFrameParams,
    grid: Vec<BlockInfo>,
    levels: [Vec<i32>; 3],
    strides: [usize; 3],
    bytes: Vec<u8>,
}

fn random_frame(width: usize, height: usize, base_q_idx: u8, rng: &mut Rng) -> RandomFrame {
    let tx_mode = rng.pick(&TX_MODES);
    let tiles = random_tiles(width, rng);
    let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
    let source = synthetic_picture(width, height, rng);
    let mut grid = random_intra_grid(&layout, rng, false);
    let header = key_header(width, height, tiles, base_q_idx);
    let coded = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: source.strides[p],
    });
    let mut bytes = vec![0; (1 << 16) + 16 * width * height];
    let len = Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: &grid,
        levels: Some(levels),
        prev_blocks: None,
    }
    .write(&mut bytes)
    .unwrap();
    bytes.truncate(len);
    RandomFrame {
        width,
        height,
        params: IntraFrameParams {
            // The entropy coder reads only the transform mode and the tiles.
            policy: IntraPolicy {
                block: BlockSize::B64x64,
                tx_mode,
            },
            tiles,
            quantization: header.quantization,
        },
        grid,
        levels: coded.levels,
        strides: source.strides,
        bytes,
    }
}

/// A block's mode-info cell, as the intra kernel writes it.
fn cell(block: &BlockInfo) -> u32 {
    let Prediction::Intra { y, uv } = block.prediction else {
        unreachable!("key frames are intra")
    };
    block.size as u32 | u32::from(block.skip) << 4 | (y as u32) << 8 | (uv as u32) << 12
}

/// Each plane's nonzero map as the intra kernel writes it: per 4x4 unit, whether the transform
/// block covering it keeps a nonzero level. Units that no coded transform block covers, past the
/// frame's edge, are set, which the entropy coder must not read.
fn nonzero_maps(frame: &RandomFrame) -> [Vec<u32>; 3] {
    let mut maps: [Vec<u32>; 3] = std::array::from_fn(|p| vec![1; frame.levels[p].len() / 16]);
    let layout = Layout::new(
        frame.width,
        frame.height,
        frame.params.tiles.log2_cols,
        frame.params.policy.tx_mode,
    );
    for at in blocks_in_order(&frame.grid, &layout) {
        let block = frame.grid[at.mi_row * layout.mi_cols + at.mi_col];
        for tx in tx_blocks(&layout, at.mi_row, at.mi_col, at.tile_start, &block) {
            let (n, stride) = (tx.size.width(), frame.strides[tx.plane]);
            let levels = &frame.levels[tx.plane];
            let any = (0..n * n).any(|k| levels[(tx.y + k / n) * stride + tx.x + k % n] != 0);
            let units = n / 4;
            for k in 0..units * units {
                let unit = (tx.y / 4 + k / units) * (stride / 4) + tx.x / 4 + k % units;
                maps[tx.plane][unit] = u32::from(any);
            }
        }
    }
    maps
}

/// Codes `frame`'s tiles on the GPU, `capacity` bytes for each, after the headers the host
/// writes. `None` if a tile did not fit.
fn code_on_gpu<G: Gpu>(
    gpu: &G,
    coder: &EntropyCoder<G::Kernel, G::Buffer>,
    frame: &RandomFrame,
    capacity: usize,
) -> Option<Vec<u8>> {
    let tiles = frame.params.tiles;
    let intra = IntraOutput::new(gpu, frame.width, frame.height).unwrap();
    let out = EntropyOutput::new(gpu, 1 << (tiles.log2_cols + tiles.log2_rows), capacity).unwrap();
    let maps = nonzero_maps(frame);
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    let mut upload = |bytes: Vec<u8>, to: &G::Buffer| {
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        gpu.copy(&mut batch, &host, 0, to, 0, bytes.len()).unwrap();
        keep.push(host);
    };
    upload(
        frame
            .grid
            .iter()
            .flat_map(|b| cell(b).to_le_bytes())
            .collect(),
        &intra.grid,
    );
    for p in 0..3 {
        let levels = frame.levels[p].iter().flat_map(|l| l.to_le_bytes());
        upload(levels.collect(), &intra.levels[p]);
        let map = maps[p].iter().flat_map(|u| u.to_le_bytes());
        upload(map.collect(), &intra.nonzero[p]);
    }
    coder
        .record(gpu, &mut batch, &intra, &frame.params, &out)
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

    let q = frame.params.quantization.base_q_idx;
    let header = key_header(frame.width, frame.height, tiles, q);
    let mut bytes = vec![0; 1024];
    let len = write_headers(&header, frame.params.policy.tx_mode, &mut bytes).unwrap();
    bytes.truncate(len);
    out.read(&mut bytes).unwrap().map(|_| bytes)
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
        for _ in 0..8 {
            // Lossless frames take the Walsh-Hadamard transform, which the GPU does not.
            let q = 1 + rng.below(255) as u8;
            let frame = random_frame(width, height, q, &mut rng);
            // Any tile fits in the frame's size at 16 bytes a pixel.
            let capacity = 4096 + 16 * width * height;
            let bytes = code_on_gpu(gpu, &coder, &frame, capacity);
            assert!(
                bytes.as_ref() == Some(&frame.bytes),
                "{width}x{height} {:?} {:?} q {q} on {}: the frame's bytes differ",
                frame.params.policy.tx_mode,
                frame.params.tiles,
                gpu.name(),
            );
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
    let mut frame = random_frame(64, 64, 40, &mut rng);
    assert!(code_on_gpu(gpu, &coder, &frame, 1 << 16).as_ref() == Some(&frame.bytes));
    for log2_rows in [0, 1] {
        // Of two tile rows, the first holds no superblock row: that empty tile fits in 8 bytes,
        // the other does not.
        frame.params.tiles.log2_rows = log2_rows;
        assert!(code_on_gpu(gpu, &coder, &frame, 8).is_none());
    }
}
