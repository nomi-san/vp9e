//! GPU inter frames against the CPU reference encoder: for the same decisions, the reference must
//! settle the same motion vectors and compute the same skip flags, levels and reconstruction, the
//! frames' bytes must be the CPU writer's, and the stream must decode to the reconstructions. Each
//! frame predicts from the one before it, which stays on the GPU, as in the encoder.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput};
use vp9e::frame::{FrameOutput, block_info};
use vp9e::inter::{InterCoder, InterFrameParams};
use vp9e::intra::{IntraCoder, IntraFrameParams, IntraPolicy};
use vp9e::source::GpuPicture;
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels, write_headers};
use vp9e_core::header::{FrameHeader, FrameType, Quantization, TileLayout, tile_cols_log2_range};
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Layout, Picture, encode_inter_frame, encode_key_frame};
use vp9e_ref::streams::{
    Rng, TX_MODES, inter_header, key_header, random_gpu_inter_grid, random_inter_params,
    synthetic_picture,
};

struct Coders<G: Gpu> {
    intra: IntraCoder<G::Kernel>,
    inter: InterCoder<G::Kernel, G::Buffer>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

/// A coded frame, read back from the GPU.
struct Coded {
    recon: Picture,
    levels: [Vec<i32>; 3],
    grid: Vec<BlockInfo>,
    /// The headers the host wrote, then the tiles the GPU coded.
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

/// What a frame is: a key frame and its partition policy, or an inter frame and its decisions,
/// predicting from the previous frame.
enum Kind<'a, B> {
    Key(IntraFrameParams),
    Inter(InterFrameParams<'a, B>),
}

/// Uploads `source`, codes it on the GPU into `out` and reads everything back.
fn code_on_gpu<G: Gpu>(
    gpu: &G,
    coders: &Coders<G>,
    source: &Picture,
    header: &FrameHeader,
    tx_mode: TxMode,
    kind: &Kind<'_, G::Buffer>,
    out: &FrameOutput<G::Buffer>,
) -> Coded {
    let (width, height) = (source.width, source.height);
    let gpu_source = GpuPicture::new(gpu, width, height).unwrap();
    let tiles = 1 << (header.tiles.log2_cols + header.tiles.log2_rows);
    // Any tile fits in the frame's size at 16 bytes a pixel.
    let entropy_out = EntropyOutput::new(gpu, tiles, 4096 + 16 * width * height).unwrap();
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    for (plane, dst) in source.planes.iter().zip(&gpu_source.planes) {
        let host = gpu.alloc(plane.len(), Memory::Host).unwrap();
        host.write(0, plane).unwrap();
        gpu.copy(&mut batch, &host, 0, dst, 0, plane.len()).unwrap();
        keep.push(host);
    }
    let prev = match kind {
        Kind::Key(params) => {
            coders
                .intra
                .record(gpu, &mut batch, &gpu_source, out, params)
                .unwrap();
            None
        }
        Kind::Inter(params) => {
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
    let grid = read(&out.grid);
    let mvs = read(&out.mvs);
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

    let mut picture = Picture::new(width, height, 0);
    for (plane, host) in picture.planes.iter_mut().zip(&recon) {
        host.read(0, plane).unwrap();
    }
    let mut bytes = vec![0; 1024];
    let len = write_headers(header, tx_mode, &mut bytes).unwrap();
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
        grid: words(&bytes_of::<G>(&grid))
            .zip(words(&bytes_of::<G>(&mvs)))
            .map(|(cell, mv)| block_info(cell, mv).unwrap())
            .collect(),
        bytes,
    }
}

/// The bytes the CPU writer makes of a coded frame.
fn cpu_bytes(
    header: FrameHeader,
    tx_mode: TxMode,
    coded: &Coded,
    prev: Option<&[BlockInfo]>,
) -> Vec<u8> {
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    });
    let (width, height) = (coded.recon.width, coded.recon.height);
    let mut out = vec![0; (1 << 16) + 16 * width * height];
    let len = Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: &coded.grid,
        levels: Some(levels),
        prev_blocks: prev,
    }
    .write(&mut out)
    .unwrap();
    out.truncate(len);
    out
}

/// Decodes a stream with rusty_vp9 and returns each frame's visible planes.
fn decode(frames: &[Vec<u8>]) -> Vec<[Vec<u8>; 3]> {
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
                        frame.planes[p][start..start + pw].iter().copied()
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
    inter_frames_match_the_reference_encoder(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_inter_frames_match_the_reference_encoder() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        inter_frames_match_the_reference_encoder(&instance.open(device).unwrap());
    }
}

fn inter_frames_match_the_reference_encoder<G: Gpu>(gpu: &G) {
    let coders = Coders {
        intra: IntraCoder::new(gpu).unwrap(),
        inter: InterCoder::new(gpu).unwrap(),
        entropy: EntropyCoder::new(gpu).unwrap(),
    };
    let mut rng = Rng::new(0x0069_6e74_6572);
    for (width, height) in SIZES {
        for tx_mode in TX_MODES {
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
            let what = format!(
                "{width}x{height} {tx_mode:?} q {base_q_idx} {tiles:?} on {}",
                gpu.name()
            );
            let outputs = [0, 1].map(|_| FrameOutput::new(gpu, width, height).unwrap());

            // The key frame, which the GPU's intra coder decides.
            let source = synthetic_picture(width, height, &mut rng);
            let header = key_header(width, height, tiles, base_q_idx);
            let block = rng.pick(&[
                BlockSize::B8x8,
                BlockSize::B16x16,
                BlockSize::B32x32,
                BlockSize::B64x64,
            ]);
            let params = IntraFrameParams {
                policy: IntraPolicy { block, tx_mode },
                tiles,
                quantization,
            };
            let mut coded = code_on_gpu(
                gpu,
                &coders,
                &source,
                &header,
                tx_mode,
                &Kind::Key(params),
                &outputs[0],
            );
            let mut grid = coded.grid.clone();
            let cpu = encode_key_frame(&source, &mut grid, &layout, &quantization);
            assert!(
                grid == coded.grid && cpu.levels == coded.levels && cpu.recon == coded.recon,
                "{what}: the key frame differs"
            );
            assert!(
                coded.bytes == cpu_bytes(header, tx_mode, &coded, None),
                "{what}: the key frame's bytes differ"
            );
            let mut frames = vec![coded.bytes.clone()];
            let mut pictures = vec![coded.recon.clone()];

            for n in 1..3 {
                // A new picture, or LAST's again: then every block predicting with a zero vector
                // is left without residual.
                let source = if rng.below(2) == 0 {
                    synthetic_picture(width, height, &mut rng)
                } else {
                    coded.recon.clone()
                };
                let decisions = random_gpu_inter_grid(&layout, &mut rng);
                let inter = random_inter_params(&mut rng);
                let header = inter_header(width, height, tiles, base_q_idx, inter);
                let (last, out) = (&outputs[(n - 1) % 2], &outputs[n % 2]);
                let params = InterFrameParams {
                    decisions: &decisions,
                    last: &last.recon,
                    prev: Some(last),
                    tiles,
                    tx_mode,
                    quantization,
                    filter: inter.interp_filter,
                    allow_high_precision_mv: inter.allow_high_precision_mv,
                };
                let gpu_coded = code_on_gpu(
                    gpu,
                    &coders,
                    &source,
                    &header,
                    tx_mode,
                    &Kind::Inter(params),
                    out,
                );
                let mut grid = decisions.clone();
                let cpu = encode_inter_frame(
                    &source,
                    &mut grid,
                    &layout,
                    &quantization,
                    &inter,
                    &coded.recon,
                    Some(&coded.grid),
                );
                let what = format!("{what}, inter frame {n}");
                let differing = grid.iter().zip(&gpu_coded.grid).position(|(a, b)| a != b);
                assert!(
                    differing.is_none(),
                    "{what}: cell {differing:?} differs: CPU {:?}, GPU {:?}",
                    differing.map(|i| grid[i]),
                    differing.map(|i| gpu_coded.grid[i]),
                );
                assert!(cpu.levels == gpu_coded.levels, "{what}: levels differ");
                assert!(
                    cpu.recon == gpu_coded.recon,
                    "{what}: reconstruction differs"
                );
                let FrameType::Inter(_) = header.frame_type else {
                    unreachable!()
                };
                assert!(
                    gpu_coded.bytes == cpu_bytes(header, tx_mode, &gpu_coded, Some(&coded.grid)),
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
