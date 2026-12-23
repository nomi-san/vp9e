//! GPU key frames against the CPU reference encoder, at 8 and at 10 bits: with the modes the GPU
//! chose, the reference must compute the same skip flags, levels, nonzero maps and reconstruction
//! and write the same bytes, and the frame must decode to that reconstruction.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput, SymbolRoom};
use vp9e::frame::{FrameOutput, block_info};
use vp9e::intra::{IntraCoder, IntraFrameParams};
use vp9e::session::tx_mode;
use vp9e::source::GpuPicture;
use vp9e_core::frame::{Frame, Levels, write_uncompressed_header};
use vp9e_core::header::{FrameHeader, Profile, Quantization, TileLayout, tile_cols_log2_range};
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_core::tokens::max_level;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Layout, Picture, encode_key_frame, nonzero_maps};
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{Rng, key_header, synthetic_picture};

struct Coders<G: Gpu> {
    intra: IntraCoder<G::Kernel, G::Buffer>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

impl<G: Gpu> Coders<G> {
    fn new(gpu: &G, profile: Profile) -> Self {
        Self {
            intra: IntraCoder::new(gpu, profile).unwrap(),
            entropy: EntropyCoder::new(gpu, profile).unwrap(),
        }
    }
}

struct Coded<S> {
    recon: Picture<S>,
    levels: [Vec<i32>; 3],
    nonzero: [Vec<u32>; 3],
    grid: Vec<BlockInfo>,
    /// The uncompressed header the host wrote, then the compressed header and the tiles the GPU
    /// coded.
    frame: Vec<u8>,
}

fn bytes_of<G: Gpu>(buffer: &G::Buffer) -> Vec<u8> {
    let mut bytes = vec![0u8; buffer.size()];
    buffer.read(0, &mut bytes).unwrap();
    bytes
}

fn words(bytes: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
    bytes.as_chunks::<4>().0.iter().copied()
}

/// The header of the key frame that `params` codes.
fn header<S: Sample>(width: usize, height: usize, params: &IntraFrameParams) -> FrameHeader {
    FrameHeader {
        profile: S::PROFILE,
        quantization: params.quantization,
        ..key_header(width, height, params.tiles, params.quantization.base_q_idx)
    }
}

/// Uploads `source`, codes it on the GPU and reads everything back.
fn code_on_gpu<S: Sample, G: Gpu>(
    gpu: &G,
    coders: &Coders<G>,
    source: &Picture<S>,
    params: &IntraFrameParams,
) -> Coded<S> {
    let (width, height) = (source.width, source.height);
    let gpu_source = GpuPicture::new(gpu, width, height, S::PROFILE).unwrap();
    let out = FrameOutput::new(gpu, width, height, S::PROFILE).unwrap();
    let tiles = 1 << (params.tiles.log2_cols + params.tiles.log2_rows);
    // Any tile fits in the frame's size at 16 bytes a pixel, and its symbols at 40 a pixel.
    let capacity = 4096 + 16 * width * height;
    let room = SymbolRoom::new((40 * width * height).max(1 << 20));
    let entropy_out = EntropyOutput::with_room(gpu, width, height, tiles, capacity, room).unwrap();
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    for (plane, dst) in source.planes.iter().zip(&gpu_source.planes) {
        let bytes: Vec<u8> = plane.iter().flat_map(|s| s.bytes()).collect();
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        gpu.copy(&mut batch, &host, 0, dst, 0, bytes.len()).unwrap();
        keep.push(host);
    }
    coders
        .intra
        .record(gpu, &mut batch, &gpu_source, &out, params)
        .unwrap();
    let header = header::<S>(width, height, params);
    let entropy = EntropyFrame {
        header: &header,
        tx_mode: tx_mode(true),
        blocks: &out,
        prev: None,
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
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

    let mut picture = Picture::new(width, height, S::default());
    for (plane, host) in picture.planes.iter_mut().zip(&recon) {
        *plane = S::read(&bytes_of::<G>(host));
    }
    let compressed = u16::try_from(entropy_out.compressed_length().unwrap()).unwrap();
    let mut frame = vec![0; 1024];
    let len = write_uncompressed_header(&header, compressed, &mut frame).unwrap();
    frame.truncate(len);
    entropy_out
        .read(&mut frame)
        .unwrap()
        .expect("the tiles fit their slots");
    Coded {
        recon: picture,
        levels: std::array::from_fn(|p| {
            words(&bytes_of::<G>(&levels[p]))
                .map(i32::from_le_bytes)
                .collect()
        }),
        nonzero: std::array::from_fn(|p| {
            words(&bytes_of::<G>(&nonzero[p]))
                .map(u32::from_le_bytes)
                .collect()
        }),
        grid: words(&bytes_of::<G>(&grid))
            .zip(words(&bytes_of::<G>(&mvs)))
            .map(|(c, v)| {
                block_info(u32::from_le_bytes(c), u32::from_le_bytes(v), tx_mode(true)).unwrap()
            })
            .collect(),
        frame,
    }
}

/// Decodes one key frame with rusty_vp9 and returns its visible planes.
fn decode<S: Sample>(data: &[u8]) -> [Vec<S>; 3] {
    let mut decoder = rusty_vp9::Vp9Decoder::new();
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
}

const SIZES: [(usize, usize); 8] = [
    (8, 8),
    (17, 9),
    (64, 64),
    (65, 33),
    (130, 70),
    (352, 288),
    (520, 72),
    (1100, 40),
];

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_key_frames_match_the_reference_encoder() {
    let gpu = CudaDevice::open(0).unwrap();
    key_frames_match_the_reference_encoder::<u8, _>(&gpu);
    key_frames_match_the_reference_encoder::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_key_frames_match_the_reference_encoder() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        key_frames_match_the_reference_encoder::<u8, _>(&gpu);
        key_frames_match_the_reference_encoder::<u16, _>(&gpu);
    }
}

fn key_frames_match_the_reference_encoder<S: Sample, G: Gpu>(gpu: &G) {
    let coders = Coders::new(gpu, S::PROFILE);
    let mut rng = Rng::new(0x0069_6e74_7261);
    for (width, height) in SIZES {
        for _ in 0..16 {
            let (min, max) = tile_cols_log2_range(width as u32);
            let tiles = TileLayout {
                log2_cols: min + rng.below(u64::from(max - min) + 1) as u8,
                log2_rows: rng.below(3) as u8,
            };
            let quantization = Quantization {
                // Lossless frames take the Walsh-Hadamard transform, which the GPU does not.
                base_q_idx: 1 + rng.below(255) as u8,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            };
            let source: Picture<S> = synthetic_picture(width, height, &mut rng);
            let params = IntraFrameParams {
                tiles,
                quantization,
            };
            check(gpu, &coders, &source, &params);
        }
    }

    // Black predicted from white on every side, in the finest DC steps there are: the largest level
    // there is, which at 10 bits takes category 6's two more extra bits.
    let mut source = Picture::new(64, 64, S::clip(i64::MAX));
    for (plane, n) in source.planes.iter_mut().zip([64, 32, 32]) {
        for row in n / 2..n {
            plane[row * n + n / 2..(row + 1) * n].fill(S::default());
        }
    }
    let params = IntraFrameParams {
        tiles: TileLayout {
            log2_cols: 0,
            log2_rows: 0,
        },
        quantization: Quantization {
            base_q_idx: 1,
            delta_q_y_dc: -1,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
    };
    let largest = check(gpu, &coders, &source, &params);
    assert_eq!(
        largest > max_level(Profile::Zero),
        S::PROFILE == Profile::Two,
        "a level of {largest}"
    );
}

/// Codes `source` on the GPU as `params` say, and checks it all against the reference and the
/// decoder. Returns the largest magnitude of its levels.
fn check<S: Sample, G: Gpu>(
    gpu: &G,
    coders: &Coders<G>,
    source: &Picture<S>,
    params: &IntraFrameParams,
) -> u32 {
    let (width, height) = (source.width, source.height);
    let gpu_coded = code_on_gpu(gpu, coders, source, params);

    let layout = Layout::new(width, height, params.tiles.log2_cols, tx_mode(true));
    let mut grid = gpu_coded.grid.clone();
    let cpu = encode_key_frame(source, &mut grid, &layout, &params.quantization);
    let what = format!(
        "{:?} {width}x{height} {params:?} on {}",
        S::PROFILE,
        gpu.name()
    );
    assert!(gpu_coded.grid == grid, "{what}: skip flags differ");
    assert!(gpu_coded.levels == cpu.levels, "{what}: levels differ");
    let strides = cpu.recon.strides;
    assert!(
        gpu_coded.nonzero == nonzero_maps(&layout, &grid, &cpu.levels, strides, 0, S::PROFILE),
        "{what}: nonzero maps differ"
    );
    assert!(
        gpu_coded.recon == cpu.recon,
        "{what}: reconstruction differs"
    );

    let levels = [0, 1, 2].map(|p| Levels {
        levels: &gpu_coded.levels[p],
        stride: gpu_coded.recon.strides[p],
    });
    let mut out = vec![0; (1 << 16) + 16 * width * height];
    let len = Frame {
        header: header::<S>(width, height, params),
        tx_mode: tx_mode(true),
        probs: &FrameContext::DEFAULT,
        updates: true,
        blocks: &gpu_coded.grid,
        levels: Some(levels),
        prev_blocks: None,
        prev_segment_ids: None,
    }
    .write(&mut out)
    .unwrap();
    assert!(
        gpu_coded.frame == out[..len],
        "{what}: the frame's bytes differ"
    );
    for (p, plane) in decode::<S>(&gpu_coded.frame).iter().enumerate() {
        assert!(
            gpu_coded.recon.visible(p) == *plane,
            "{what}: decoded plane {p} differs"
        );
    }
    let levels = cpu.levels.iter().flatten();
    levels.map(|l| l.unsigned_abs()).max().unwrap_or(0)
}
