//! The GPU's loop filter against vp9e-ref's: on random pictures and random grids of blocks of
//! every shape, intra and inter, skipped or not, in random segments with levels of their own, in
//! every transform mode, with random levels, sharpness and adjustments, both must filter every
//! sample alike, on every runtime. Some superblocks filter nothing, as static ones do, beside
//! superblocks that filter into them.

#![cfg(windows)]

use vp9e::frame::{FrameOutput, cell_words};
use vp9e::loopfilter::{FilterParams, FrameFilter};
use vp9e_core::header::{LoopFilter, SegmentData, SegmentFeatures};
use vp9e_core::loopfilter::{Deltas, levels};
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame};
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Layout, Picture, blocks_in_order};
use vp9e_ref::loopfilter::loop_filter;
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{
    Rng, STREAM_TX_MODES, random_inter_grid, random_loop_filter, synthetic_picture,
};

/// Small and odd sizes, with right and bottom edges inside superblocks and across chroma's last
/// column and row, and wide frames of many superblocks.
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

/// `picture` filtered on the GPU, by `grid`'s blocks.
fn filter_on_gpu<S: Sample, G: Gpu>(
    gpu: &G,
    filter: &FrameFilter<G::Kernel>,
    picture: &Picture<S>,
    grid: &[BlockInfo],
    params: &FilterParams,
) -> Picture<S> {
    let out = FrameOutput::new(gpu, picture.width, picture.height, S::PROFILE).unwrap();
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    let cells: Vec<u8> = grid
        .iter()
        .flat_map(|b| cell_words(b)[0].to_le_bytes())
        .collect();
    let planes = picture
        .planes
        .iter()
        .map(|plane| plane.iter().flat_map(|s| s.bytes()).collect::<Vec<u8>>());
    for (data, dst) in planes.zip(&out.recon.planes).chain([(cells, &out.grid)]) {
        let host = gpu.alloc(data.len(), Memory::Host).unwrap();
        host.write(0, &data).unwrap();
        gpu.copy(&mut batch, &host, 0, dst, 0, data.len()).unwrap();
        keep.push(host);
    }
    filter.record(gpu, &mut batch, &out, params).unwrap();
    let back: Vec<_> = out
        .recon
        .planes
        .iter()
        .map(|plane| {
            let host = gpu.alloc(plane.size(), Memory::Host).unwrap();
            gpu.copy(&mut batch, plane, 0, &host, 0, plane.size())
                .unwrap();
            host
        })
        .collect();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let mut filtered = Picture::new(picture.width, picture.height, S::default());
    for (plane, host) in filtered.planes.iter_mut().zip(&back) {
        let mut bytes = vec![0; host.size()];
        host.read(0, &mut bytes).unwrap();
        *plane = S::read(&bytes);
    }
    filtered
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_filters_as_the_reference() {
    let gpu = CudaDevice::open(0).unwrap();
    filters_as_the_reference::<u8, _>(&gpu);
    filters_as_the_reference::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_filters_as_the_reference() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        filters_as_the_reference::<u8, _>(&gpu);
        filters_as_the_reference::<u16, _>(&gpu);
    }
}

fn filters_as_the_reference<S: Sample, G: Gpu>(gpu: &G) {
    let filter = FrameFilter::new(gpu, S::PROFILE).unwrap();
    let mut rng = Rng::new(0x6c6f_6f70);
    // Frames whose static superblocks filter nothing while others filter.
    let mut beside = 0;
    for (width, height) in SIZES {
        for tx_mode in STREAM_TX_MODES {
            let layout = Layout::new(width, height, 0, tx_mode);
            let picture: Picture<S> = synthetic_picture(width, height, &mut rng);
            let mut grid = random_inter_grid(&layout, &mut rng);
            // A third of the blocks skipped, in random segments, every cell of a block alike; a
            // skipped inter block in the size its mode implies.
            for at in blocks_in_order(&grid, &layout) {
                let first = at.mi_row * layout.mi_cols + at.mi_col;
                let mut block = grid[first];
                block.skip = rng.below(3) == 0;
                block.segment_id = u8::try_from(rng.below(8)).unwrap();
                if block.skip && block.reference() != RefFrame::Intra {
                    block.tx_size = tx_mode.tx_size(block.size);
                }
                let (w, h) = block.size.mi_dimensions();
                for r in at.mi_row..(at.mi_row + h as usize).min(layout.mi_rows) {
                    for c in at.mi_col..(at.mi_col + w as usize).min(layout.mi_cols) {
                        grid[r * layout.mi_cols + c] = block;
                    }
                }
            }
            // A third of the superblocks inside the frame are static ones: every block skipped,
            // ZEROMV from LAST, in segment 7, whose level is 0 before the adjustments.
            let mut statics = 0;
            for sb_row in 0..layout.mi_rows / 8 {
                for sb_col in 0..layout.mi_cols / 8 {
                    if rng.below(3) != 0 {
                        continue;
                    }
                    statics += 1;
                    for r in sb_row * 8..sb_row * 8 + 8 {
                        for c in sb_col * 8..sb_col * 8 + 8 {
                            let cell = &mut grid[r * layout.mi_cols + c];
                            cell.skip = true;
                            cell.segment_id = 7;
                            cell.prediction = Prediction::Inter {
                                reference: RefFrame::Last,
                                mode: InterMode::Zero,
                                mv: Mv::ZERO,
                            };
                            cell.tx_size = tx_mode.tx_size(cell.size);
                        }
                    }
                }
            }
            // Every sharpness, each with a random level, adjustments and segment levels.
            for sharpness in 0..8 {
                let lf = LoopFilter {
                    sharpness,
                    ..random_loop_filter(&mut rng, 100)
                };
                let mut deltas = Deltas::DEFAULT;
                deltas.update(&lf);
                let absolute = rng.below(2) == 0;
                let segments = SegmentData {
                    absolute,
                    features: std::array::from_fn(|segment| SegmentFeatures {
                        alt_lf: match rng.below(3) {
                            _ if segment == 7 => Some(if absolute { 0 } else { -63 }),
                            0 => None,
                            _ if absolute => Some(rng.pick(&[0, 9, 40, 63])),
                            _ => Some(rng.pick(&[-63, -9, -1, 0, 2, 20])),
                        },
                        ..SegmentFeatures::default()
                    }),
                };
                let levels = levels(&lf, &deltas, Some(&segments));
                if statics > 0
                    && levels[7][1][0] == 0
                    && levels.iter().flatten().flatten().any(|&l| l > 0)
                {
                    beside += 1;
                }
                let mut expected = picture.clone();
                loop_filter(&mut expected, &grid, &layout, &levels, lf.sharpness);
                let params = FilterParams {
                    levels,
                    sharpness,
                    tx_mode,
                };
                let got = filter_on_gpu(gpu, &filter, &picture, &grid, &params);
                for p in 0..3 {
                    let stride = got.strides[p];
                    let first = got.planes[p]
                        .iter()
                        .zip(&expected.planes[p])
                        .position(|(a, b)| a != b);
                    assert!(
                        first.is_none(),
                        "{:?} {width}x{height} {tx_mode:?} {lf:?} on {}: plane {p} differs first at \
                         {:?}",
                        S::PROFILE,
                        gpu.name(),
                        first.map(|i| (i % stride, i / stride)),
                    );
                }
            }
        }
    }
    assert!(
        beside >= 50,
        "only {beside} frames had static superblocks filtering nothing"
    );
}
