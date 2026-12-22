//! GPU motion search on pictures moved by known vectors: every block clear of the frame's edges
//! must find its vector exactly, beyond the search's reach where the previous frame's blocks moved
//! near it or where a pane jumps straight up, down or across, and every runtime must find the same
//! vectors. A fast preset's shallower search finds what lies in its reach, at its precision.

#![cfg(windows)]

use vp9e::frame::{FrameOutput, cell_words};
use vp9e::motion::{MotionOutput, MotionParams, MotionSearch, SearchDepth};
use vp9e::source::GpuPicture;
use vp9e_core::block::{BlockSize, TxSize};
use vp9e_core::header::{InterpFilter, Profile};
use vp9e_core::modes::{BlockInfo, InterMode, IntraMode, Mv, Prediction, RefFrame};
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::Picture;
use vp9e_ref::inter::translate;
use vp9e_ref::streams::{Rng, synthetic_picture, textured_picture};

/// Uploads `source` and `last`, and with `prev` the previous frame's blocks, one per 8x8 cell in
/// raster order; searches every 16x16 block of `source` in `last`, and reads the vectors back.
fn search<G: Gpu>(
    gpu: &G,
    searcher: &MotionSearch<G::Kernel, G::Buffer>,
    source: &Picture,
    last: &Picture,
    params: &MotionParams,
    prev: Option<&[BlockInfo]>,
) -> Vec<Mv> {
    let (width, height) = (source.width, source.height);
    let out = MotionOutput::new(gpu, width, height).unwrap();
    let pictures =
        [source, last].map(|_| GpuPicture::new(gpu, width, height, Profile::Zero).unwrap());
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    for (picture, to) in [source, last].iter().zip(&pictures) {
        for (plane, dst) in picture.planes.iter().zip(&to.planes) {
            let host = gpu.alloc(plane.len(), Memory::Host).unwrap();
            host.write(0, plane).unwrap();
            gpu.copy(&mut batch, &host, 0, dst, 0, plane.len()).unwrap();
            keep.push(host);
        }
    }
    let mut prev_frame = None;
    if let Some(blocks) = prev {
        let frame = FrameOutput::new(gpu, width, height, Profile::Zero).unwrap();
        let words: Vec<[u32; 2]> = blocks.iter().map(cell_words).collect();
        for (i, to) in [&frame.grid, &frame.mvs].into_iter().enumerate() {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w[i].to_le_bytes()).collect();
            let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
            host.write(0, &bytes).unwrap();
            gpu.copy(&mut batch, &host, 0, to, 0, bytes.len()).unwrap();
            keep.push(host);
        }
        prev_frame = Some(frame);
    }
    searcher
        .record(
            gpu,
            &mut batch,
            &pictures[0],
            &pictures[1],
            params,
            None,
            prev_frame.as_ref(),
            &out,
        )
        .unwrap();
    let host = gpu.alloc(out.vectors.size(), Memory::Host).unwrap();
    gpu.copy(&mut batch, &out.vectors, 0, &host, 0, out.vectors.size())
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let mut bytes = vec![0u8; host.size()];
    host.read(0, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[r0, r1, c0, c1]| Mv {
            row: i16::from_le_bytes([r0, r1]),
            col: i16::from_le_bytes([c0, c1]),
        })
        .collect()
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

/// Whole samples, fractions, eighths, and long vectors near the search's reach of +-64 samples.
const VECTORS: [Mv; 6] = [
    Mv { row: 0, col: 0 },
    Mv { row: 24, col: -40 },
    Mv { row: 20, col: -10 },
    Mv { row: 7, col: -3 },
    Mv {
        row: -320,
        col: 480,
    },
    Mv {
        row: 500,
        col: -500,
    },
];

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_known_vectors_are_found() {
    known_vectors_are_found(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_known_vectors_are_found() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        known_vectors_are_found(&instance.open(device).unwrap());
    }
}

fn known_vectors_are_found<G: Gpu>(gpu: &G) {
    let searcher = MotionSearch::new(gpu).unwrap();
    let mut rng = Rng::new(0x6d6f_7469_6f6e);
    let (width, height) = (352, 288);
    let last = textured_picture(width, height, &mut rng);
    for filter in [InterpFilter::Regular, InterpFilter::Sharp] {
        for mv in VECTORS {
            let source = translate(&last, mv, filter);
            let params = MotionParams {
                filter,
                allow_high_precision_mv: true,
                depth: SearchDepth::FULL,
            };
            let found = search(gpu, &searcher, &source, &last, &params, None);
            let mut checked = 0;
            for (i, &got) in found.iter().enumerate() {
                let (bx, by) = (i % width.div_ceil(16), i / width.div_ceil(16));
                if clear_of_the_edges(bx, by, mv, width, height) {
                    checked += 1;
                    assert_eq!(
                        got,
                        mv,
                        "block ({bx}, {by}) with {filter:?} on {}",
                        gpu.name()
                    );
                }
            }
            assert!(checked > 100, "{mv:?}: {checked} blocks checked");
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_screen_like_blocks_keep_whole_vectors() {
    screen_like_blocks_keep_whole_vectors(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_screen_like_blocks_keep_whole_vectors() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        screen_like_blocks_keep_whole_vectors(&instance.open(device).unwrap());
    }
}

/// Text-like luma, each 2x2 square dark or light, moved by a fraction of a sample: every block,
/// those whose last row of 8x8 cells lies past the frame's bottom included, holds two values, so
/// it keeps a whole vector, within a sample of the motion where clear of the edges.
fn screen_like_blocks_keep_whole_vectors<G: Gpu>(gpu: &G) {
    let searcher = MotionSearch::new(gpu).unwrap();
    let mut rng = Rng::new(0x7465_7874);
    let (width, height) = (352, 280);
    let mut source = Picture::new(width, height, 128);
    let stride = source.strides[0];
    let squares: Vec<bool> = (0..(width / 2) * (height / 2))
        .map(|_| rng.below(2) == 0)
        .collect();
    for y in 0..height {
        for x in 0..width {
            source.planes[0][y * stride + x] = if squares[(y / 2) * (width / 2) + x / 2] {
                30
            } else {
                220
            };
        }
    }
    source.extend_edges();
    let mv = Mv { row: 7, col: -3 };
    let last = translate(
        &source,
        Mv {
            row: -mv.row,
            col: -mv.col,
        },
        InterpFilter::Regular,
    );
    let params = MotionParams {
        filter: InterpFilter::Regular,
        allow_high_precision_mv: true,
        depth: SearchDepth::FULL,
    };
    let found = search(gpu, &searcher, &source, &last, &params, None);
    let mut checked = 0;
    for (i, &got) in found.iter().enumerate() {
        let (bx, by) = (i % width.div_ceil(16), i / width.div_ceil(16));
        let what = format!("block ({bx}, {by}) on {}: {got:?}", gpu.name());
        assert!(got.row % 8 == 0 && got.col % 8 == 0, "{what}");
        if clear_of_the_edges(bx, by, mv, width, height) {
            checked += 1;
            assert!(
                (got.row - mv.row).abs() < 8 && (got.col - mv.col).abs() < 8,
                "{what}"
            );
        }
    }
    assert!(checked > 100, "{checked} blocks checked");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_motion_beyond_the_reach_follows_the_previous_frame() {
    motion_beyond_the_reach_follows_the_previous_frame(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_motion_beyond_the_reach_follows_the_previous_frame() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        motion_beyond_the_reach_follows_the_previous_frame(&instance.open(device).unwrap());
    }
}

/// A textured picture moved 100 samples across and 60 up, beyond the search's reach of +-64
/// samples around zero and off the straight moves a superblock's jump takes: every block clear of
/// the edges finds the vector where the previous frame's blocks moved near it (7 and 5 samples
/// off), and none without them, or with a fast preset's search, which leaves the windows out.
fn motion_beyond_the_reach_follows_the_previous_frame<G: Gpu>(gpu: &G) {
    let searcher = MotionSearch::new(gpu).unwrap();
    let mut rng = Rng::new(0x0066_6172);
    let (width, height) = (352, 288);
    let last = textured_picture(width, height, &mut rng);
    let mv = Mv {
        row: -480,
        col: 800,
    };
    let source = translate(&last, mv, InterpFilter::Regular);
    let near = BlockInfo {
        size: BlockSize::B8x8,
        skip: false,
        segment_id: 0,
        prediction: Prediction::Inter {
            reference: RefFrame::Last,
            mode: InterMode::New,
            mv: Mv {
                row: mv.row + 40,
                col: mv.col - 56,
            },
        },
        tx_size: TxSize::Tx8x8,
    };
    let prev = vec![near; width.div_ceil(8) * height.div_ceil(8)];
    let params = MotionParams {
        filter: InterpFilter::Regular,
        allow_high_precision_mv: true,
        depth: SearchDepth::FULL,
    };
    let with = search(gpu, &searcher, &source, &last, &params, Some(&prev));
    let without = search(gpu, &searcher, &source, &last, &params, None);
    let shallow = MotionParams {
        depth: SearchDepth {
            windows: false,
            ..SearchDepth::FULL
        },
        ..params
    };
    let windowless = search(gpu, &searcher, &source, &last, &shallow, Some(&prev));
    let mut checked = 0;
    for (i, ((&found, &alone), &fast)) in with.iter().zip(&without).zip(&windowless).enumerate() {
        let (bx, by) = (i % width.div_ceil(16), i / width.div_ceil(16));
        let what = format!("block ({bx}, {by}) on {}", gpu.name());
        assert_ne!(alone, mv, "{what} without the previous frame");
        assert_ne!(fast, mv, "{what} without the windows");
        if clear_of_the_edges(bx, by, mv, width, height) {
            checked += 1;
            assert_eq!(found, mv, "{what}");
        }
    }
    assert!(checked > 100, "{checked} blocks checked");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_a_pane_jump_is_found_in_its_frame() {
    a_pane_jump_is_found_in_its_frame(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_a_pane_jump_is_found_in_its_frame() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        a_pane_jump_is_found_in_its_frame(&instance.open(device).unwrap());
    }
}

/// A textured picture whose pane, four superblocks across and two down, shows LAST's content from
/// 100 samples higher, the rest unchanged: with no previous frame, every block of the pane a block
/// in from its edges finds the jump, beyond the search's reach around zero, and none does with the
/// windows left out. (Blocks on the edges search at a quarter of the size with a window reaching
/// past the pane.)
fn a_pane_jump_is_found_in_its_frame<G: Gpu>(gpu: &G) {
    let searcher = MotionSearch::new(gpu).unwrap();
    let mut rng = Rng::new(0x6a75_6d70);
    let (width, height) = (352, 288);
    let last = textured_picture(width, height, &mut rng);
    let mut source = last.clone();
    let stride = source.strides[0];
    let (left, right, top, bottom) = (64, 320, 128, 256);
    for y in top..bottom {
        for x in left..right {
            source.planes[0][y * stride + x] = last.planes[0][(y - 100) * stride + x];
        }
    }
    let mv = Mv { row: -800, col: 0 };
    let params = MotionParams {
        filter: InterpFilter::Regular,
        allow_high_precision_mv: true,
        depth: SearchDepth::FULL,
    };
    let found = search(gpu, &searcher, &source, &last, &params, None);
    let shallow = MotionParams {
        depth: SearchDepth {
            windows: false,
            ..SearchDepth::FULL
        },
        ..params
    };
    let windowless = search(gpu, &searcher, &source, &last, &shallow, None);
    let mut checked = 0;
    for (i, (&got, &fast)) in found.iter().zip(&windowless).enumerate() {
        let (bx, by) = (i % width.div_ceil(16), i / width.div_ceil(16));
        assert_ne!(
            fast,
            mv,
            "block ({bx}, {by}) on {} without the windows",
            gpu.name()
        );
        if (left + 16..right - 16).contains(&(bx * 16))
            && (top + 16..bottom - 16).contains(&(by * 16))
        {
            checked += 1;
            assert_eq!(got, mv, "block ({bx}, {by}) on {}", gpu.name());
        }
    }
    assert_eq!(checked, 14 * 6);
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_shallow_searches_find_what_they_reach() {
    shallow_searches_find_what_they_reach(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_shallow_searches_find_what_they_reach() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        shallow_searches_find_what_they_reach(&instance.open(device).unwrap());
    }
}

/// The fast presets' searches (D292), on the known vectors: one of whole samples within +-32, one
/// of half samples, both without the half-size refinement or the windows, and one without the
/// half-size refinement alone. No vector is finer than the search refines; every vector within
/// its reach is found exactly where the search's precision holds it, else within that precision;
/// and none beyond its reach is found.
fn shallow_searches_find_what_they_reach<G: Gpu>(gpu: &G) {
    let searcher = MotionSearch::new(gpu).unwrap();
    let mut rng = Rng::new(0x7368_616c);
    let (width, height) = (352, 288);
    let last = textured_picture(width, height, &mut rng);
    let fast = SearchDepth {
        half_size: false,
        ..SearchDepth::FULL
    };
    // Each search, its finest step and its reach, in eighths of a sample.
    let searches = [
        (
            SearchDepth {
                reach: 8,
                finest: 8,
                windows: false,
                ..fast
            },
            8,
            32 * 8,
        ),
        (
            SearchDepth {
                finest: 4,
                windows: false,
                ..fast
            },
            4,
            64 * 8,
        ),
        (fast, 1, 64 * 8),
    ];
    for (depth, step, reach) in searches {
        let params = MotionParams {
            filter: InterpFilter::Regular,
            allow_high_precision_mv: true,
            depth,
        };
        for mv in VECTORS {
            let source = translate(&last, mv, InterpFilter::Regular);
            let found = search(gpu, &searcher, &source, &last, &params, None);
            let within = mv.row.abs().max(mv.col.abs()) <= reach;
            let exact = mv.row % step == 0 && mv.col % step == 0;
            let mut checked = 0;
            for (i, &got) in found.iter().enumerate() {
                let (bx, by) = (i % width.div_ceil(16), i / width.div_ceil(16));
                let what = format!("block ({bx}, {by}), {mv:?}, {depth:?} on {}", gpu.name());
                assert!(
                    got.row % step == 0 && got.col % step == 0,
                    "{what}: {got:?}"
                );
                if !clear_of_the_edges(bx, by, mv, width, height) {
                    continue;
                }
                checked += 1;
                if !within {
                    assert_ne!(got, mv, "{what}");
                } else if exact {
                    assert_eq!(got, mv, "{what}");
                } else {
                    let near = |a: i16, b: i16| (a - b).abs() < step;
                    assert!(
                        near(got.row, mv.row) && near(got.col, mv.col),
                        "{what}: {got:?}"
                    );
                }
            }
            assert!(checked > 100, "{mv:?}, {depth:?}: {checked} blocks checked");
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and Vulkan"]
fn every_runtime_finds_the_same_vectors() {
    let mut rng = Rng::new(0x7361_6d65);
    let (width, height) = (640, 360);
    // Gradients, two-level patterns and noise, which leave many blocks with ties.
    let last = synthetic_picture(width, height, &mut rng);
    let source = translate(
        &synthetic_picture(width, height, &mut rng),
        Mv { row: 13, col: -21 },
        InterpFilter::Smooth,
    );
    let params = MotionParams {
        filter: InterpFilter::Smooth,
        allow_high_precision_mv: true,
        depth: SearchDepth::FULL,
    };
    // The previous frame's blocks: intra, or moved anywhere within 200 samples.
    let prev: Vec<BlockInfo> = (0..width.div_ceil(8) * height.div_ceil(8))
        .map(|_| {
            let [row, col] = [0; 2].map(|_| i16::try_from(rng.below(3201)).unwrap() - 1600);
            let prediction = match rng.below(3) {
                0 => Prediction::Intra {
                    y: IntraMode::Dc,
                    uv: IntraMode::Dc,
                },
                _ => Prediction::Inter {
                    reference: RefFrame::Last,
                    mode: InterMode::New,
                    mv: Mv { row, col },
                },
            };
            BlockInfo {
                size: BlockSize::B8x8,
                skip: false,
                segment_id: 0,
                prediction,
                tx_size: TxSize::Tx8x8,
            }
        })
        .collect();
    let cuda = CudaDevice::open(0).unwrap();
    let expected = search(
        &cuda,
        &MotionSearch::new(&cuda).unwrap(),
        &source,
        &last,
        &params,
        Some(&prev),
    );
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        let found = search(
            &gpu,
            &MotionSearch::new(&gpu).unwrap(),
            &source,
            &last,
            &params,
            Some(&prev),
        );
        assert!(found == expected, "{} differs from CUDA", gpu.name());
    }
}
