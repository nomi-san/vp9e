//! GPU change detection against vp9e-ref's, at both bit depths: on random pictures whose superblocks
//! each change in one visible sample of one plane, by one level half the time, or not at all, and
//! change everywhere past the visible edges, on unrelated pictures, and on a white one over a black
//! reconstruction, after previous frames whose superblocks each kept one block
//! unskipped, or none, and had been unchanged for random counts of frames, the kernel must find
//! the same unchanged and settled superblocks, count the same unchanged frames, and sum the same
//! absolute luma differences, on every runtime; and, for the unchanged superblocks last coded
//! above a random floor, the same squared errors against a reconstruction, zeros for the others.
//! With them, the motion search in a picture moved from the previous one must give the blocks of
//! settled superblocks, static unless a quantizer choice refines them, the zero vector and search
//! the others as it does without.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::frame::{FrameOutput, cell_words};
use vp9e::motion::{MotionOutput, MotionParams, MotionSearch, SearchDepth};
use vp9e::source::GpuPicture;
use vp9e::statics::{ChangeDetector, SETTLE_FRAMES, StaticMap};
use vp9e_core::block::{BlockSize, TxSize};
use vp9e_core::header::InterpFilter;
use vp9e_core::modes::{BlockInfo, InterMode, Mv, Prediction, RefFrame};
use vp9e_core::rate::Change;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Picture, superblock_changes, superblock_residual_sse, superblock_sads};
use vp9e_ref::inter::translate;
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{Rng, synthetic_picture};

/// Superblocks cut by the right and bottom edges, of odd and even sizes, and single ones.
const SIZES: [(usize, usize); 9] = [
    (8, 8),
    (17, 9),
    (65, 33),
    (1001, 99),
    (130, 70),
    (352, 288),
    (520, 72),
    (1100, 40),
    (136, 264),
];

/// `prev` with changes: each superblock, half the time, gets one visible sample changed, by one level
/// half of those times, in a random plane, half of them in the last visible column or row the
/// superblock has there; and every sample past the visible edges changes.
fn changed<S: Sample>(prev: &Picture<S>, rng: &mut Rng) -> Picture<S> {
    let levels = 1u64 << S::BIT_DEPTH;
    // Another sample than `s`, `by` levels on.
    let moved = |s: S, by: u64| S::clip((s.value() as i64 + by as i64) % levels as i64);
    let mut source = prev.clone();
    let sb_cols = prev.width.div_ceil(64);
    // A position in lo..hi, the last half the time.
    let pick = |lo: usize, hi: usize, rng: &mut Rng| {
        if rng.below(2) == 0 {
            hi - 1
        } else {
            lo + rng.below((hi - lo) as u64) as usize
        }
    };
    for sb in 0..sb_cols * prev.height.div_ceil(64) {
        if rng.below(2) == 0 {
            continue;
        }
        let p = rng.below(3) as usize;
        let span = if p == 0 { 64 } else { 32 };
        let (w, h) = prev.plane_size(p);
        let (x0, y0) = (sb % sb_cols * span, sb / sb_cols * span);
        let x = pick(x0, w.min(x0 + span), rng);
        let y = pick(y0, h.min(y0 + span), rng);
        let at = y * prev.strides[p] + x;
        let by = if rng.below(2) == 0 {
            1
        } else {
            1 + rng.below(levels - 1)
        };
        source.planes[p][at] = moved(source.planes[p][at], by);
    }
    for p in 0..3 {
        let (w, h) = prev.plane_size(p);
        let stride = prev.strides[p];
        for (i, s) in source.planes[p].iter_mut().enumerate() {
            if i % stride >= w || i / stride >= h {
                *s = moved(*s, 1 + rng.below(levels - 1));
            }
        }
    }
    source
}

/// A previous frame's 8x8 blocks, all skipped but, in half the superblocks, one of their blocks
/// inside the frame.
fn prev_grid(width: usize, height: usize, rng: &mut Rng) -> Vec<BlockInfo> {
    let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
    let mut grid = vec![
        BlockInfo {
            size: BlockSize::B8x8,
            skip: true,
            segment_id: 0,
            prediction: Prediction::Inter {
                reference: RefFrame::Last,
                mode: InterMode::Zero,
                mv: Mv::ZERO,
            },
            tx_size: TxSize::Tx8x8,
        };
        mi_rows * mi_cols
    ];
    for sb_row in 0..mi_rows.div_ceil(8) {
        for sb_col in 0..mi_cols.div_ceil(8) {
            if rng.below(2) == 0 {
                let rows = (mi_rows - sb_row * 8).min(8);
                let cols = (mi_cols - sb_col * 8).min(8);
                let r = sb_row * 8 + rng.below(rows as u64) as usize;
                let c = sb_col * 8 + rng.below(cols as u64) as usize;
                grid[r * mi_cols + c].skip = false;
            }
        }
    }
    grid
}

fn words<G: Gpu>(gpu: &G, batch: &mut G::Batch, buffer: &G::Buffer) -> G::Buffer {
    let host = gpu.alloc(buffer.size(), Memory::Host).unwrap();
    gpu.copy(batch, buffer, 0, &host, 0, buffer.size()).unwrap();
    host
}

fn read(host: &impl GpuBuffer) -> Vec<u32> {
    let mut bytes = vec![0u8; host.size()];
    host.read(0, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// The changes the GPU finds in `source` against `prev`, the previous frame's `grid` and the
/// superblocks' counts of unchanged frames `ages`, the counts it updates, the sums of absolute
/// luma differences, the squared errors against `last` as the previous reconstruction of the
/// superblocks last coded (`last_q`) above `floor`, and the vectors its motion search finds in
/// `last` with the static map and without. `again`: found a second time (D279), the map rewound from
/// what a frame's quantizer choice and entropy coding leave in it.
struct Found {
    changes: Vec<Change>,
    ages: Vec<u32>,
    sads: Vec<u32>,
    sse: Vec<[u32; 3]>,
    with: Vec<u32>,
    without: Vec<u32>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "the pictures, the frame before's state, the floor and the attempt"
)]
fn find<S: Sample, G: Gpu>(
    gpu: &G,
    source: &Picture<S>,
    prev: &Picture<S>,
    grid: &[BlockInfo],
    ages: &[u32],
    last: &Picture<S>,
    last_q: &[u32],
    floor: u8,
    again: bool,
) -> Found {
    let (width, height) = (source.width, source.height);
    let detector = ChangeDetector::new(gpu, S::PROFILE).unwrap();
    let search = MotionSearch::new(gpu, S::PROFILE).unwrap();
    let statics = StaticMap::new(gpu, width, height).unwrap();
    let outputs = [0, 1].map(|_| MotionOutput::new(gpu, width, height).unwrap());
    let pictures =
        [source, prev, last].map(|_| GpuPicture::new(gpu, width, height, S::PROFILE).unwrap());
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    for (picture, to) in [source, prev, last].iter().zip(&pictures) {
        for (plane, dst) in picture.planes.iter().zip(&to.planes) {
            let bytes: Vec<u8> = plane.iter().flat_map(|s| s.bytes()).collect();
            let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
            host.write(0, &bytes).unwrap();
            gpu.copy(&mut batch, &host, 0, dst, 0, bytes.len()).unwrap();
            keep.push(host);
        }
    }
    let prev_frame = FrameOutput::new(gpu, width, height, S::PROFILE).unwrap();
    let cells: Vec<u8> = grid
        .iter()
        .flat_map(|b| cell_words(b)[0].to_le_bytes())
        .collect();
    let host = gpu.alloc(cells.len(), Memory::Host).unwrap();
    host.write(0, &cells).unwrap();
    gpu.copy(&mut batch, &host, 0, &prev_frame.grid, 0, cells.len())
        .unwrap();
    keep.push(host);
    let history: Vec<u32> = last_q.iter().map(|q| q.wrapping_mul(0x9e37_79b9)).collect();
    for (words, to) in [
        (ages, &statics.ages),
        (last_q, &statics.last_q),
        (&history, &statics.history),
    ] {
        let bytes: Vec<u8> = words.iter().flat_map(|a| a.to_le_bytes()).collect();
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        gpu.copy(&mut batch, &host, 0, to, 0, bytes.len()).unwrap();
        keep.push(host);
    }
    for (plane, dst) in last.planes.iter().zip(&prev_frame.recon.planes) {
        let bytes: Vec<u8> = plane.iter().flat_map(|s| s.bytes()).collect();
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        gpu.copy(&mut batch, &host, 0, dst, 0, bytes.len()).unwrap();
        keep.push(host);
    }
    let [source_gpu, prev_gpu, last_gpu] = &pictures;
    let detect = |batch: &mut G::Batch| {
        detector
            .record(
                gpu,
                batch,
                source_gpu,
                prev_gpu,
                &prev_frame,
                &statics,
                floor,
            )
            .unwrap();
    };
    detect(&mut batch);
    if again {
        for (from, to) in [
            (&statics.last_q, &statics.saved_q),
            (&statics.history, &statics.saved_history),
        ] {
            gpu.copy(&mut batch, from, 0, to, 0, to.size()).unwrap();
        }
        for written in [&statics.statics, &statics.last_q, &statics.history] {
            gpu.fill(&mut batch, written, 0, written.size(), 5).unwrap();
        }
        for (word, value) in [5, 6, 7].into_iter().enumerate() {
            gpu.fill(&mut batch, &statics.refresh, 4 * word, 4, value)
                .unwrap();
        }
        statics.rewind(gpu, &mut batch).unwrap();
        detect(&mut batch);
    }
    let params = MotionParams {
        filter: InterpFilter::Regular,
        allow_high_precision_mv: true,
        depth: SearchDepth::FULL,
    };
    for (out, map) in outputs.iter().zip([Some(&statics), None]) {
        search
            .record(
                gpu, &mut batch, source_gpu, last_gpu, &params, map, None, out,
            )
            .unwrap();
    }
    let flags = words(gpu, &mut batch, &statics.statics);
    let counted = words(gpu, &mut batch, &statics.ages);
    let sads = words(gpu, &mut batch, &statics.sads);
    let sse = words(gpu, &mut batch, &statics.sse);
    let kept = [&statics.last_q, &statics.history].map(|b| words(gpu, &mut batch, b));
    let refresh = words(gpu, &mut batch, &statics.refresh);
    let with = words(gpu, &mut batch, &outputs[0].vectors);
    let without = words(gpu, &mut batch, &outputs[1].vectors);
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    assert_eq!(
        kept.map(|b| read(&b)),
        [last_q.to_vec(), history],
        "the last quantizers and histories"
    );
    assert!(
        !again || read(&refresh)[0] == 7,
        "where the refresh started"
    );
    Found {
        changes: read(&flags)
            .into_iter()
            .map(|f| match f {
                0 => Change::Changed,
                2 => Change::Unsettled,
                3 => Change::Settled,
                _ => panic!("change detection wrote {f}"),
            })
            .collect(),
        ages: read(&counted),
        sads: read(&sads),
        sse: read(&sse).as_chunks::<3>().0.to_vec(),
        with: read(&with),
        without: read(&without),
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_changes_match_the_reference() {
    let gpu = CudaDevice::open(0).unwrap();
    changes_match_the_reference::<u8, _>(&gpu);
    changes_match_the_reference::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_changes_match_the_reference() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        changes_match_the_reference::<u8, _>(&gpu);
        changes_match_the_reference::<u16, _>(&gpu);
    }
}

fn changes_match_the_reference<S: Sample, G: Gpu>(gpu: &G) {
    let mut rng = Rng::new(0x7374_6174_6963);
    for (width, height) in SIZES {
        for round in 0..11 {
            // The last round: a still white picture, the largest errors against black.
            let white = round == 10;
            let prev: Picture<S> = if white {
                Picture::new(width, height, S::clip(i64::MAX))
            } else {
                synthetic_picture(width, height, &mut rng)
            };
            let source = match round {
                0..8 => changed(&prev, &mut rng),
                10 => prev.clone(),
                _ => synthetic_picture(width, height, &mut rng),
            };
            let grid = prev_grid(width, height, &mut rng);
            // Counts of unchanged frames, half of them one short of the limit or at it.
            let mut ages: Vec<u32> = (0..width.div_ceil(64) * height.div_ceil(64))
                .map(|_| {
                    let limit = u64::from(SETTLE_FRAMES);
                    if rng.below(2) == 0 {
                        (limit - 1 + rng.below(2)) as u32
                    } else {
                        rng.below(limit + 1) as u32
                    }
                })
                .collect();
            // LAST, where most blocks find a vector other than zero.
            let last = if white {
                Picture::new(width, height, S::default())
            } else {
                translate(&prev, Mv { row: 24, col: -40 }, InterpFilter::Regular)
            };
            // Last quantizers about the floor, at it now and then.
            let floor = 40 + rng.below(100) as u8;
            let last_q: Vec<u32> = (0..ages.len())
                .map(|_| match rng.below(4) {
                    0 => u32::from(floor),
                    _ => u32::from(floor) + rng.below(80) as u32 - 40,
                })
                .collect();
            let again = round % 2 == 1;
            let found = find(
                gpu, &source, &prev, &grid, &ages, &last, &last_q, floor, again,
            );
            let expected = superblock_changes(&source, &prev, &grid, &mut ages, SETTLE_FRAMES);
            assert_eq!(
                found.changes,
                expected,
                "{width}x{height} on {}: the changes differ",
                gpu.name()
            );
            assert_eq!(
                found.ages,
                ages,
                "{width}x{height} on {}: the counts of unchanged frames differ",
                gpu.name()
            );
            assert_eq!(
                found.sads,
                superblock_sads(&source, &prev),
                "{width}x{height} on {}: the sums of absolute differences differ",
                gpu.name()
            );
            let sse: Vec<[u32; 3]> = superblock_residual_sse(&source, &last)
                .into_iter()
                .enumerate()
                .map(|(i, sse)| {
                    let priced = expected[i] != Change::Changed && last_q[i] > u32::from(floor);
                    if priced { sse } else { [0; 3] }
                })
                .collect();
            assert_eq!(
                found.sse,
                sse,
                "{width}x{height} on {}: the residual's squared errors differ",
                gpu.name()
            );
            // The search's blocks, 16x16, four to a superblock's side.
            let (blocks_wide, sb_cols) = (width.div_ceil(16), width.div_ceil(64));
            for (block, (&with, &without)) in found.with.iter().zip(&found.without).enumerate() {
                let (bx, by) = (block % blocks_wide, block / blocks_wide);
                let fixed = expected[by / 4 * sb_cols + bx / 4] == Change::Settled;
                assert_eq!(
                    with,
                    if fixed { 0 } else { without },
                    "{width}x{height} on {}: block ({bx}, {by}) of a {} superblock",
                    gpu.name(),
                    if fixed { "static" } else { "coded" }
                );
            }
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_restart_clears_the_counts() {
    restart_clears_the_counts(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_restart_clears_the_counts() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        restart_clears_the_counts(&instance.open(device).unwrap());
    }
}

/// A key frame's restart zeroes every count of unchanged frames, whatever they were, and gives
/// every superblock the key frame's quantizer as its last.
fn restart_clears_the_counts<G: Gpu>(gpu: &G) {
    let (width, height) = (1100, 130);
    let statics = StaticMap::new(gpu, width, height).unwrap();
    let full: Vec<u8> = (0..statics.ages.size() / 4)
        .flat_map(|_| SETTLE_FRAMES.to_le_bytes())
        .collect();
    let host = gpu.alloc(full.len(), Memory::Host).unwrap();
    host.write(0, &full).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.copy(&mut batch, &host, 0, &statics.ages, 0, full.len())
        .unwrap();
    statics.restart(gpu, &mut batch, 173).unwrap();
    let counted = words(gpu, &mut batch, &statics.ages);
    let last = words(gpu, &mut batch, &statics.last_q);
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    assert!(
        read(&counted).iter().all(|&a| a == 0),
        "{}: the counts survive a restart",
        gpu.name()
    );
    assert!(
        read(&last).iter().all(|&q| q == 173),
        "{}: the last quantizers are not the key frame's",
        gpu.name()
    );
}
