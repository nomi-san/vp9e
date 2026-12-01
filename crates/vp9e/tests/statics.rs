//! GPU change detection against vp9e-ref's: on random pictures whose superblocks each change in
//! one visible sample of one plane, or not at all, and change everywhere past the visible edges,
//! the kernel must find the same static superblocks on every runtime. With them, the motion search
//! in a picture moved from the previous one must give the blocks of static superblocks the zero
//! vector and search the others as it does without.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::motion::{MotionOutput, MotionParams, MotionSearch};
use vp9e::source::GpuPicture;
use vp9e::statics::{ChangeDetector, StaticMap};
use vp9e_core::header::InterpFilter;
use vp9e_core::modes::Mv;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Picture, static_superblocks};
use vp9e_ref::inter::translate;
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

/// `prev` with changes: each superblock, half the time, gets one visible sample changed, in a
/// random plane, half of those in the last visible column or row the superblock has there; and
/// every sample past the visible edges changes.
fn changed(prev: &Picture, rng: &mut Rng) -> Picture {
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
        source.planes[p][at] = source.planes[p][at].wrapping_add(1 + rng.below(255) as u8);
    }
    for p in 0..3 {
        let (w, h) = prev.plane_size(p);
        let stride = prev.strides[p];
        for (i, s) in source.planes[p].iter_mut().enumerate() {
            if i % stride >= w || i / stride >= h {
                *s = s.wrapping_add(1 + rng.below(255) as u8);
            }
        }
    }
    source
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

/// The static superblocks the GPU finds in `source` against `prev`, and the vectors its motion
/// search finds in `last` with them and without.
struct Found {
    statics: Vec<bool>,
    with: Vec<u32>,
    without: Vec<u32>,
}

fn find<G: Gpu>(gpu: &G, source: &Picture, prev: &Picture, last: &Picture) -> Found {
    let (width, height) = (source.width, source.height);
    let detector = ChangeDetector::new(gpu).unwrap();
    let search = MotionSearch::new(gpu).unwrap();
    let statics = StaticMap::new(gpu, width, height).unwrap();
    let outputs = [0, 1].map(|_| MotionOutput::new(gpu, width, height).unwrap());
    let pictures = [source, prev, last].map(|_| GpuPicture::new(gpu, width, height).unwrap());
    let mut batch = gpu.batch().unwrap();
    let mut keep = Vec::new();
    for (picture, to) in [source, prev, last].iter().zip(&pictures) {
        for (plane, dst) in picture.planes.iter().zip(&to.planes) {
            let host = gpu.alloc(plane.len(), Memory::Host).unwrap();
            host.write(0, plane).unwrap();
            gpu.copy(&mut batch, &host, 0, dst, 0, plane.len()).unwrap();
            keep.push(host);
        }
    }
    let [source_gpu, prev_gpu, last_gpu] = &pictures;
    detector
        .record(gpu, &mut batch, source_gpu, prev_gpu, &statics)
        .unwrap();
    let params = MotionParams {
        filter: InterpFilter::Regular,
        allow_high_precision_mv: true,
    };
    for (out, map) in outputs.iter().zip([Some(&statics), None]) {
        search
            .record(gpu, &mut batch, source_gpu, last_gpu, &params, map, out)
            .unwrap();
    }
    let flags = words(gpu, &mut batch, &statics.statics);
    let with = words(gpu, &mut batch, &outputs[0].vectors);
    let without = words(gpu, &mut batch, &outputs[1].vectors);
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    Found {
        statics: read(&flags).into_iter().map(|f| f != 0).collect(),
        with: read(&with),
        without: read(&without),
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_static_superblocks_match_the_reference() {
    static_superblocks_match_the_reference(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_static_superblocks_match_the_reference() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        static_superblocks_match_the_reference(&instance.open(device).unwrap());
    }
}

fn static_superblocks_match_the_reference<G: Gpu>(gpu: &G) {
    let mut rng = Rng::new(0x7374_6174_6963);
    for (width, height) in SIZES {
        for _ in 0..8 {
            let prev = synthetic_picture(width, height, &mut rng);
            let source = changed(&prev, &mut rng);
            // LAST, where most blocks find a vector other than zero.
            let last = translate(&prev, Mv { row: 24, col: -40 }, InterpFilter::Regular);
            let found = find(gpu, &source, &prev, &last);
            let expected = static_superblocks(&source, &prev);
            assert_eq!(
                found.statics,
                expected,
                "{width}x{height} on {}: the static superblocks differ",
                gpu.name()
            );
            // The search's blocks, 16x16, four to a superblock's side.
            let (blocks_wide, sb_cols) = (width.div_ceil(16), width.div_ceil(64));
            for (block, (&with, &without)) in found.with.iter().zip(&found.without).enumerate() {
                let (bx, by) = (block % blocks_wide, block / blocks_wide);
                let fixed = expected[by / 4 * sb_cols + bx / 4];
                assert_eq!(
                    with,
                    if fixed { 0 } else { without },
                    "{width}x{height} on {}: block ({bx}, {by}) of a {} superblock",
                    gpu.name(),
                    if fixed { "static" } else { "changed" }
                );
            }
        }
    }
}
