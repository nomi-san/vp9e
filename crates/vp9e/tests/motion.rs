//! GPU motion search on pictures moved by known vectors: every block clear of the frame's edges
//! must find its vector exactly, and every runtime must find the same vectors.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use vp9e::motion::{MotionOutput, MotionParams, MotionSearch};
use vp9e::source::GpuPicture;
use vp9e_core::header::InterpFilter;
use vp9e_core::modes::Mv;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::Picture;
use vp9e_ref::inter::translate;
use vp9e_ref::streams::{Rng, synthetic_picture};

/// Random texture at every scale, as real content has and a pyramid search needs: random values
/// on grids 16, 4 and 1 samples apart, the coarser two interpolated bilinearly, summed. Every block
/// matches in one place only, at every level of the pyramid.
fn noise(width: usize, height: usize, rng: &mut Rng) -> Picture {
    let mut picture = Picture::new(width, height, 0);
    let mut grid = |spacing: usize, amplitude: f64| -> Vec<f64> {
        let (gw, gh) = (width / spacing + 2, height / spacing + 2);
        let values: Vec<f64> = (0..gw * gh)
            .map(|_| (rng.below(1 << 16) as f64 / 65536.0 - 0.5) * amplitude)
            .collect();
        let mut out = vec![0.0; width * height];
        for y in 0..height {
            for x in 0..width {
                let (fx, fy) = (x as f64 / spacing as f64, y as f64 / spacing as f64);
                let (x0, y0) = (fx as usize, fy as usize);
                let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
                let v = |i: usize, j: usize| values[j * gw + i];
                out[y * width + x] = (v(x0, y0) * (1.0 - ax) + v(x0 + 1, y0) * ax) * (1.0 - ay)
                    + (v(x0, y0 + 1) * (1.0 - ax) + v(x0 + 1, y0 + 1) * ax) * ay;
            }
        }
        out
    };
    let layers = [grid(16, 200.0), grid(4, 90.0), grid(1, 40.0)];
    for p in 0..3 {
        let (w, h) = picture.plane_size(p);
        for y in 0..h {
            for x in 0..w {
                let value: f64 = 128.0 + layers.iter().map(|l| l[y * width + x]).sum::<f64>();
                picture.planes[p][y * picture.strides[p] + x] = value.clamp(0.0, 255.0) as u8;
            }
        }
    }
    picture.extend_edges();
    picture
}

/// Uploads `source` and `last`, searches every 16x16 block of `source` in `last`, and reads the
/// vectors back.
fn search<G: Gpu>(
    gpu: &G,
    searcher: &MotionSearch<G::Kernel, G::Buffer>,
    source: &Picture,
    last: &Picture,
    params: &MotionParams,
) -> Vec<Mv> {
    let (width, height) = (source.width, source.height);
    let out = MotionOutput::new(gpu, width, height).unwrap();
    let pictures = [source, last].map(|_| GpuPicture::new(gpu, width, height).unwrap());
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
    searcher
        .record(gpu, &mut batch, &pictures[0], &pictures[1], params, &out)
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
    let last = noise(width, height, &mut rng);
    for filter in [InterpFilter::Regular, InterpFilter::Sharp] {
        for mv in VECTORS {
            let source = translate(&last, mv, filter);
            let params = MotionParams {
                filter,
                allow_high_precision_mv: true,
            };
            let found = search(gpu, &searcher, &source, &last, &params);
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
    };
    let cuda = CudaDevice::open(0).unwrap();
    let expected = search(
        &cuda,
        &MotionSearch::new(&cuda).unwrap(),
        &source,
        &last,
        &params,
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
        );
        assert!(found == expected, "{} differs from CUDA", gpu.name());
    }
}
