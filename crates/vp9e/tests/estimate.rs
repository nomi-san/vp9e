//! The GPU's measure of a scene change (D270) against the host's,
//! `vp9e::estimate::superblock_histograms`: random pictures, flat, two-level, gradient and noise
//! areas, against a LAST that keeps the left half of them and replaces the right, at 1080p and at
//! random sizes past 200x200; some superblocks unchanged. On a frame in which scene detection finds a change,
//! the superblocks' histograms, none from the unchanged, added into what the frame's histogram
//! held; on any other frame, or with detection off or tracking only, nothing written. At both bit
//! depths.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::estimate::{BINS, SceneEstimate, superblock_histograms};
use vp9e::source::GpuPicture;
use vp9e::statics::StaticMap;
use vp9e_core::rate::{Scene, detect_scene};
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::Picture;
use vp9e_ref::sample::Sample;
use vp9e_ref::streams::{Rng, synthetic_picture};

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_measures_as_the_host_does() {
    let gpu = CudaDevice::open(0).unwrap();
    measures_as_the_host_does::<u8, _>(&gpu);
    measures_as_the_host_does::<u16, _>(&gpu);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_measures_as_the_host_does() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        measures_as_the_host_does::<u8, _>(&gpu);
        measures_as_the_host_does::<u16, _>(&gpu);
    }
}

fn upload<S: Sample, G: Gpu>(gpu: &G, picture: &Picture<S>) -> GpuPicture<G::Buffer> {
    let to = GpuPicture::new(gpu, picture.width, picture.height, S::PROFILE).unwrap();
    for (plane, dst) in picture.planes.iter().zip(&to.planes) {
        let bytes: Vec<u8> = plane.iter().flat_map(|s| s.bytes()).collect();
        let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
        host.write(0, &bytes).unwrap();
        let mut batch = gpu.batch().unwrap();
        gpu.copy(&mut batch, &host, 0, dst, 0, bytes.len()).unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    }
    to
}

fn planes<S>(picture: &Picture<S>) -> [&[S]; 3] {
    [&picture.planes[0], &picture.planes[1], &picture.planes[2]]
}

fn write_words<G: Gpu>(gpu: &G, buffer: &G::Buffer, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let host = gpu.alloc(bytes.len(), Memory::Host).unwrap();
    host.write(0, &bytes).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.copy(&mut batch, &host, 0, buffer, 0, bytes.len())
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
}

fn read_words<G: Gpu>(gpu: &G, buffer: &G::Buffer, words: usize) -> Vec<u32> {
    let host = gpu.alloc(4 * words, Memory::Host).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.copy(&mut batch, buffer, 0, &host, 0, 4 * words)
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let mut bytes = vec![0u8; 4 * words];
    host.read(0, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

fn measures_as_the_host_does<S: Sample + Into<i32>, G: Gpu>(gpu: &G) {
    let estimate = SceneEstimate::new(gpu, S::PROFILE).unwrap();
    let mut rng = Rng::new(0x6573_7469_6d61);
    let (mut measured, mut quiet) = (0, 0);
    for round in 0..14 {
        let (width, height) = match round % 3 {
            0 => (1920, 1080),
            // Large enough that detection samples superblocks off the border.
            _ => (200 + rng.below(700) as usize, 200 + rng.below(500) as usize),
        };
        let source: Picture<S> = synthetic_picture(width, height, &mut rng);
        // LAST: the source's left half, another picture's right.
        let other = synthetic_picture(width, height, &mut rng);
        let mut last = source.clone();
        for p in 0..3 {
            let (w, h) = last.plane_size(p);
            let stride = last.strides[p];
            for y in 0..h {
                let row = y * stride;
                last.planes[p][row + w / 2..row + w]
                    .copy_from_slice(&other.planes[p][row + w / 2..row + w]);
            }
        }
        let (sb_cols, sb_rows) = (width.div_ceil(64), height.div_ceil(64));
        let count = sb_cols * sb_rows;
        let unchanged: Vec<bool> = (0..count).map(|_| rng.below(4) == 0).collect();
        // Sums of a change across the frame against a small average, but now and then a large
        // average, detection off or tracking only.
        let sads: Vec<u32> = (0..count)
            .map(|_| 40_000 + rng.below(100_000) as u32)
            .collect();
        let average = if round % 4 == 3 {
            1 << 20
        } else {
            rng.below(1000) as u32
        };
        let scene = match round % 7 {
            5 => Scene::Off,
            6 => Scene::Track,
            _ => Scene::Detect,
        };
        let map = StaticMap::new(gpu, width, height).unwrap();
        let kinds: Vec<u32> = unchanged.iter().map(|&u| if u { 2 } else { 0 }).collect();
        write_words(gpu, &map.statics, &kinds);
        write_words(gpu, &map.sads, &sads);
        write_words(gpu, &map.scene, &[average]);
        let held: Vec<u32> = (0..BINS).map(|_| rng.below(1000) as u32).collect();
        write_words(gpu, &map.histogram, &held);
        let (gpu_source, gpu_last) = (upload(gpu, &source), upload(gpu, &last));

        let mut batch = gpu.batch().unwrap();
        estimate
            .record(gpu, &mut batch, &gpu_source, &gpu_last, &map, scene)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

        let what = format!("round {round}, {width}x{height} on {}", gpu.name());
        let got = read_words(gpu, &map.histogram, BINS);
        assert_eq!(
            read_words(gpu, &map.scene, 1),
            [average],
            "{what}: the running average, which the pick moves"
        );
        if detect_scene(scene, &sads, sb_cols, average).change {
            let mut expected = held.clone();
            for histogram in superblock_histograms(
                planes(&source),
                planes(&last),
                source.strides,
                (width, height),
                &unchanged,
                S::PROFILE,
            ) {
                for (sum, n) in expected.iter_mut().zip(histogram) {
                    *sum += n;
                }
            }
            assert_eq!(got, expected, "{what}");
            assert!(got != held, "{what}: nothing measured");
            measured += 1;
        } else {
            assert_eq!(got, held, "{what}: written");
            quiet += 1;
        }
    }
    assert!(
        measured > 5 && quiet > 3,
        "{measured} measured, {quiet} quiet"
    );
}
