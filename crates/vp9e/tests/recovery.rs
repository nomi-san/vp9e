//! What a session keeps of a frame for recovery, on every runtime and device: everything the next
//! frame reads of it comes back, each buffer from its own copy, after later frames have written
//! over all of it and another frame has been kept beside it.

#![cfg(windows)]

use vp9e::frame::FrameOutput;
use vp9e::recovery::Kept;
use vp9e::source::GpuPicture;
use vp9e::statics::StaticMap;
use vp9e_core::header::Profile;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};

fn a_kept_frame_comes_back<G: Gpu>(gpu: &G, profile: Profile) {
    let (width, height) = (200, 130);
    let source = GpuPicture::new(gpu, width, height, profile).unwrap();
    let out = FrameOutput::new(gpu, width, height, profile).unwrap();
    let statics = StaticMap::new(gpu, width, height).unwrap();
    let kept = [(); 2].map(|()| Kept::new(gpu, width, height, profile).unwrap());
    let [y, u, v] = &source.planes;
    let [recon_y, recon_u, recon_v] = &out.recon.planes;
    let state = [
        y,
        u,
        v,
        recon_y,
        recon_u,
        recon_v,
        &out.grid,
        &out.mvs,
        &statics.ages,
        &statics.last_q,
        &statics.history,
    ];
    let hosts = state.map(|buffer| gpu.alloc(buffer.size(), Memory::Host).unwrap());
    // A frame's state: each buffer filled with a word of its own.
    let frame = |batch: &mut G::Batch, first: u32| {
        for (buffer, word) in state.iter().zip(first..) {
            gpu.fill(batch, buffer, 0, buffer.size(), word).unwrap();
        }
    };
    let mut batch = gpu.batch().unwrap();
    for (kept, first) in kept.iter().zip([100, 200]) {
        frame(&mut batch, first);
        kept.keep(gpu, &mut batch, &source, &out, &statics).unwrap();
    }
    frame(&mut batch, 300);
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    for (kept, first) in kept.iter().zip([100, 200]) {
        let mut batch = gpu.batch().unwrap();
        kept.restore(gpu, &mut batch, &source, &out, &statics)
            .unwrap();
        for (buffer, host) in state.iter().zip(&hosts) {
            gpu.copy(&mut batch, buffer, 0, host, 0, buffer.size())
                .unwrap();
        }
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        for (at, (host, word)) in hosts.iter().zip(first..).enumerate() {
            let mut bytes = vec![0; host.size()];
            host.read(0, &mut bytes).unwrap();
            let words = bytes.as_chunks::<4>().0;
            assert!(
                words.iter().all(|&w| u32::from_le_bytes(w) == word),
                "{}: buffer {at} of the frame at {first} in {profile:?}",
                gpu.name()
            );
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_a_kept_frame_comes_back() {
    let gpu = CudaDevice::open(0).unwrap();
    a_kept_frame_comes_back(&gpu, Profile::Zero);
    a_kept_frame_comes_back(&gpu, Profile::Two);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_a_kept_frame_comes_back() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        a_kept_frame_comes_back(&gpu, Profile::Zero);
        a_kept_frame_comes_back(&gpu, Profile::Two);
    }
}
