//! The replacement's kernel on every runtime and device: a frame the gather marked over the cap
//! has its state restored, and so has an inter frame whose coder's status word is set, which the
//! kernel marks as over the cap for the host; any other frame keeps its state and its length
//! word.

#![cfg(windows)]

use vp9e::replace::{FrameReplace, Restore, fill};
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};

const OVER: u32 = 0x8000_0000;

/// Runs the kernel on a frame whose length word is `length`, checking the status word `status`
/// as for an inter frame when given: the length word after it, and whether the state was
/// restored.
fn replace<G: Gpu>(gpu: &G, length: u32, status: Option<u32>) -> (u32, bool) {
    let replacer = FrameReplace::new(gpu).unwrap();
    let state = gpu.alloc(64, Memory::Host).unwrap();
    state.write(0, &[0; 64]).unwrap();
    let restore = Restore::new(gpu, &[fill(&state, 7).unwrap()]).unwrap();
    let word = |value: u32| {
        let buffer = gpu.alloc(4, Memory::Host).unwrap();
        buffer.write(0, &value.to_le_bytes()).unwrap();
        buffer
    };
    let (length_word, status_word) = (word(length), word(status.unwrap_or(0)));
    let mut batch = gpu.batch().unwrap();
    replacer
        .record(
            gpu,
            &mut batch,
            length_word.address(),
            status.map(|_| status_word.address()),
            &restore,
        )
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let mut after = [0; 4];
    length_word.read(0, &mut after).unwrap();
    let mut words = [0; 64];
    state.read(0, &mut words).unwrap();
    let restored = words
        .as_chunks::<4>()
        .0
        .iter()
        .all(|&w| u32::from_le_bytes(w) == 7);
    let untouched = words.iter().all(|&b| b == 0);
    assert!(restored || untouched, "a partial restore");
    (u32::from_le_bytes(after), restored)
}

fn replaces_what_it_should<G: Gpu>(gpu: &G) {
    let what = gpu.name().to_owned();
    // A key frame, which has no status: by its length word alone.
    assert_eq!(replace(gpu, 100, None), (100, false), "{what}");
    assert_eq!(replace(gpu, OVER | 100, None), (OVER | 100, true), "{what}");
    // An inter frame: marked and restored when its status is set, whatever the bit.
    assert_eq!(replace(gpu, 100, Some(0)), (100, false), "{what}");
    for status in [1, 2, 4, 8, 15] {
        assert_eq!(
            replace(gpu, 100, Some(status)),
            (OVER | 100, true),
            "{what}"
        );
    }
    assert_eq!(
        replace(gpu, OVER | 100, Some(1)),
        (OVER | 100, true),
        "{what}"
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_replaces_frames_over_the_cap_and_frames_whose_status_is_set() {
    replaces_what_it_should(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_replaces_frames_over_the_cap_and_frames_whose_status_is_set() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        replaces_what_it_should(&instance.open(device).unwrap());
    }
}
