//! The M0 gate: the smoke kernel, compiled once from Slang, gives the CPU reference's output on
//! CUDA and on every Vulkan device, so both runtimes agree bit for bit.

#![cfg(windows)]

use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_kernels::smoke;

/// Not a multiple of the group size, so the kernel's bounds check runs.
const COUNT: u32 = 4099;
const SEED: u32 = 0x9e37_79b9;

fn input() -> Vec<u32> {
    (0..COUNT)
        .map(|i| i.wrapping_mul(2_654_435_761) ^ 0x5bd1_e995)
        .collect()
}

/// `kernels/smoke.slang`, on the CPU.
#[expect(
    clippy::cast_possible_truncation,
    reason = "folding 64 bits into 32 is the point"
)]
fn reference(input: &[u32]) -> Vec<u32> {
    (0u32..)
        .zip(input)
        .map(|(index, &value)| {
            let mut x = (u64::from(value) << 32) | u64::from(index ^ SEED);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            (x as u32) ^ ((x >> 32) as u32)
        })
        .collect()
}

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn from_bytes(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| u32::from_le_bytes(word))
        .collect()
}

fn groups() -> u32 {
    COUNT.div_ceil(smoke::KERNEL.group_size)
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_matches_the_reference() {
    let input = input();
    let device = CudaDevice::open(0).unwrap();
    let buffer = device.alloc(input.len() * 4).unwrap();
    buffer.upload(&to_bytes(&input)).unwrap();
    let kernel = device.load(&smoke::KERNEL).unwrap();
    let params = smoke::Params {
        data: buffer.address(),
        count: COUNT,
        seed: SEED,
    };
    device.dispatch(&kernel, groups(), &params).unwrap();
    device.synchronize().unwrap();
    let mut output = vec![0u8; input.len() * 4];
    buffer.download(&mut output).unwrap();
    assert_eq!(
        from_bytes(&output),
        reference(&input),
        "CUDA on {}",
        device.name()
    );
    eprintln!("cuda: {} matches", device.name());
}

#[test]
#[ignore = "needs a GPU"]
fn every_vulkan_device_matches_the_reference() {
    let input = input();
    let expected = reference(&input);
    let instance = VulkanInstance::new().unwrap();
    let physical = instance.physical_devices().unwrap();
    assert!(!physical.is_empty());
    for device in physical {
        let device = instance.open(device).unwrap();
        let buffer = device.alloc_host_visible(input.len() as u64 * 4).unwrap();
        buffer.upload(&to_bytes(&input)).unwrap();
        let kernel = device.load::<smoke::Params>(&smoke::KERNEL).unwrap();
        let params = smoke::Params {
            data: buffer.address(),
            count: COUNT,
            seed: SEED,
        };
        device.dispatch(&kernel, groups(), &params).unwrap();
        let mut output = vec![0u8; input.len() * 4];
        buffer.download(&mut output).unwrap();
        assert_eq!(from_bytes(&output), expected, "Vulkan on {}", device.name());
        eprintln!("vulkan: {} matches", device.name());
    }
}
