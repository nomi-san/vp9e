//! The smoke kernel on every runtime and device, against its CPU reference: the outputs must
//! agree bit for bit, which checks the compiled SPIR-V and PTX, parameter passing, and each
//! runtime's buffers, copies, fills, dispatch, order, completion and timestamps.

#![cfg(windows)]

use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::smoke;

/// Not a multiple of the group size, so the kernel's bounds check runs.
const COUNT: u32 = 4099;
const BYTES: usize = COUNT as usize * 4;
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

fn groups() -> [u32; 3] {
    [COUNT.div_ceil(smoke::KERNEL.group[0]), 1, 1]
}

fn params(data: u64) -> smoke::Params {
    smoke::Params {
        data,
        count: COUNT,
        seed: SEED,
    }
}

/// Uploads the input through host memory, hashes it in device memory and reads it back, with
/// timestamps around the work.
fn round_trip<G: Gpu>(gpu: &G) -> Vec<u32> {
    let host = gpu.alloc(BYTES, Memory::Host).unwrap();
    let device = gpu.alloc(BYTES, Memory::Device).unwrap();
    assert_eq!(
        (host.memory(), device.memory()),
        (Memory::Host, Memory::Device)
    );
    host.write(0, &to_bytes(&input())).unwrap();
    let kernel = gpu.load(&smoke::KERNEL).unwrap();

    let mut batch = gpu.batch().unwrap();
    gpu.timestamp(&mut batch).unwrap();
    gpu.copy(&mut batch, &host, 0, &device, 0, BYTES).unwrap();
    gpu.dispatch(&mut batch, &kernel, groups(), &params(device.address()))
        .unwrap();
    gpu.copy(&mut batch, &device, 0, &host, 0, BYTES).unwrap();
    gpu.timestamp(&mut batch).unwrap();
    let pending = gpu.submit(batch).unwrap();
    gpu.wait(&pending).unwrap();
    assert!(gpu.done(&pending).unwrap());

    let mut times = [0u64; 2];
    assert_eq!(gpu.timestamps(&pending, &mut times).unwrap(), 2);
    assert_eq!(times[0], 0);
    assert!((1..1_000_000_000).contains(&times[1]), "{times:?}");
    let mut out = vec![0; BYTES];
    host.read(0, &mut out).unwrap();
    from_bytes(&out)
}

/// A kernel works on host memory in place, a fill sets device memory, and misuse is refused.
fn host_memory_fills_and_errors<G: Gpu>(gpu: &G) {
    let host = gpu.alloc(BYTES, Memory::Host).unwrap();
    host.write(0, &to_bytes(&input())).unwrap();
    let kernel = gpu.load(&smoke::KERNEL).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.dispatch(&mut batch, &kernel, groups(), &params(host.address()))
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let mut out = vec![0; BYTES];
    host.read(0, &mut out).unwrap();
    assert_eq!(
        from_bytes(&out),
        reference(&input()),
        "kernel on host memory"
    );

    let device = gpu.alloc(BYTES, Memory::Device).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.fill(&mut batch, &device, 0, BYTES, 0xdead_beef)
        .unwrap();
    gpu.fill(&mut batch, &device, 8, 4, 7).unwrap();
    gpu.copy(&mut batch, &device, 0, &host, 0, BYTES).unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    host.read(0, &mut out).unwrap();
    let words = from_bytes(&out);
    assert_eq!(words[..3], [0xdead_beef, 0xdead_beef, 7]);
    assert!(words[3..].iter().all(|&w| w == 0xdead_beef));

    let mut batch = gpu.batch().unwrap();
    assert_eq!(
        gpu.copy(&mut batch, &host, 4, &device, 0, BYTES),
        Err(Error::OutOfBounds)
    );
    assert_eq!(
        gpu.fill(&mut batch, &device, 2, 4, 0),
        Err(Error::Unaligned)
    );
    assert_eq!(device.write(0, &[0]), Err(Error::NotHostMemory));
    assert_eq!(host.read(BYTES - 1, &mut [0, 0]), Err(Error::OutOfBounds));
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
}

/// Each batch runs its own work: batches of one shape, each with its own parameters, and batches
/// of another shape between them. A batch dropped unsubmitted runs nothing.
fn batches_run_their_own_work<G: Gpu>(gpu: &G) {
    let kernel = gpu.load(&smoke::KERNEL).unwrap();
    let host = gpu.alloc(BYTES, Memory::Host).unwrap();
    let devices = [
        gpu.alloc(BYTES, Memory::Device).unwrap(),
        gpu.alloc(BYTES, Memory::Device).unwrap(),
    ];
    let mut out = vec![0; BYTES];
    for round in 0..4u32 {
        let words: Vec<u32> = input().iter().map(|&word| word ^ round).collect();
        host.write(0, &to_bytes(&words)).unwrap();
        let device = &devices[round as usize % 2];
        let mut batch = gpu.batch().unwrap();
        gpu.copy(&mut batch, &host, 0, device, 0, BYTES).unwrap();
        gpu.dispatch(&mut batch, &kernel, groups(), &params(device.address()))
            .unwrap();
        gpu.copy(&mut batch, device, 0, &host, 0, BYTES).unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        host.read(0, &mut out).unwrap();
        assert_eq!(from_bytes(&out), reference(&words), "round {round}");

        let mut batch = gpu.batch().unwrap();
        gpu.fill(&mut batch, device, 0, BYTES, round).unwrap();
        gpu.copy(&mut batch, device, 0, &host, 0, BYTES).unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        host.read(0, &mut out).unwrap();
        assert!(
            from_bytes(&out).iter().all(|&word| word == round),
            "fill {round}"
        );
    }
    let mut batch = gpu.batch().unwrap();
    gpu.fill(&mut batch, &devices[0], 0, BYTES, 7).unwrap();
    gpu.copy(&mut batch, &devices[0], 0, &host, 0, BYTES)
        .unwrap();
    drop(batch);
    let mut batch = gpu.batch().unwrap();
    gpu.timestamp(&mut batch).unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    host.read(0, &mut out).unwrap();
    assert!(
        from_bytes(&out).iter().all(|&word| word == 3),
        "the dropped batch ran"
    );
}

/// Each batch sees the results of those submitted before it, with nothing waited for in between.
/// While a first batch keeps the GPU busy, three of one operation each queue up behind it: an
/// upload, the kernel over as many words as one dispatch takes, and a copy of the last of them, which
/// the upload and the kernel write last: an operation that did not wait would read them too early.
fn batches_see_those_before_them<G: Gpu>(gpu: &G) {
    let groups = [u32::from(u16::MAX), 1, 1];
    let count = groups[0] * smoke::KERNEL.group[0];
    let bytes = count as usize * 4;
    let tail = bytes - BYTES;
    let kernel = gpu.load(&smoke::KERNEL).unwrap();
    let from = gpu.alloc(bytes, Memory::Host).unwrap();
    let to = gpu.alloc(BYTES, Memory::Host).unwrap();
    let [busy, device] = [(); 2].map(|()| gpu.alloc(bytes, Memory::Device).unwrap());
    let params = |data: &G::Buffer| smoke::Params {
        data: data.address(),
        count,
        seed: SEED,
    };
    for round in 0..8u32 {
        let words: Vec<u32> = (0..count).map(|i| i ^ (round << 28)).collect();
        from.write(0, &to_bytes(&words)).unwrap();
        let mut batches = [(); 4].map(|()| gpu.batch().unwrap());
        let [first, upload, hash, download] = &mut batches;
        for _ in 0..8 {
            gpu.dispatch(first, &kernel, groups, &params(&busy))
                .unwrap();
        }
        gpu.copy(upload, &from, 0, &device, 0, bytes).unwrap();
        gpu.dispatch(hash, &kernel, groups, &params(&device))
            .unwrap();
        gpu.copy(download, &device, tail, &to, 0, BYTES).unwrap();
        for pending in batches.map(|batch| gpu.submit(batch).unwrap()) {
            gpu.wait(&pending).unwrap();
        }
        let mut out = vec![0; BYTES];
        to.read(0, &mut out).unwrap();
        let expected = reference(&words);
        let wrong = from_bytes(&out)
            .iter()
            .zip(&expected[tail / 4..])
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(wrong, 0, "words wrong in round {round} on {}", gpu.name());
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_matches_the_reference() {
    let gpu = CudaDevice::open(0).unwrap();
    assert_eq!(
        round_trip(&gpu),
        reference(&input()),
        "CUDA on {}",
        gpu.name()
    );
    host_memory_fills_and_errors(&gpu);
    batches_run_their_own_work(&gpu);
    // The device is usable from any thread: each call makes its context current around itself.
    std::thread::scope(|s| {
        s.spawn(|| assert_eq!(round_trip(&gpu), reference(&input())));
    });
    eprintln!("cuda: {} matches", gpu.name());
}

#[test]
#[ignore = "needs a GPU"]
fn every_vulkan_device_matches_the_reference() {
    let instance = VulkanInstance::new().unwrap();
    let physical = instance.physical_devices().unwrap();
    assert!(!physical.is_empty());
    for device in physical {
        let gpu = instance.open(device).unwrap();
        assert_eq!(
            round_trip(&gpu),
            reference(&input()),
            "Vulkan on {}",
            gpu.name()
        );
        host_memory_fills_and_errors(&gpu);
        batches_run_their_own_work(&gpu);
        // A CUDA stream runs its work in order; a Vulkan queue only starts it in order.
        batches_see_those_before_them(&gpu);
        // The device is usable from any thread: the queue is behind a lock, and each batch has
        // its own command pool.
        std::thread::scope(|s| {
            s.spawn(|| assert_eq!(round_trip(&gpu), reference(&input())));
        });
        eprintln!(
            "vulkan: {} matches, queue priority {}, occupancy priority {}",
            gpu.name(),
            gpu.priority(),
            if gpu.occupancy_priority() {
                "high"
            } else {
                "unavailable"
            }
        );
    }
}
