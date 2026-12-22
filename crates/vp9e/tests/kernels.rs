//! The encoder's GPU kernels against their CPU references in vp9e-ref, on random inputs.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e_core::block::{TxSize, TxType};
use vp9e_core::header::{Profile, Quantization};
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_kernels::{intra_sb, param_bytes, test_transform};
use vp9e_ref::encoder::reconstruct_conforming;
use vp9e_ref::fdct::forward_transform;
use vp9e_ref::quant::{Quantizer, quantize, quantizer};
use vp9e_ref::streams::Rng;
use vp9e_ref::transform::inverse_transform_2d;

const TYPES: [TxType; 4] = [
    TxType::DctDct,
    TxType::AdstDct,
    TxType::DctAdst,
    TxType::AdstAdst,
];

fn words(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

/// What `test_transform` gives back for each block: the output, and for inverse transforms the
/// final levels and how many times they were halved.
struct Ran {
    output: Vec<i32>,
    levels: Vec<i32>,
    halvings: Vec<u32>,
}

/// Runs `test_transform` over every block of `input`, forward, or back from levels quantized with
/// `quantizer`.
fn run<G: Gpu>(
    gpu: &G,
    kernel: &G::Kernel,
    input: &[i32],
    size: TxSize,
    tx_type: TxType,
    quantizer: Option<&Quantizer>,
) -> Ran {
    let n = size.width();
    let blocks = input.len() / (n * n);
    let bytes = input.len() * 4;
    let host_in = gpu.alloc(bytes, Memory::Host).unwrap();
    let host_out = gpu.alloc(bytes, Memory::Host).unwrap();
    let halvings = gpu.alloc(blocks * 4, Memory::Host).unwrap();
    let data: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    host_in.write(0, &data).unwrap();
    let q = quantizer.copied().unwrap_or(Quantizer {
        dequant: [1, 1],
        round: [0, 0],
        quant: [0, 0],
    });
    let q = intra_sb::Quantizer {
        dequant: q.dequant,
        round: q.round,
        quant: q.quant,
    };
    let host_q = gpu
        .alloc(size_of::<intra_sb::Quantizer>(), Memory::Host)
        .unwrap();
    host_q.write(0, param_bytes(&q)).unwrap();
    let params = test_transform::Params {
        input: host_in.address(),
        output: host_out.address(),
        halvings: halvings.address(),
        quantizer: host_q.address(),
        n_log2: size.log2(),
        tx_type: tx_type as u32,
        inverse: u32::from(quantizer.is_some()),
        pad: 0,
    };
    let mut batch = gpu.batch().unwrap();
    gpu.dispatch(&mut batch, kernel, [blocks as u32, 1, 1], &params)
        .unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let read = |buffer: &G::Buffer, len: usize| {
        let mut out = vec![0u8; len];
        buffer.read(0, &mut out).unwrap();
        words(&out)
    };
    Ran {
        output: read(&host_out, bytes),
        levels: read(&host_in, bytes),
        halvings: read(&halvings, blocks * 4)
            .iter()
            .map(|&h| h.cast_unsigned())
            .collect(),
    }
}

/// Residual blocks of every kind an encoder meets: noise, flat offsets, steps and full range.
fn residuals(n: usize, blocks: usize, rng: &mut Rng) -> Vec<i32> {
    (0..blocks)
        .flat_map(|b| {
            let kind = b % 4;
            let offset = rng.below(511) as i32 - 255;
            let mut values = Vec::with_capacity(n * n);
            for i in 0..n * n {
                values.push(match kind {
                    0 => rng.below(511) as i32 - 255,
                    1 => offset,
                    2 => {
                        if i % n < n / 2 {
                            offset
                        } else {
                            -offset
                        }
                    }
                    _ => (rng.below(41) as i32 - 20) + offset / 2,
                });
            }
            values
        })
        .collect()
}

fn quantizer_at(base_q_idx: u8) -> Quantizer {
    quantizer(
        &Quantization {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
        },
        0,
        Profile::Zero,
    )
}

/// Checks the reconstruction of `levels` against the reference's `reconstruct_conforming`: the
/// same halvings, final levels and residual for every block. Returns the total halvings.
fn check_inverse<G: Gpu>(
    gpu: &G,
    kernel: &G::Kernel,
    levels: &[i32],
    size: TxSize,
    tx_type: TxType,
    q: &Quantizer,
) -> u32 {
    let n = size.width();
    let ran = run(gpu, kernel, levels, size, tx_type, Some(q));
    let denominator = if size == TxSize::Tx32x32 { 2 } else { 1 };
    let mut total = 0;
    for (b, l) in levels.chunks_exact(n * n).enumerate() {
        let mut expected = l.to_vec();
        let mut scratch = vec![128u8; n * n];
        let halvings =
            reconstruct_conforming(&mut expected, size, tx_type, false, q, &mut scratch, n);
        let what = format!("{size:?} {tx_type:?} block {b} on {}", gpu.name());
        assert_eq!(ran.halvings[b], halvings, "{what}: halvings");
        assert!(
            ran.levels[b * n * n..(b + 1) * n * n] == expected,
            "{what}: levels"
        );
        let mut residual: Vec<i64> = expected
            .iter()
            .enumerate()
            .map(|(i, &level)| {
                i64::from(level) * i64::from(q.dequant[usize::from(i != 0)]) / denominator
            })
            .collect();
        inverse_transform_2d(&mut residual, size, tx_type, false, 8).unwrap();
        let got: Vec<i64> = ran.output[b * n * n..(b + 1) * n * n]
            .iter()
            .map(|&v| i64::from(v))
            .collect();
        let first = got.iter().zip(&residual).position(|(g, r)| g != r);
        assert!(
            got == residual,
            "{what}: residual, first difference at {first:?}: {:?} for {:?}",
            first.map(|i| &got[i..(i + 4).min(got.len())]),
            first.map(|i| &residual[i..(i + 4).min(residual.len())]),
        );
        total += halvings;
    }
    total
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_transforms_match_the_reference() {
    transforms_match_the_reference(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_transforms_match_the_reference() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        transforms_match_the_reference(&instance.open(device).unwrap());
    }
}

fn transforms_match_the_reference<G: Gpu>(gpu: &G) {
    let kernel = gpu.load(&test_transform::KERNEL).unwrap();
    let mut rng = Rng::new(0x7472_616e_7366);
    let mut halvings = 0;
    for size in [
        TxSize::Tx4x4,
        TxSize::Tx8x8,
        TxSize::Tx16x16,
        TxSize::Tx32x32,
    ] {
        let n = size.width();
        let types: &[TxType] = if size == TxSize::Tx32x32 {
            &[TxType::DctDct]
        } else {
            &TYPES
        };
        for &tx_type in types {
            let residual = residuals(n, 96, &mut rng);
            let coefficients = run(gpu, &kernel, &residual, size, tx_type, None).output;
            let mut expected = vec![0i32; residual.len()];
            for (res, out) in residual
                .chunks_exact(n * n)
                .zip(expected.chunks_exact_mut(n * n))
            {
                forward_transform(res, n, size, tx_type, false, out);
            }
            assert!(
                coefficients == expected,
                "forward {size:?} {tx_type:?} on {}",
                gpu.name()
            );

            // Levels from real coefficients at a random quantizer, as an encoder makes them.
            let q = quantizer_at(1 + rng.below(255) as u8);
            let mut levels = vec![0i32; expected.len()];
            for (c, l) in expected
                .chunks_exact(n * n)
                .zip(levels.chunks_exact_mut(n * n))
            {
                quantize(c, size, &q, Profile::Zero, l);
            }
            halvings += check_inverse(gpu, &kernel, &levels, size, tx_type, &q);

            // Full-scale steps at quantizer 100, where coarse levels overshoot.
            let q = quantizer_at(100);
            let step: Vec<i32> = (0..n * n)
                .map(|i| if i % n < n / 2 { 255 } else { -255 })
                .collect();
            let mut coefficients = vec![0i32; n * n];
            forward_transform(&step, n, size, tx_type, false, &mut coefficients);
            let mut levels = vec![0i32; n * n];
            quantize(&coefficients, size, &q, Profile::Zero, &mut levels);
            halvings += check_inverse(gpu, &kernel, &levels, size, tx_type, &q);
        }
    }
    assert!(halvings > 0, "no block needed halving");
}
