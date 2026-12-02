//! The GPU's choice of a P frame's quantizer against the host's, `vp9e_core::rate::pick_q`, on
//! random static maps, picks, tables and headers.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::pick::{HeaderAt, PickOutput, QuantizerPick, Table};
use vp9e::statics::StaticMap;
use vp9e_core::header::QuantizerBits;
use vp9e_core::rate::{Choice, Pick, Window, macroblocks, pick_q};
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Gpu, GpuBuffer, Memory};
use vp9e_kernels::intra_sb::Quantizer;
use vp9e_kernels::loop_filter::Levels;
use vp9e_kernels::param_bytes;
use vp9e_kernels::rate_pick::Picked;
use vp9e_ref::streams::Rng;

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_picks_as_the_host_does() {
    picks_as_the_host_does(&CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_picks_as_the_host_does() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        picks_as_the_host_does(&instance.open(device).unwrap());
    }
}

fn word(rng: &mut Rng) -> u32 {
    rng.next_u64() as u32
}

/// A table of random words, but for loop filter levels a header can carry.
fn random_table(rng: &mut Rng) -> Box<Table> {
    let entry = |rng: &mut Rng| {
        let quantizer = |rng: &mut Rng| Quantizer {
            dequant: [word(rng) as i32, word(rng) as i32],
            round: [word(rng) as i32, word(rng) as i32],
            quant: [word(rng) as i32, word(rng) as i32],
        };
        let mut lvl = [[[0u32; 2]; 4]; 8];
        for v in lvl.iter_mut().flatten().flatten() {
            *v = word(rng);
        }
        Picked {
            quant_y: quantizer(rng),
            quant_uv: quantizer(rng),
            sad_per_bit: word(rng),
            rdmult: word(rng),
            lf_level: rng.below(64) as u32,
            pad: word(rng),
            levels: Levels { lvl },
        }
    };
    let first = entry(rng);
    let mut picked = [first; 256];
    for to in picked.iter_mut().skip(1) {
        *to = entry(rng);
    }
    Box::new(Table { picked })
}

/// Bits per macroblock falling with the quantizer, as libvpx's do, or, now and then, any.
fn random_bits(rng: &mut Rng) -> [i32; 256] {
    let mut bits = [0; 256];
    if rng.below(4) == 0 {
        for b in &mut bits {
            *b = rng.below(1 << 24) as i32 - (1 << 20);
        }
    } else {
        let mut at = 1 + rng.below(1 << 24) as i64;
        for b in &mut bits {
            *b = at as i32;
            at -= (at * rng.below(40) as i64) / 1000;
        }
    }
    bits
}

fn random_pick(rng: &mut Rng) -> Pick {
    let q = |rng: &mut Rng| 1 + rng.below(255) as u8;
    let choice = if rng.below(5) == 0 {
        Choice::Fixed(q(rng))
    } else {
        let (a, b) = (q(rng), q(rng));
        let (c, d) = (q(rng), q(rng));
        let (e, f) = (q(rng), q(rng));
        Choice::Regulate {
            best: a.min(b),
            worst: a.max(b),
            window: (rng.below(2) == 0).then(|| Window {
                low: c.min(d),
                high: c.max(d),
                overshot: rng.below(2) == 0,
            }),
            range: (e.min(f), e.max(f)),
            beyond_worst: rng.below(3) == 0,
        }
    };
    let target_bits = 8 + rng.below(24);
    let target = match rng.below(4) {
        0 => 0,
        _ => rng.below(1 << target_bits) as i64,
    };
    let cap_bits = 8 + rng.below(28);
    let cap = match rng.below(3) {
        0 => i64::MAX / 4,
        _ => rng.below(1 << cap_bits) as i64,
    };
    Pick {
        bits_per_mb: random_bits(rng),
        target,
        choice,
        cap,
    }
}

/// Reads `bytes` bytes of `buffer` back through host memory.
fn read_back<G: Gpu>(gpu: &G, buffer: &G::Buffer, bytes: usize) -> Vec<u8> {
    let host = gpu.alloc(bytes, Memory::Host).unwrap();
    let mut batch = gpu.batch().unwrap();
    gpu.copy(&mut batch, buffer, 0, &host, 0, bytes).unwrap();
    gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
    let mut out = vec![0; bytes];
    host.read(0, &mut out).unwrap();
    out
}

fn bits_at(bytes: &[u8], at: usize, count: usize) -> u32 {
    (0..count).fold(0, |v, i| {
        let bit = at + i;
        (v << 1) | u32::from(bytes[bit / 8] >> (7 - bit % 8) & 1)
    })
}

fn picks_as_the_host_does<G: Gpu>(gpu: &G) {
    let mut rng = Rng::new(0x7069_636b_5f71);
    let table = random_table(&mut rng);
    let kernel = QuantizerPick::new(gpu, &table).unwrap();
    let out = PickOutput::new(gpu).unwrap();
    let header = gpu.alloc(256, Memory::Host).unwrap();
    for round in 0..150 {
        let (width, height) = match round % 3 {
            0 => (1920, 1080),
            _ => (1 + rng.below(2600) as usize, 1 + rng.below(1500) as usize),
        };
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let sb_cols = mi_cols.div_ceil(8);
        let superblocks = sb_cols * mi_rows.div_ceil(8);
        // All static, none, or each with a chance of its own.
        let density = rng.below(5);
        let statics: Vec<u32> = (0..superblocks)
            .map(|_| u32::from(density == 4 || (density != 0 && rng.below(4) < density)))
            .collect();
        let map = StaticMap::new(gpu, width, height).unwrap();
        let words: Vec<u8> = statics.iter().flat_map(|s| s.to_le_bytes()).collect();
        let staging = gpu.alloc(words.len(), Memory::Host).unwrap();
        staging.write(0, &words).unwrap();
        let coded: u32 = statics
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s == 0)
            .map(|(i, _)| {
                let (row, col) = (i / sb_cols, i % sb_cols);
                let cols = (mi_cols - col * 8).min(8) as u32;
                let rows = (mi_rows - row * 8).min(8) as u32;
                cols.div_ceil(2) * rows.div_ceil(2)
            })
            .sum();
        if density == 0 {
            assert_eq!(coded, macroblocks(width as u32, height as u32));
        }

        let mut pick = random_pick(&mut rng);
        if round % 5 == 4 {
            // A prediction exactly at half the cap stays: only one over it moves on.
            let q = 1 + rng.below(250) as usize;
            let bits = (i64::from(pick.bits_per_mb[q].max(0)) * i64::from(coded)) >> 9;
            pick.choice = Choice::Fixed(q as u8);
            pick.cap = 2 * bits.max(200);
        }
        let mut before = [0u8; 256];
        for b in &mut before {
            *b = rng.below(256) as u8;
        }
        header.write(0, &before).unwrap();
        let byte = rng.below(16) as usize;
        let lf_bit = rng.below(300) as usize;
        let bits = QuantizerBits {
            loop_filter_level: lf_bit,
            base_q_idx: lf_bit + 6 + rng.below(200) as usize,
        };
        let at = HeaderAt {
            address: header.address(),
            byte,
            bits,
        };

        let mut batch = gpu.batch().unwrap();
        gpu.copy(&mut batch, &staging, 0, &map.statics, 0, words.len())
            .unwrap();
        kernel
            .record(gpu, &mut batch, &map, &pick, at, (mi_rows, mi_cols), &out)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

        let name = gpu.name();
        let (q, got) = out.result().unwrap();
        assert_eq!(got, coded, "round {round} on {name}: macroblocks");
        assert_eq!(q, pick_q(&pick, coded), "round {round} on {name}: {pick:?}");
        let picked = read_back(gpu, &out.picked, size_of::<Picked>());
        assert_eq!(
            picked,
            param_bytes(&table.picked[usize::from(q)]),
            "round {round} on {name}: the table's entry"
        );
        let mut after = [0u8; 256];
        header.read(0, &mut after).unwrap();
        let start = 8 * byte;
        let level = table.picked[usize::from(q)].lf_level;
        assert_eq!(bits_at(&after, start + bits.loop_filter_level, 6), level);
        assert_eq!(bits_at(&after, start + bits.base_q_idx, 8), u32::from(q));
        // Every other bit as it was.
        let field = |bit: usize| {
            let lf = start + bits.loop_filter_level;
            let qi = start + bits.base_q_idx;
            (lf..lf + 6).contains(&bit) || (qi..qi + 8).contains(&bit)
        };
        for bit in (0..256 * 8).filter(|&bit| !field(bit)) {
            assert_eq!(
                bits_at(&after, bit, 1),
                bits_at(&before, bit, 1),
                "round {round} on {name}: bit {bit}"
            );
        }
    }
}
