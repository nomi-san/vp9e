//! The GPU's choice of a P frame's quantizer and of the superblocks it codes against the host's,
//! `vp9e_core::rate::pick_frame`, on random changes, last quantizers, histories, picks and tables,
//! with rounds whose prediction sits exactly at half the cap, whose refinement exactly fills the
//! budget or falls a bit short of it, whose budget runs out among the unsettled superblocks at the
//! frame's quantizer, whose target pays exactly one superblock of a smaller step, whose
//! superblocks have all settled at the floor, and whose changed macroblocks would take a quantizer
//! mid-table while unchanged superblocks wait at coarser ones, so that refinement's demand moves
//! it, or where superblocks would only settle at that quantizer, the floor, which nothing moves.
//! Frames that change at least three quarters of their macroblocks refresh moved content from
//! random starts, past the end now and then, with quotas from none to past the frame (D137).
//! Scene detection (D156) runs on random sums, running averages and modes, with rounds of changes
//! across the frame against small averages, some exactly at its thresholds, so that frames find
//! scene changes, each picked at the finest quantizer at which the bound from a random histogram
//! fits the target (D270), which the pick then zeroes: the rounds across the frame set the target at the bound of a random
//! quantizer of the range, or a bit under, the rest come out at the worst or anywhere. Superblocks
//! carry random
//! residual errors, none, small or up to a superblock's most, so that the residual model prices
//! some refinements (D163). Frames that change a few superblocks, under 1% of their macroblocks,
//! are planned as frames with nothing changed, their targets paying the change at the
//! refinement's quantizer or not, so that the quantizer rises until it does (D169). At the range's
//! coarsest quantizer, and there alone, a bit weighs what the pick says, random here (D290). All of
//! it at both bit depths, whose residual errors, residual model and bounds differ (D333).

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::estimate::{BINS, bound_weights};
use vp9e::pick::{PickOutput, QuantizerPick, Table};
use vp9e::statics::{PLAIN_TREE_PROB, REFRESH_TREE_PROB, StaticMap};
use vp9e_core::header::Profile;
use vp9e_core::rate::{
    Change, Choice, History, Pick, Scene, Superblock, Weights, Window, change_q, detect_scene,
    few_changed, pick_frame, pick_q, refinement_cost, refinement_q,
};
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
    let gpu = CudaDevice::open(0).unwrap();
    picks_as_the_host_does(&gpu, Profile::Zero);
    picks_as_the_host_does(&gpu, Profile::Two);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_picks_as_the_host_does() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        let gpu = instance.open(device).unwrap();
        picks_as_the_host_does(&gpu, Profile::Zero);
        picks_as_the_host_does(&gpu, Profile::Two);
    }
}

fn word(rng: &mut Rng) -> u32 {
    rng.next_u64() as u32
}

/// A table of random words.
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
            // Past the last index now and then: the kernel takes 255.
            refresh_q: rng.below(300) as u32,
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

fn random_pick(rng: &mut Rng, profile: Profile) -> Pick {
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
        refinement_scale: match rng.below(4) {
            0 => 1 << 16,
            1 => word(rng),
            _ => 1 + rng.below(50 << 16) as u32,
        },
        target,
        choice,
        cap,
        // None, a few superblocks' worth, or past any frame.
        refresh_cells: match rng.below(4) {
            0 => 0,
            1 => u32::MAX,
            _ => 1 + rng.below(640) as u32,
        },
        // The table's, which the kernel reads (picks_as_the_host_does).
        refresh_q: [0; 256],
        // The round's (picks_as_the_host_does).
        scene: Scene::Off,
        coarsest: Weights::default(),
        profile,
    }
}

/// Change detection's sums for a frame of `count` superblocks, `sb_cols` to a row, and scene
/// detection's running average before it: random ones, of any size now and then; or, `across`,
/// a change across the frame, some samples unchanged, against a small average, half the time with
/// the average at the mean's eighth or the mean at the floor, where a sample more or less flips it.
fn random_scene(count: usize, sb_cols: usize, across: bool, rng: &mut Rng) -> (Vec<u32>, u32) {
    // The most a superblock's sum may be: 64 by 64 samples, each 255 apart.
    let most = 64 * 64 * 255;
    if !across {
        let sads = (0..count)
            .map(|_| match rng.below(4) {
                0 => 0,
                1 => word(rng),
                _ => rng.below(most + 1) as u32,
            })
            .collect();
        let average = match rng.below(3) {
            0 => word(rng),
            _ => rng.below(most + 1) as u32,
        };
        return (sads, average);
    }
    let mut sads: Vec<u32> = (0..count)
        .map(|_| match rng.below(6) {
            0 => 0,
            _ => 20_000 + rng.below(most - 20_000) as u32,
        })
        .collect();
    let mut average = rng.below(2_500) as u32;
    // The superblocks scene detection samples: off the border, on a checkerboard.
    let sb_rows = count / sb_cols;
    let sampled: Vec<usize> = (0..count)
        .filter(|&i| {
            let (row, col) = (i / sb_cols, i % sb_cols);
            row > 0 && col > 0 && row + 1 < sb_rows && col + 1 < sb_cols && row % 2 == col % 2
        })
        .collect();
    let sum: u64 = sampled.iter().map(|&i| u64::from(sads[i])).sum();
    let mean = sum.checked_div(sampled.len() as u64).unwrap_or(0) as u32;
    match rng.below(4) {
        0 => average = mean / 8 + rng.below(2) as u32,
        1 => {
            // The samples' mean at 20,000 and a little over.
            for &i in &sampled {
                sads[i] = 20_000;
            }
            if let Some(&i) = sampled.first() {
                sads[i] += rng.below(2 * sampled.len() as u64) as u32;
            }
            average = 0;
        }
        _ => {}
    }
    (sads, average)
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

fn read_words<G: Gpu>(gpu: &G, buffer: &G::Buffer) -> Vec<u32> {
    read_back(gpu, buffer, buffer.size())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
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

/// Change detection's word for a superblock.
fn kind(change: Change) -> u32 {
    match change {
        Change::Changed => 0,
        Change::Unsettled => 2,
        Change::Settled => 3,
    }
}

/// A frame's superblocks: none changed, all, or each with a chance of its own, the others half
/// settled; their last quantizers from a handful of values most rounds, so that a quantizer holds
/// several and refinement takes some of them, or each its own.
fn random_superblocks(
    width: usize,
    height: usize,
    profile: Profile,
    rng: &mut Rng,
) -> Vec<Superblock> {
    let most = (1u64 << profile.bit_depth()) - 1;
    let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
    let sb_cols = mi_cols.div_ceil(8);
    let count = sb_cols * mi_rows.div_ceil(8);
    let density = rng.below(5);
    let values: Vec<u8> = (0..1 + rng.below(4))
        .map(|_| rng.below(256) as u8)
        .collect();
    let spread = rng.below(4) == 0;
    (0..count)
        .map(|i| {
            let (row, col) = (i / sb_cols, i % sb_cols);
            let cols = (mi_cols - col * 8).min(8) as u32;
            let rows = (mi_rows - row * 8).min(8) as u32;
            let change = if density == 4 || (density != 0 && rng.below(4) < density) {
                Change::Changed
            } else if rng.below(2) == 0 {
                Change::Unsettled
            } else {
                Change::Settled
            };
            let last_q = if spread {
                rng.below(256) as u8
            } else {
                values[rng.below(values.len() as u64) as usize]
            };
            // Fresh coding, a refinement from a coarser quantizer, or any; bits a superblock may
            // take, and now and then far more.
            let from_q = match rng.below(3) {
                0 => 0,
                1 => last_q.saturating_add(1 + rng.below(40) as u8),
                _ => rng.below(256) as u8,
            };
            let bits = match rng.below(8) {
                0 => rng.below(u64::from(History::MAX_BITS) + 1) as u32,
                _ => rng.below(1 << 16) as u32,
            };
            // The residual's squared errors: none, small, or up to a superblock's most.
            let samples = u64::from(cols * rows) * 64;
            let mut error = |samples: u64| match rng.below(3) {
                0 => 0,
                1 => rng.below(samples * 64) as u32,
                _ => rng.below(samples * most * most + 1) as u32,
            };
            let sse = [error(samples), error(samples / 4), error(samples / 4)];
            Superblock {
                change,
                last_q,
                mbs: cols.div_ceil(2) * rows.div_ceil(2),
                cells: cols * rows,
                history: History { bits, from_q },
                sse,
            }
        })
        .collect()
}

/// What a frame at constant quantizer `q` may code, scaled by 2^9: the changed macroblocks at q,
/// each unchanged one it refines or settles at its own cost.
fn everything(pick: &Pick, superblocks: &[Superblock], q: u8) -> i64 {
    let per_mb = |q: u8| i64::from(pick.bits_per_mb[usize::from(q)].max(0));
    superblocks
        .iter()
        .map(|sb| match sb.change {
            Change::Changed => per_mb(q) * i64::from(sb.mbs),
            _ if sb.last_q > q || (sb.last_q == q && sb.change == Change::Unsettled) => {
                i64::from(refinement_cost(pick, sb, q)) << 9
            }
            _ => 0,
        })
        .sum()
}

/// What the unchanged superblocks `take` keeps cost a frame at `q`, in bits.
fn costs(
    pick: &Pick,
    superblocks: &[Superblock],
    q: u8,
    take: impl Fn(&Superblock) -> bool,
) -> Vec<i64> {
    superblocks
        .iter()
        .filter(|sb| take(sb))
        .map(|sb| i64::from(refinement_cost(pick, sb, q)))
        .collect()
}

/// Makes `pick` a frame with nothing changed whose budget fits exactly the coarsest
/// superblocks' refinement, all of them or the first few in raster order, or falls a bit short of
/// the first few.
fn exact_budget(pick: &mut Pick, superblocks: &mut [Superblock], rng: &mut Rng) {
    let (low, high) = (rng.below(40) as u8, 200 + rng.below(56) as u8);
    nothing_changed(pick, superblocks, low, high);
    let Some(coarsest) = superblocks
        .iter()
        .map(|sb| sb.last_q)
        .filter(|&l| l > low)
        .max()
    else {
        return;
    };
    let q = refinement_q(pick, coarsest, low).min(high);
    if coarsest <= q {
        return;
    }
    let at_coarsest = costs(pick, superblocks, q, |sb| sb.last_q == coarsest);
    let kind = rng.below(3);
    let take = if kind == 0 {
        at_coarsest.len()
    } else {
        1 + rng.below(at_coarsest.len() as u64) as usize
    };
    pick.target = at_coarsest[..take].iter().sum::<i64>() - i64::from(kind == 2);
}

/// Makes `pick` a frame with nothing changed under a bitrate, refining from `low` up to `high`,
/// its bits per macroblock whole bits, so that one is often twice another.
fn nothing_changed(pick: &mut Pick, superblocks: &mut [Superblock], low: u8, high: u8) {
    for b in &mut pick.bits_per_mb {
        *b = (*b).max(0) / 512 * 512;
    }
    for sb in superblocks.iter_mut() {
        if sb.change == Change::Changed {
            sb.change = Change::Unsettled;
        }
    }
    pick.choice = Choice::Regulate {
        best: 1,
        worst: 255,
        window: None,
        range: (low, high),
        beyond_worst: false,
    };
    pick.cap = i64::MAX / 4;
}

/// Makes `pick` a frame with nothing changed whose budget pays every superblock refined from a
/// coarser quantizer and runs out among the unsettled ones at the frame's quantizer, the last
/// rank: after the first few of them in raster order, or a bit short of that.
fn exact_top(pick: &mut Pick, superblocks: &mut [Superblock], rng: &mut Rng) {
    nothing_changed(
        pick,
        superblocks,
        rng.below(40) as u8,
        200 + rng.below(56) as u8,
    );
    let mut coded = vec![false; superblocks.len()];
    pick.target = 1 << 40;
    let q = pick_frame(pick, superblocks, 0, &mut coded).q;
    // Some superblocks coded finer join the last rank; the coarsest, and so q, stay.
    for sb in superblocks.iter_mut() {
        if sb.last_q < q && rng.below(2) == 0 {
            sb.last_q = q;
            sb.change = Change::Unsettled;
        }
    }
    let coarser: i64 = costs(pick, superblocks, q, |sb| sb.last_q > q).iter().sum();
    let top = costs(pick, superblocks, q, |sb| {
        sb.last_q == q && sb.change == Change::Unsettled
    });
    if top.is_empty() {
        return;
    }
    let take = 1 + rng.below(top.len() as u64) as usize;
    pick.target = coarser + top[..take].iter().sum::<i64>() - i64::from(rng.below(3) == 0);
}

/// Makes `pick` a frame with nothing changed whose target cannot pay for the superblock it would
/// refine first at the step to twice the bits and pays exactly for it at a smaller step, which
/// the frame then takes.
fn exact_step(pick: &mut Pick, superblocks: &mut [Superblock], rng: &mut Rng) {
    let (low, high) = (rng.below(40) as u8, 200 + rng.below(56) as u8);
    nothing_changed(pick, superblocks, low, high);
    let Some(coarsest) = superblocks
        .iter()
        .map(|sb| sb.last_q)
        .filter(|&l| l > low)
        .max()
    else {
        return;
    };
    let q = refinement_q(pick, coarsest, low).min(high);
    let end = coarsest.min(high.saturating_add(1));
    if end <= q + 1 {
        return;
    }
    let Some(first) = superblocks.iter().find(|sb| sb.last_q == coarsest) else {
        return;
    };
    let one = |q: u8| i64::from(refinement_cost(pick, first, q));
    let step = q + 1 + rng.below(u64::from(end - q - 1)) as u8;
    if one(step) < one(q) {
        pick.target = one(step);
    }
}

/// Makes `pick` a frame with nothing changed whose one unsettled superblock settles at the floor,
/// priced at 2^17 bits at a refinement factor of 2^15: a product of 2^32, which 32-bit arithmetic
/// must not wrap to nothing. A target of 100 bits cannot pay for it.
fn settling_overflow(pick: &mut Pick, superblocks: &mut [Superblock]) {
    nothing_changed(pick, superblocks, 100, 255);
    for sb in superblocks.iter_mut() {
        sb.change = Change::Settled;
        sb.last_q = 100;
    }
    let first = &mut superblocks[0];
    first.change = Change::Unsettled;
    first.history = History {
        bits: (1 << 17) * 8 + 5 * first.mbs,
        from_q: 0,
    };
    pick.refinement_scale = 1 << 31;
    pick.target = 100;
}

/// Makes every superblock settled at the floor of a frame under a bitrate: nothing left to code.
fn converged(pick: &mut Pick, superblocks: &mut [Superblock]) {
    if let Choice::Regulate { range, .. } = pick.choice {
        for sb in superblocks.iter_mut() {
            sb.change = Change::Settled;
            sb.last_q = range.0;
        }
    }
}

/// Makes `pick` a frame under a bitrate whose changed macroblocks would take a quantizer in the
/// middle of the table with the whole target, while unchanged superblocks wait at coarser ones:
/// refinement's demand moves their quantizer. With `settling`, nothing waits above the floor,
/// which is that quantizer, and superblocks there would settle: no demand moves it.
fn reserve(pick: &mut Pick, superblocks: &mut [Superblock], rng: &mut Rng, settling: bool) {
    let mut at = 1 + rng.below(1 << 24) as i64;
    for b in &mut pick.bits_per_mb {
        *b = at as i32;
        at -= (at * rng.below(40) as i64) / 1000;
    }
    let mid = 40 + rng.below(160) as u8;
    for sb in superblocks.iter_mut() {
        sb.change = match rng.below(4) {
            0 | 1 => Change::Changed,
            2 => Change::Unsettled,
            _ => Change::Settled,
        };
        if settling {
            sb.last_q = sb.last_q.min(mid);
            if rng.below(2) == 0 {
                sb.last_q = mid;
            }
        } else if rng.below(2) == 0 {
            sb.last_q = mid + 1 + rng.below(u64::from(254 - mid)) as u8;
        }
    }
    let changed: u32 = superblocks
        .iter()
        .filter(|sb| sb.change == Change::Changed)
        .map(|sb| sb.mbs)
        .sum();
    let floor = if settling {
        mid
    } else {
        1 + rng.below(40) as u8
    };
    pick.choice = Choice::Regulate {
        best: 1,
        worst: 255,
        window: None,
        range: (floor, 255),
        beyond_worst: false,
    };
    pick.cap = i64::MAX / 4;
    pick.target = (i64::from(pick.bits_per_mb[usize::from(mid)]) * i64::from(changed)) >> 9;
    if settling {
        // Twice the changed macroblocks' bits at mid: a finer quantizer, held at the floor.
        pick.target *= 2;
    }
}

/// Makes `pick` a frame under a bitrate at one quantizer that changes at least three quarters of
/// its macroblocks, last coded at quantizers from 100 up: it refreshes moved content wherever the
/// table's refresh quantizer is finer than its own, half the time with a quota past the frame.
fn refreshing(pick: &mut Pick, superblocks: &mut [Superblock], rng: &mut Rng) {
    let all: u32 = superblocks.iter().map(|sb| sb.mbs).sum();
    let mut kept = 0;
    for sb in superblocks.iter_mut() {
        sb.change = if rng.below(8) == 0 && (kept + sb.mbs) * 4 <= all {
            kept += sb.mbs;
            Change::Settled
        } else {
            Change::Changed
        };
        sb.last_q = 100 + rng.below(156) as u8;
    }
    let q = 120 + rng.below(136) as u8;
    pick.choice = Choice::Regulate {
        best: q,
        worst: q,
        window: None,
        range: (1, 255),
        beyond_worst: false,
    };
    pick.cap = i64::MAX / 4;
    pick.refresh_cells = if rng.below(2) == 0 {
        u32::MAX
    } else {
        1 + rng.below(640) as u32
    };
}

/// Makes `pick` a frame under a bitrate that changes one to three superblocks, under 1% of its
/// macroblocks, among unchanged ones waiting for refinement (D169). Its target pays the change at
/// a quantizer mid-table and more, half of it, or everything.
fn few_changes(pick: &mut Pick, superblocks: &mut [Superblock], rng: &mut Rng) {
    let (low, high) = (rng.below(40) as u8, 200 + rng.below(56) as u8);
    nothing_changed(pick, superblocks, low, high);
    let all: u32 = superblocks.iter().map(|sb| sb.mbs).sum();
    let mut changed = 0;
    for _ in 0..1 + rng.below(3) {
        let i = rng.below(superblocks.len() as u64) as usize;
        let sb = &mut superblocks[i];
        if sb.change != Change::Changed && (changed + sb.mbs) * 100 < all {
            changed += sb.mbs;
            sb.change = Change::Changed;
        }
    }
    let mid = 60 + rng.below(150) as usize;
    let at_mid = (i64::from(pick.bits_per_mb[mid]) * i64::from(changed)) >> 9;
    pick.target = match rng.below(3) {
        0 => at_mid / 2,
        1 => at_mid + rng.below(1 << 16) as i64,
        _ => 1 << 30,
    };
}

fn picks_as_the_host_does<G: Gpu>(gpu: &G, profile: Profile) {
    let mut rng = Rng::new(0x7069_636b_5f71);
    // Scene detection's inputs draw from their own sequence.
    let mut scene_rng = Rng::new(0x0073_6365_6e65);
    // And the weights at the coarsest quantizer.
    let mut weight_rng = Rng::new(0x7765_6967_6874);
    let table = random_table(&mut rng);
    let kernel = QuantizerPick::new(gpu, &table, profile).unwrap();
    let out = PickOutput::new(gpu).unwrap();
    let (mut partial, mut whole, mut none, mut done, mut reserved, mut held) = (0, 0, 0, 0, 0, 0);
    let (mut refreshes, mut wraps) = (0, 0);
    let (mut scenes, mut quiet, mut finer) = (0, 0, 0);
    let weights = bound_weights(profile);
    // The bound of `total` at quantizer index q, in bits.
    let bound = |total: &[u64; BINS], q: u8| -> i64 {
        let sum: u64 = total
            .iter()
            .zip(&weights[usize::from(q)])
            .map(|(&n, &w)| n * u64::from(w))
            .sum();
        (sum >> 8) as i64
    };
    let mut modelled = 0;
    let (mut few, mut raised, mut weighed) = (0, 0, 0);
    for round in 0..215 {
        let (width, height) = match round % 3 {
            0 => (1920, 1080),
            _ => (1 + rng.below(2600) as usize, 1 + rng.below(1500) as usize),
        };
        // The last rounds change a few superblocks, in a frame where one is under 1% of it.
        let few_round = round >= 200;
        let (width, height) = if few_round {
            (1920, 1080)
        } else {
            (width, height)
        };
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let mut superblocks = random_superblocks(width, height, profile, &mut rng);
        let mut pick = random_pick(&mut rng, profile);
        pick.coarsest = Weights {
            sad_per_bit: word(&mut weight_rng),
            rdmult: word(&mut weight_rng),
        };
        match round % 5 {
            _ if few_round => few_changes(&mut pick, &mut superblocks, &mut rng),
            3 => {
                // A prediction exactly at half the cap stays: only one over it moves on.
                let q = 1 + rng.below(250) as u8;
                pick.choice = Choice::Fixed(q);
                pick.cap = 2 * (everything(&pick, &superblocks, q) >> 9).max(200);
            }
            4 => exact_budget(&mut pick, &mut superblocks, &mut rng),
            _ if round % 13 == 7 => converged(&mut pick, &mut superblocks),
            _ if round % 13 == 2 => exact_top(&mut pick, &mut superblocks, &mut rng),
            _ if round % 13 == 5 => settling_overflow(&mut pick, &mut superblocks),
            _ if round % 13 == 11 => exact_step(&mut pick, &mut superblocks, &mut rng),
            _ if round % 4 == 1 => reserve(&mut pick, &mut superblocks, &mut rng, false),
            _ if round % 8 == 3 => reserve(&mut pick, &mut superblocks, &mut rng, true),
            _ if round % 3 == 0 => refreshing(&mut pick, &mut superblocks, &mut rng),
            _ => {}
        }
        // The refresh quantizers the kernel reads from the table, and where its scan starts: in
        // the frame, or past its end now and then.
        pick.refresh_q = core::array::from_fn(|q| table.picked[q].refresh_q.min(255) as u8);
        let count = superblocks.len();
        let start = match rng.below(5) {
            0 => count as u32 + rng.below(1 << 20) as u32,
            _ => rng.below(count as u64) as u32,
        };
        // Scene detection's inputs: a change across the frame every seventh round.
        let sb_cols = mi_cols.div_ceil(8);
        let across = round % 7 == 6;
        pick.scene = match scene_rng.below(3) {
            _ if across => Scene::Detect,
            0 => Scene::Off,
            1 => Scene::Track,
            _ => Scene::Detect,
        };
        let (sads, average) = random_scene(count, sb_cols, across, &mut scene_rng);
        // A few changed superblocks are no scene change: detection takes three quarters of those
        // it samples changed.
        if few_round {
            pick.scene = Scene::Off;
        }
        // The scene change's histogram; across the frame, a target at the bound of a random
        // quantizer of the range, or a bit under it.
        let histogram: Vec<u32> = (0..BINS)
            .map(|_| scene_rng.below(200 * count as u64) as u32)
            .collect();
        let total: [u64; BINS] = core::array::from_fn(|b| u64::from(histogram[b]));
        if across && let Choice::Regulate { range, .. } = pick.choice {
            let q = range.0 + scene_rng.below(u64::from(range.1 - range.0) + 1) as u8;
            pick.target = bound(&total, q) - scene_rng.below(2) as i64;
        }
        let map = StaticMap::new(gpu, width, height).unwrap();
        write_words(gpu, &map.histogram, &histogram);
        write_words(gpu, &map.sads, &sads);
        let sse: Vec<u32> = superblocks.iter().flat_map(|sb| sb.sse).collect();
        write_words(gpu, &map.sse, &sse);
        write_words(gpu, &map.scene, &[average]);
        write_words(gpu, &map.saved_scene, &[0xdead_beef]);
        let kinds: Vec<u32> = superblocks.iter().map(|sb| kind(sb.change)).collect();
        let last: Vec<u32> = superblocks.iter().map(|sb| u32::from(sb.last_q)).collect();
        write_words(gpu, &map.statics, &kinds);
        write_words(gpu, &map.last_q, &last);
        let history: Vec<u32> = superblocks.iter().map(|sb| sb.history.word()).collect();
        write_words(gpu, &map.history, &history);
        write_words(gpu, &map.refresh, &[start, 0xdead, 0xbeef]);

        let mut batch = gpu.batch().unwrap();
        kernel
            .record(gpu, &mut batch, &map, &pick, (mi_rows, mi_cols), &out)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

        let name = gpu.name();
        let what = format!("round {round} in {profile:?} on {name}");
        let mut coded = vec![false; superblocks.len()];
        let detected = detect_scene(pick.scene, &sads, sb_cols, average);
        let pick = if detected.change {
            match pick.choice {
                Choice::Regulate { range, .. } => {
                    pick.scene_change(change_q(&total, &weights, pick.target, range))
                }
                Choice::Fixed(_) => pick,
            }
        } else {
            pick
        };
        let mut expected = pick_frame(&pick, &superblocks, start, &mut coded);
        expected.scene = detected.change;
        let got = out.result().unwrap();
        assert_eq!(got, expected, "{what}: {pick:?}");
        if got.model_bits > 0 {
            modelled += 1;
        }
        // Planned as a frame with nothing changed, and some with a quantizer raised until the
        // change fits the room.
        let all: u32 = superblocks.iter().map(|sb| sb.mbs).sum();
        if let Choice::Regulate { .. } = pick.choice
            && few_changed(got.changed_mbs, all)
        {
            few += 1;
            let room = pick.target.min(pick.cap / 2).saturating_mul(512);
            let below = i64::from(pick.bits_per_mb[usize::from(got.q.saturating_sub(1))]);
            if got.q > 0 && below.max(0) * i64::from(got.changed_mbs) > room {
                raised += 1;
            }
        }
        assert_eq!(
            read_words(gpu, &map.scene),
            [detected.average],
            "{what}: the running average"
        );
        assert_eq!(
            read_words(gpu, &map.saved_scene),
            [average],
            "{what}: the average kept for a replaced frame"
        );
        assert_eq!(
            read_words(gpu, &map.histogram),
            if detected.change {
                vec![0; BINS]
            } else {
                histogram.clone()
            },
            "{what}: the histogram, zeroed once read"
        );
        if let Choice::Regulate { range, .. } = pick.choice
            && got.scene
            && got.changed_mbs > 0
        {
            scenes += 1;
            if got.q < range.1 {
                finer += 1;
            }
        } else if across && !got.scene {
            quiet += 1;
        }
        let q = got.q;
        // The superblocks the refresh took: its candidates among those its scan passed, from
        // where it started to where the next frame's starts, all of them if it came round.
        let mut refreshed = vec![false; count];
        if got.refreshed_mbs > 0 {
            refreshes += 1;
            let first = if (start as usize) < count {
                start as usize
            } else {
                0
            };
            let next = got.refresh_next as usize;
            let passed = if next == first {
                count
            } else {
                (next + count - first) % count
            };
            if passed == count {
                wraps += 1;
            }
            for k in 0..passed {
                let i = (first + k) % count;
                let sb = &superblocks[i];
                refreshed[i] = sb.change == Change::Changed && sb.last_q > got.refresh_q;
            }
        }
        let prob = if got.refreshed_mbs > 0 {
            REFRESH_TREE_PROB
        } else {
            PLAIN_TREE_PROB
        };
        assert_eq!(
            read_words(gpu, &map.refresh),
            [got.refresh_next, u32::from(prob), start],
            "{what}: the refresh words"
        );
        let statics = read_words(gpu, &map.statics);
        let last_q = read_words(gpu, &map.last_q);
        let saved_q = read_words(gpu, &map.saved_q);
        assert_eq!(
            read_words(gpu, &map.saved_history),
            history,
            "{what}: the histories kept for a replaced frame"
        );
        for (i, sb) in superblocks.iter().enumerate() {
            let code = coded[i];
            assert_eq!(
                statics[i],
                kinds[i] & 2 | u32::from(!code) | if refreshed[i] { 4 } else { 0 },
                "{what}: superblock {i} {sb:?}"
            );
            let after = if refreshed[i] {
                got.refresh_q
            } else if code {
                q
            } else {
                sb.last_q
            };
            assert_eq!(
                last_q[i],
                u32::from(after),
                "{what}: superblock {i}, last q"
            );
            assert_eq!(
                saved_q[i],
                u32::from(sb.last_q),
                "{what}: superblock {i}, saved q"
            );
        }
        let unchanged: Vec<(&Superblock, bool)> = superblocks
            .iter()
            .zip(coded.iter().copied())
            .filter(|(sb, _)| sb.change != Change::Changed)
            .collect();
        let taken = unchanged.iter().filter(|(_, c)| *c).count();
        let candidates = unchanged
            .iter()
            .filter(|(sb, _)| sb.last_q > q || (sb.last_q == q && sb.change == Change::Unsettled))
            .count();
        if got.pending == 0 {
            done += 1;
        }
        // Refinement's demand moved the changed macroblocks' quantizer.
        if matches!(pick.choice, Choice::Regulate { .. })
            && got.changed_mbs > 0
            && q != pick_q(&pick, got.changed_mbs)
        {
            reserved += 1;
        }
        // Superblocks would settle at the floor, the frame's quantizer, with nothing waiting
        // above it: no demand moved the changed macroblocks' quantizer.
        if let Choice::Regulate { range, .. } = pick.choice
            && got.changed_mbs > 0
            && q == range.0
            && superblocks
                .iter()
                .all(|sb| sb.change == Change::Changed || sb.last_q <= range.0)
            && superblocks
                .iter()
                .any(|sb| sb.change == Change::Unsettled && sb.last_q == q)
        {
            assert_eq!(q, pick_q(&pick, got.changed_mbs), "{what}");
            held += 1;
        }
        match (taken, candidates) {
            (0, 0) => {}
            (0, _) => none += 1,
            (t, c) if t == c => whole += 1,
            _ => partial += 1,
        }

        let picked = read_back(gpu, &out.picked, 2 * size_of::<Picked>());
        let mut entry = table.picked[usize::from(q)];
        if let Choice::Regulate { range, .. } = pick.choice
            && q == range.1
        {
            weighed += 1;
            entry.sad_per_bit = pick.coarsest.sad_per_bit;
            entry.rdmult = pick.coarsest.rdmult;
        }
        assert_eq!(
            picked[..size_of::<Picked>()],
            *param_bytes(&entry),
            "{what}: the table entry"
        );
        assert_eq!(
            picked[size_of::<Picked>()..],
            *param_bytes(&table.picked[usize::from(got.refresh_q)]),
            "{what}: the refresh quantizer's table entry"
        );
    }
    // The rounds took refinement whole, in part and not at all, and some had nothing left; in
    // some, refinement's demand moved the quantizer, and in some superblocks would only settle.
    // Some refreshed moved content, now and then every candidate. Some found a scene change, some
    // of them coded finer than the worst, and some of those changed across the frame did not. Some changed a few superblocks, and in some
    // of those the change's fit raised the quantizer. Some came out at the range's coarsest.
    assert!(
        partial > 10
            && whole > 10
            && none > 10
            && done > 3
            && reserved > 10
            && held > 3
            && refreshes > 8
            && wraps > 2
            && scenes > 8
            && finer > 3
            && quiet > 3
            && modelled > 20
            && few > 5
            && raised > 1
            && weighed > 10,
        "{}: {partial} partial, {whole} whole, {none} none, {done} done, {reserved} reserved, \
         {held} held, {refreshes} refreshes, {wraps} wraps, {scenes} scenes, {finer} finer, \
         {quiet} quiet, \
         {modelled} modelled, {few} few, {raised} raised, {weighed} at the coarsest",
        gpu.name()
    );
}
