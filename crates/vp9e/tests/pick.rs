//! The GPU's choice of a P frame's quantizer and of the superblocks it codes against the host's,
//! `vp9e_core::rate::pick_frame`, on random changes, last quantizers, histories, picks and tables,
//! with rounds whose prediction sits exactly at half the cap, whose refinement exactly fills the
//! budget or falls a bit short of it, whose budget runs out among the unsettled superblocks at the
//! frame's quantizer, whose target pays exactly one superblock of a smaller step, whose
//! superblocks have all settled at the floor, and whose changed macroblocks would take a quantizer
//! mid-table while unchanged superblocks wait at coarser ones, so that refinement's demand moves
//! it, or where superblocks would only settle at that quantizer, the floor, which nothing moves.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e::pick::{PickOutput, QuantizerPick, Table};
use vp9e::statics::StaticMap;
use vp9e_core::rate::{
    Change, Choice, History, Pick, Superblock, Window, pick_frame, pick_q, refinement_cost,
    refinement_q,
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
            pad: [word(rng), word(rng)],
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
        refinement_scale: match rng.below(4) {
            0 => 1 << 16,
            1 => word(rng),
            _ => 1 + rng.below(50 << 16) as u32,
        },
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
fn random_superblocks(width: usize, height: usize, rng: &mut Rng) -> Vec<Superblock> {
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
            Superblock {
                change,
                last_q,
                mbs: cols.div_ceil(2) * rows.div_ceil(2),
                history: History { bits, from_q },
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
    let q = pick_frame(pick, superblocks, &mut coded).q;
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

fn picks_as_the_host_does<G: Gpu>(gpu: &G) {
    let mut rng = Rng::new(0x7069_636b_5f71);
    let table = random_table(&mut rng);
    let kernel = QuantizerPick::new(gpu, &table).unwrap();
    let out = PickOutput::new(gpu).unwrap();
    let (mut partial, mut whole, mut none, mut done, mut reserved, mut held) = (0, 0, 0, 0, 0, 0);
    for round in 0..200 {
        let (width, height) = match round % 3 {
            0 => (1920, 1080),
            _ => (1 + rng.below(2600) as usize, 1 + rng.below(1500) as usize),
        };
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let mut superblocks = random_superblocks(width, height, &mut rng);
        let mut pick = random_pick(&mut rng);
        match round % 5 {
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
            _ => {}
        }
        let map = StaticMap::new(gpu, width, height).unwrap();
        let kinds: Vec<u32> = superblocks.iter().map(|sb| kind(sb.change)).collect();
        let last: Vec<u32> = superblocks.iter().map(|sb| u32::from(sb.last_q)).collect();
        write_words(gpu, &map.statics, &kinds);
        write_words(gpu, &map.last_q, &last);
        let history: Vec<u32> = superblocks.iter().map(|sb| sb.history.word()).collect();
        write_words(gpu, &map.history, &history);

        let mut batch = gpu.batch().unwrap();
        kernel
            .record(gpu, &mut batch, &map, &pick, (mi_rows, mi_cols), &out)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();

        let name = gpu.name();
        let what = format!("round {round} on {name}");
        let mut coded = vec![false; superblocks.len()];
        let expected = pick_frame(&pick, &superblocks, &mut coded);
        let got = out.result().unwrap();
        assert_eq!(got, expected, "{what}: {pick:?}");
        let q = got.q;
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
                kinds[i] & 2 | u32::from(!code),
                "{what}: superblock {i} {sb:?}"
            );
            let after = if code { q } else { sb.last_q };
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

        let picked = read_back(gpu, &out.picked, size_of::<Picked>());
        assert_eq!(
            picked,
            param_bytes(&table.picked[usize::from(q)]),
            "{what}: the table entry"
        );
    }
    // The rounds took refinement whole, in part and not at all, and some had nothing left; in
    // some, refinement's demand moved the quantizer, and in some superblocks would only settle.
    assert!(
        partial > 10 && whole > 10 && none > 10 && done > 3 && reserved > 10 && held > 3,
        "{}: {partial} partial, {whole} whole, {none} none, {done} done, {reserved} reserved, \
         {held} held",
        gpu.name()
    );
}
