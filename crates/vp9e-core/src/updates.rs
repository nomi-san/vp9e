//! Forward probability updates (specification 6.3): how often a frame's symbols read each
//! probability ([`Counts`]), and the probabilities the frame codes with, chosen from those counts
//! as libvpx's encoder chooses them ([`choose`]): an update is taken where the frame's own symbols
//! save more than its header bits cost. Each frame's updates start from the context it starts
//! from, so a lost frame costs the frames after it nothing.
//!
//! Ported from libvpx (BSD-3-Clause, Copyright (c) 2013 The WebM project authors; see
//! THIRD_PARTY_NOTICES): the savings searches, the delta's cost and its coding
//! (`vp9/encoder/vp9_subexp.c`), the two-loop rule of `update_coef_probs_common`
//! (`vp9/encoder/vp9_bitstream.c`), which libvpx's realtime mode keeps for key frames and which
//! serves every frame here, and `update_mv` (`vp9/encoder/vp9_encodemv.c`). Two departures, both
//! for the GPU, which makes the same choice: the coefficient pivot's search steps by 1 (libvpx's
//! realtime mode steps by 4), and every quantity is a 32-bit integer: the counts one decision
//! reads are shifted right together until they total at most 2^18, which keeps costs, in 1/512
//! bits, within 2^30, and the counts' own probability is taken from the shifted counts.

use crate::bool_coder::{BoolWriter, Prob};
use crate::compressed::{CompressedHeader, ReferenceMode, TxMode};
use crate::cost::{self, COST_SHIFT};
use crate::probs::{FrameContext, slot};
use crate::tables::token::PARETO8_FULL;

/// The probability of the flag before each probability the header may update: 0, kept, or 1,
/// updated (libvpx's `DIFF_UPDATE_PROB` and `MV_UPDATE_PROB`).
pub const UPDATE_FLAG: Prob = 252;

/// The coefficient probabilities of one transform size the header may update, each behind its
/// flag: two plane types, two predictions, three contexts in band 0 and six in the others, three
/// nodes each.
const COEF_NODES: u32 = 2 * 2 * (3 + 5 * 6) * 3;

/// How often a frame's symbols coded a 0 and a 1 with each slot's probability ([`slot`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counts(pub [[u32; 2]; slot::COUNT]);

impl Counts {
    pub const ZERO: Self = Self([[0; 2]; slot::COUNT]);

    pub(crate) fn add(&mut self, slot: usize, bit: bool) {
        if let Some(n) = self
            .0
            .get_mut(slot)
            .and_then(|n| n.get_mut(usize::from(bit)))
        {
            *n = n.saturating_add(1);
        }
    }

    fn get(&self, slot: usize) -> [u32; 2] {
        self.0.get(slot).copied().unwrap_or([0; 2])
    }
}

/// libvpx's `update_bits`: the bits of each delta the header codes an update as.
pub const UPDATE_BITS: [u8; 255] = [
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, //
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, //
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, //
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, //
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, //
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, //
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, //
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, //
    10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 0,
];

/// libvpx's `map_table`: the delta each recentred distance is coded as, the smallest for
/// probabilities near multiples of 13 (the specification's `inv_map_table` inverts it).
pub const MAP_TABLE: [u8; 254] = [
    20, 21, 22, 23, 24, 25, 0, 26, 27, 28, 29, 30, 31, 32, 33, 34, //
    35, 36, 37, 1, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, //
    2, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 3, 62, 63, //
    64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 4, 74, 75, 76, 77, 78, //
    79, 80, 81, 82, 83, 84, 85, 5, 86, 87, 88, 89, 90, 91, 92, 93, //
    94, 95, 96, 97, 6, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, //
    109, 7, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 8, 122, //
    123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 9, 134, 135, 136, 137, //
    138, 139, 140, 141, 142, 143, 144, 145, 10, 146, 147, 148, 149, 150, 151, 152, //
    153, 154, 155, 156, 157, 11, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, //
    168, 169, 12, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 13, //
    182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 14, 194, 195, 196, //
    197, 198, 199, 200, 201, 202, 203, 204, 205, 15, 206, 207, 208, 209, 210, 211, //
    212, 213, 214, 215, 216, 217, 16, 218, 219, 220, 221, 222, 223, 224, 225, 226, //
    227, 228, 229, 17, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, //
    18, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 19,
];

/// libvpx's `recenter_nonneg`.
fn recenter(v: usize, m: usize) -> usize {
    if v > m << 1 {
        v
    } else if v >= m {
        (v - m) << 1
    } else {
        ((m - v) << 1) - 1
    }
}

/// libvpx's `remap_prob`: the delta the header codes for an update from `old` to `new`, which
/// differ.
fn remap(new: Prob, old: Prob) -> u8 {
    let (v, m) = (usize::from(new.max(1) - 1), usize::from(old.max(1) - 1));
    let distance = if m << 1 <= 255 {
        recenter(v, m)
    } else {
        recenter(254 - v, 254 - m)
    };
    distance
        .checked_sub(1)
        .and_then(|i| MAP_TABLE.get(i))
        .copied()
        .unwrap_or(0)
}

/// Writes the delta of an update from `old` to `new` (libvpx's `vp9_write_prob_diff_update`):
/// subexponential, in 4, 4, 5 and then 7 or 8 bits.
pub(crate) fn write_delta(w: &mut BoolWriter<'_>, new: Prob, old: Prob) {
    let delta = u32::from(remap(new, old));
    w.write_bit(delta >= 16);
    if delta < 16 {
        return w.write_literal(delta, 4);
    }
    w.write_bit(delta >= 32);
    if delta < 32 {
        return w.write_literal(delta - 16, 4);
    }
    w.write_bit(delta >= 64);
    if delta < 64 {
        return w.write_literal(delta - 32, 5);
    }
    let v = delta - 64;
    if v < 65 {
        w.write_literal(v, 7);
    } else {
        w.write_literal(65 + ((v - 65) >> 1), 7);
        w.write_literal((v - 65) & 1, 1);
    }
}

/// What `n` zeros and ones coded with `p` cost, in 1/512 bits (libvpx's `cost_branch256`).
fn branch(n: [u32; 2], p: Prob) -> u32 {
    n[0] * cost::bit(p, false) + n[1] * cost::bit(p, true)
}

/// What an update's flag costs beyond a kept one's (libvpx's `upd_cost`).
fn flag_cost() -> u32 {
    cost::bit(UPDATE_FLAG, true) - cost::bit(UPDATE_FLAG, false)
}

/// The header cost of updating `old` to `new` beyond keeping it: the flag's and the delta's
/// (libvpx's `prob_diff_update_cost` and `upd_cost`).
fn update_cost(new: Prob, old: Prob) -> u32 {
    let bits = UPDATE_BITS
        .get(usize::from(remap(new, old)))
        .map_or(11, |&b| u32::from(b));
    (bits << COST_SHIFT) + flag_cost()
}

/// `counts` shifted right together until they total at most 2^18.
fn scaled<const N: usize>(counts: [[u32; 2]; N]) -> [[u32; 2]; N] {
    let total: u64 = counts.iter().flatten().map(|&n| u64::from(n)).sum();
    let mut shift = 0;
    while total >> shift > 1 << 18 {
        shift += 1;
    }
    counts.map(|n| n.map(|c| c >> shift))
}

/// libvpx's `get_binary_prob`: the probability of a 0 that counts `n` give, 1 to 255; 128 with
/// none.
fn binary_prob(n: [u32; 2]) -> Prob {
    let total = n[0] + n[1];
    if total == 0 {
        return 128;
    }
    let p = (n[0] * 256 + total / 2) / total;
    u8::try_from(p.clamp(1, 255)).unwrap_or(255)
}

/// The probability from `from` toward `old`, `old` excluded, whose cost (`cost`: the symbols'
/// and the update's) falls furthest below `old_cost`, and by how much; `None` where none falls
/// below it. The search libvpx's savings searches share, when `old_cost` is worth searching: more
/// than an update's flag and its shortest delta (libvpx's `MIN_DELP_BITS`) cost.
fn best_from(
    from: Prob,
    old: Prob,
    old_cost: u32,
    cost: impl Fn(Prob) -> u32,
) -> Option<(Prob, u32)> {
    if old_cost <= flag_cost() + (5 << COST_SHIFT) {
        return None;
    }
    let mut best: Option<(Prob, u32)> = None;
    let mut p = from;
    while p != old {
        if let Some(saving) = old_cost.checked_sub(cost(p))
            && saving > best.map_or(0, |(_, s)| s)
        {
            best = Some((p, saving));
        }
        p = if from > old { p - 1 } else { p + 1 };
    }
    best
}

/// libvpx's `vp9_prob_diff_update_savings_search`: the update of `old` that saves the most on
/// symbols counted `n`, and the saving.
fn search(n: [u32; 2], old: Prob) -> Option<(Prob, u32)> {
    let [n] = scaled([n]);
    best_from(binary_prob(n), old, branch(n, old), |p| {
        branch(n, p) + update_cost(p, old)
    })
}

/// libvpx's `vp9_prob_diff_update_savings_search_model` for a coefficient context's pivot (node
/// 2, counted `pivot`), stepping by 1: its value also selects the Pareto tail's probabilities,
/// whose nodes are counted `tail`.
fn search_pivot(pivot: [u32; 2], tail: [[u32; 2]; 8], old: Prob) -> Option<(Prob, u32)> {
    let mut nodes = [pivot; 9];
    for (to, &from) in nodes.iter_mut().skip(1).zip(&tail) {
        *to = from;
    }
    let nodes = scaled(nodes);
    let cost = |p: Prob| {
        let tail_probs = PARETO8_FULL
            .get(usize::from(p.max(1) - 1))
            .copied()
            .unwrap_or([128; 8]);
        let tail: u32 = nodes
            .iter()
            .skip(1)
            .zip(tail_probs)
            .map(|(&n, q)| branch(n, q))
            .sum();
        nodes.first().map_or(0, |&n| branch(n, p)) + tail
    };
    let from = nodes.first().map_or(128, |&n| binary_prob(n));
    best_from(from, old, cost(old), |p| cost(p) + update_cost(p, old))
}

/// libvpx's `update_mv`: the counts' own probability, made odd (the header codes a vector
/// probability's upper 7 bits), where updating to it saves more than the flag and the 7 bits.
fn search_mv(n: [u32; 2], old: Prob) -> Option<Prob> {
    let [n] = scaled([n]);
    let new = binary_prob(n) | 1;
    let keep = branch(n, old) + cost::bit(UPDATE_FLAG, false);
    let update = branch(n, new) + cost::bit(UPDATE_FLAG, true) + (7 << COST_SHIFT);
    (keep > update).then_some(new)
}

/// Updates each of `probs`, counted from slot `first` on, that [`search`] says pays.
fn update(probs: &mut [Prob], counts: &Counts, first: usize) {
    for (i, p) in probs.iter_mut().enumerate() {
        if let Some((new, _)) = search(counts.get(first + i), *p) {
            *p = new;
        }
    }
}

/// [`update`] for motion vector probabilities.
fn update_mv(probs: &mut [Prob], counts: &Counts, first: usize) {
    for (i, p) in probs.iter_mut().enumerate() {
        if let Some(new) = search_mv(counts.get(first + i), *p) {
            *p = new;
        }
    }
}

/// The probabilities a frame whose symbols read `counts` codes with: `start`, the context it
/// starts from, with every update that pays for itself, under the rules above. `header` says
/// which the frame's compressed header carries: on every frame the coefficients of its transform
/// sizes, a transform size's updates taken only where together they save more than the flags of
/// all its probabilities cost, skip, and under `Select` the transform sizes; on inter frames also
/// the inter modes, intra or inter, the single references, the luma modes, the partitions and the
/// motion vectors (their high-precision bits where allowed). Nothing else that the header can
/// update is coded by the frames vp9e writes.
pub fn choose(start: &FrameContext, counts: &Counts, header: &CompressedHeader) -> FrameContext {
    let mut coded = *start;
    let sizes = header.tx_mode.largest() as usize + 1;
    for (tx, coef) in coded.coef.iter_mut().enumerate().take(sizes) {
        let mut chosen = *coef;
        let (mut any, mut saved) = (false, 0u32);
        for (plane, refs) in chosen.iter_mut().enumerate() {
            for (inter, bands) in refs.iter_mut().enumerate() {
                for (band, contexts) in bands.iter_mut().enumerate() {
                    let used = if band == 0 { 3 } else { 6 };
                    for (ctx, nodes) in contexts.iter_mut().enumerate().take(used) {
                        let at = slot::coef(tx, plane, inter, band, ctx);
                        let tail = core::array::from_fn(|i| counts.get(at + 3 + i));
                        for (node, p) in nodes.iter_mut().enumerate() {
                            let best = if node == 2 {
                                search_pivot(counts.get(at + 2), tail, *p)
                            } else {
                                search(counts.get(at + node), *p)
                            };
                            if let Some((new, saving)) = best {
                                *p = new;
                                any = true;
                                saved = saved.saturating_add(saving.min(0xffff));
                            }
                        }
                    }
                }
            }
        }
        if any && saved >= COEF_NODES * cost::bit(UPDATE_FLAG, false) {
            *coef = chosen;
        }
    }
    update(&mut coded.skip, counts, slot::SKIP);
    if header.tx_mode == TxMode::Select {
        for (ctx, probs) in coded.tx_8x8.iter_mut().enumerate() {
            update(probs, counts, slot::TX + ctx);
        }
        for (ctx, probs) in coded.tx_16x16.iter_mut().enumerate() {
            update(probs, counts, slot::TX_16X16 + 2 * ctx);
        }
        for (ctx, probs) in coded.tx_32x32.iter_mut().enumerate() {
            update(probs, counts, slot::TX_32X32 + 3 * ctx);
        }
    }
    let Some(inter) = header.inter else {
        return coded;
    };
    for (ctx, probs) in coded.inter_mode.iter_mut().enumerate() {
        update(probs, counts, slot::INTER_MODE + 3 * ctx);
    }
    update(&mut coded.is_inter, counts, slot::IS_INTER);
    if inter.reference_mode != ReferenceMode::Compound {
        for (ctx, probs) in coded.single_ref.iter_mut().enumerate() {
            update(probs, counts, slot::SINGLE_REF + 2 * ctx);
        }
    }
    for (group, probs) in coded.y_mode.iter_mut().enumerate() {
        update(probs, counts, slot::Y_MODE + 9 * group);
    }
    for (ctx, probs) in coded.partition.iter_mut().enumerate() {
        update(probs, counts, slot::PARTITION + 3 * ctx);
    }
    update_mv(&mut coded.mv.joints, counts, slot::MV_JOINTS);
    for (component, p) in coded.mv.comps.iter_mut().enumerate() {
        let at = slot::mv(component);
        update_mv(
            core::slice::from_mut(&mut p.sign),
            counts,
            at + slot::MV_SIGN,
        );
        update_mv(&mut p.classes, counts, at + slot::MV_CLASSES);
        update_mv(&mut p.class0, counts, at + slot::MV_CLASS0);
        update_mv(&mut p.bits, counts, at + slot::MV_BITS);
        for (integer, fp) in p.class0_fp.iter_mut().enumerate() {
            update_mv(fp, counts, at + slot::MV_CLASS0_FP + 3 * integer);
        }
        update_mv(&mut p.fp, counts, at + slot::MV_FP);
        if inter.allow_high_precision_mv {
            update_mv(
                core::slice::from_mut(&mut p.class0_hp),
                counts,
                at + slot::MV_CLASS0_HP,
            );
            update_mv(core::slice::from_mut(&mut p.hp), counts, at + slot::MV_HP);
        }
    }
    coded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compressed::{InterCompressed, TxMode};
    use crate::test_rng::Rng;

    /// libvpx's searches and rules, transliterated with 64-bit arithmetic on unshifted counts:
    /// where no shift applies, the 32-bit port must choose exactly as they do.
    mod libvpx {
        use super::*;

        fn cost_zero(p: Prob) -> i64 {
            i64::from(cost::bit(p, false))
        }

        fn cost_one(p: Prob) -> i64 {
            i64::from(cost::bit(p, true))
        }

        fn cost_branch256(ct: [u32; 2], p: Prob) -> i64 {
            i64::from(ct[0]) * cost_zero(p) + i64::from(ct[1]) * cost_one(p)
        }

        fn get_binary_prob(n0: u32, n1: u32) -> Prob {
            let den = u64::from(n0) + u64::from(n1);
            if den == 0 {
                return 128;
            }
            let p = (u64::from(n0) * 256 + (den >> 1)) / den;
            p.clamp(1, 255) as Prob
        }

        fn prob_diff_update_cost(newp: Prob, oldp: Prob) -> i64 {
            i64::from(UPDATE_BITS[usize::from(remap(newp, oldp))]) << 9
        }

        /// `vp9_prob_diff_update_savings_search`: the savings and the new probability.
        pub(super) fn savings_search(ct: [u32; 2], oldp: Prob) -> (i64, Prob) {
            let old_b = cost_branch256(ct, oldp);
            let mut bestsavings = 0;
            let mut bestnewp = oldp;
            let bestp = get_binary_prob(ct[0], ct[1]);
            let step: i32 = if bestp > oldp { -1 } else { 1 };
            let upd_cost = cost_one(252) - cost_zero(252);
            if old_b > upd_cost + (5 << 9) {
                let mut newp = i32::from(bestp);
                while newp != i32::from(oldp) {
                    let p = Prob::try_from(newp).unwrap();
                    let new_b = cost_branch256(ct, p);
                    let update_b = prob_diff_update_cost(p, oldp) + upd_cost;
                    let savings = old_b - new_b - update_b;
                    if savings > bestsavings {
                        bestsavings = savings;
                        bestnewp = p;
                    }
                    newp += step;
                }
            }
            (bestsavings, bestnewp)
        }

        /// `vp9_prob_diff_update_savings_search_model` at step 1; `ct` holds the counts of nodes
        /// 2 to 10.
        pub(super) fn savings_search_model(ct: &[[u32; 2]; 9], oldp: Prob) -> (i64, Prob) {
            let cost = |p: Prob| -> i64 {
                let tail = PARETO8_FULL[usize::from(p) - 1];
                cost_branch256(ct[0], p)
                    + (0..8)
                        .map(|i| cost_branch256(ct[1 + i], tail[i]))
                        .sum::<i64>()
            };
            let old_b = cost(oldp);
            let upd_cost = cost_one(252) - cost_zero(252);
            let bestp = get_binary_prob(ct[0][0], ct[0][1]);
            let step_sign: i32 = if bestp > oldp { -1 } else { 1 };
            let mut bestsavings = 0;
            let mut bestnewp = oldp;
            if old_b > upd_cost + (5 << 9) {
                let mut newp = i32::from(bestp);
                while (newp - i32::from(oldp)) * step_sign < 0 {
                    let p = Prob::try_from(newp).unwrap();
                    let savings = old_b - cost(p) - (prob_diff_update_cost(p, oldp) + upd_cost);
                    if savings > bestsavings {
                        bestsavings = savings;
                        bestnewp = p;
                    }
                    newp += step_sign;
                }
            }
            (bestsavings, bestnewp)
        }

        /// `update_mv`: whether to update, and to what.
        pub(super) fn update_mv(ct: [u32; 2], cur_p: Prob) -> (bool, Prob) {
            let new_p = get_binary_prob(ct[0], ct[1]) | 1;
            let update = cost_branch256(ct, cur_p) + cost_zero(252)
                > cost_branch256(ct, new_p) + cost_one(252) + (7 << 9);
            (update, new_p)
        }
    }

    /// Counts of up to `1 << bits` each, skewed at random.
    fn random_counts(rng: &mut Rng, bits: u64) -> [u32; 2] {
        let bits = rng.below(bits + 1);
        let scale = 1 + rng.below(1 << bits);
        [rng.below(scale) as u32, rng.below(scale) as u32]
    }

    #[test]
    fn searches_choose_as_libvpx_without_a_shift() {
        let mut rng = Rng::new(0x7365_6172);
        for _ in 0..20000 {
            let old = 1 + rng.below(255) as Prob;
            let n = random_counts(&mut rng, 17);
            let (savings, newp) = libvpx::savings_search(n, old);
            let expected = (savings > 0).then(|| (newp, u32::try_from(savings).unwrap()));
            assert_eq!(search(n, old), expected, "{n:?} from {old}");

            let nodes: [[u32; 2]; 9] = core::array::from_fn(|_| random_counts(&mut rng, 13));
            let (savings, newp) = libvpx::savings_search_model(&nodes, old);
            let expected = (savings > 0).then(|| (newp, u32::try_from(savings).unwrap()));
            let tail = core::array::from_fn(|i| nodes[1 + i]);
            assert_eq!(
                search_pivot(nodes[0], tail, old),
                expected,
                "{nodes:?} from {old}"
            );

            let (update, newp) = libvpx::update_mv(n, old);
            assert_eq!(
                search_mv(n, old),
                update.then_some(newp),
                "{n:?} from {old}"
            );
        }
    }

    #[test]
    fn shifted_counts_choose_as_their_shift_and_never_overflow() {
        let mut rng = Rng::new(0x7368_6966);
        for _ in 0..2000 {
            let old = 1 + rng.below(255) as Prob;
            let bits = rng.below(32);
            let n = [rng.below(1 << 31) as u32, rng.below(1 << bits) as u32];
            let total = u64::from(n[0]) + u64::from(n[1]);
            let shift = (0..).find(|&s| total >> s <= 1 << 18).unwrap();
            let shifted = n.map(|c| c >> shift);
            assert_eq!(search(n, old), search(shifted, old));
            assert_eq!(search_mv(n, old), search_mv(shifted, old));
            // Nine nodes of these counts total nine times as much.
            let shift = (0..).find(|&s| (9 * total) >> s <= 1 << 18).unwrap();
            let shifted = n.map(|c| c >> shift);
            assert_eq!(
                search_pivot(n, [n; 8], old),
                search_pivot(shifted, [shifted; 8], old)
            );
        }
    }

    /// The headers [`choose`] serves: key frames and P frames of vp9e's kind, with and without
    /// high precision.
    fn headers() -> [CompressedHeader; 5] {
        let inter = |allow_high_precision_mv| {
            Some(InterCompressed {
                switchable_interp: false,
                compound_allowed: false,
                reference_mode: ReferenceMode::Single,
                allow_high_precision_mv,
            })
        };
        [
            CompressedHeader {
                tx_mode: TxMode::Allow32x32,
                lossless: false,
                inter: None,
            },
            CompressedHeader {
                tx_mode: TxMode::Only4x4,
                lossless: true,
                inter: None,
            },
            CompressedHeader {
                tx_mode: TxMode::Allow8x8,
                lossless: false,
                inter: inter(true),
            },
            CompressedHeader {
                tx_mode: TxMode::Allow16x16,
                lossless: false,
                inter: inter(false),
            },
            CompressedHeader {
                tx_mode: TxMode::Select,
                lossless: false,
                inter: inter(true),
            },
        ]
    }

    /// Counts in a random few slots, sparse enough that some transform sizes' updates fall short
    /// of the flags they would cost.
    fn sparse_counts(rng: &mut Rng) -> Counts {
        let mut counts = Counts::ZERO;
        for _ in 0..1 + rng.below(400) {
            let slot = rng.below(slot::COUNT as u64) as usize;
            counts.0[slot] = random_counts(rng, 12);
        }
        counts
    }

    #[test]
    fn choices_follow_libvpx_and_the_header_can_carry_them() {
        let mut rng = Rng::new(0x6368_6f6f);
        let start = FrameContext::DEFAULT;
        let (mut taken, mut refused) = (0, 0);
        for _ in 0..300 {
            let counts = sparse_counts(&mut rng);
            for header in headers() {
                let coded = choose(&start, &counts, &header);
                // Coefficients: per node as libvpx's searches choose, a transform size's updates
                // taken only where their savings cover all its probabilities' flags.
                let sizes = header.tx_mode.largest() as usize + 1;
                for tx in 0..4 {
                    let mut expected = start.coef[tx];
                    let mut saved = 0i64;
                    let mut any = false;
                    for (plane, refs) in expected.iter_mut().enumerate() {
                        for (inter, bands) in refs.iter_mut().enumerate() {
                            for (band, contexts) in bands.iter_mut().enumerate() {
                                let used = if band == 0 { 3 } else { 6 };
                                for (ctx, nodes) in contexts.iter_mut().enumerate().take(used) {
                                    let at = slot::coef(tx, plane, inter, band, ctx);
                                    for (node, prob) in nodes.iter_mut().enumerate() {
                                        let (s, p) = if node == 2 {
                                            let ct = core::array::from_fn(|i| counts.0[at + 2 + i]);
                                            libvpx::savings_search_model(&ct, *prob)
                                        } else {
                                            libvpx::savings_search(counts.0[at + node], *prob)
                                        };
                                        if s > 0 {
                                            *prob = p;
                                            saved += s.min(0xffff);
                                            any = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let flags = i64::from(COEF_NODES) * libvpx_cost_zero();
                    let take = tx < sizes && any && saved >= flags;
                    if tx < sizes && any {
                        if take { taken += 1 } else { refused += 1 }
                    }
                    let expected = if take { expected } else { start.coef[tx] };
                    assert_eq!(coded.coef[tx], expected, "{header:?} size {tx}");
                }
                // Everything else as libvpx's searches choose it, where the header carries it.
                let mode = |first: usize, probs: &[Prob], got: &[Prob]| {
                    for (i, (&old, &new)) in probs.iter().zip(got).enumerate() {
                        let (s, p) = libvpx::savings_search(counts.0[first + i], old);
                        assert_eq!(new, if s > 0 { p } else { old }, "slot {}", first + i);
                    }
                };
                mode(slot::SKIP, &start.skip, &coded.skip);
                if header.tx_mode == TxMode::Select {
                    for ctx in 0..2 {
                        mode(slot::TX + ctx, &start.tx_8x8[ctx], &coded.tx_8x8[ctx]);
                        mode(
                            slot::TX_16X16 + 2 * ctx,
                            &start.tx_16x16[ctx],
                            &coded.tx_16x16[ctx],
                        );
                        mode(
                            slot::TX_32X32 + 3 * ctx,
                            &start.tx_32x32[ctx],
                            &coded.tx_32x32[ctx],
                        );
                    }
                } else {
                    assert_eq!(
                        (coded.tx_8x8, coded.tx_16x16, coded.tx_32x32),
                        (start.tx_8x8, start.tx_16x16, start.tx_32x32),
                        "{header:?}"
                    );
                }
                let Some(inter) = header.inter else {
                    let mut rest = coded;
                    rest.coef = start.coef;
                    rest.skip = start.skip;
                    assert_eq!(
                        rest, start,
                        "a key frame updates coefficients and skip only"
                    );
                    continue;
                };
                for ctx in 0..7 {
                    mode(
                        slot::INTER_MODE + 3 * ctx,
                        &start.inter_mode[ctx],
                        &coded.inter_mode[ctx],
                    );
                }
                mode(slot::IS_INTER, &start.is_inter, &coded.is_inter);
                for ctx in 0..5 {
                    mode(
                        slot::SINGLE_REF + 2 * ctx,
                        &start.single_ref[ctx],
                        &coded.single_ref[ctx],
                    );
                }
                for group in 0..4 {
                    mode(
                        slot::Y_MODE + 9 * group,
                        &start.y_mode[group],
                        &coded.y_mode[group],
                    );
                }
                for ctx in 0..16 {
                    mode(
                        slot::PARTITION + 3 * ctx,
                        &start.partition[ctx],
                        &coded.partition[ctx],
                    );
                }
                let mv = |first: usize, probs: &[Prob], got: &[Prob]| {
                    for (i, (&old, &new)) in probs.iter().zip(got).enumerate() {
                        let (update, p) = libvpx::update_mv(counts.0[first + i], old);
                        assert_eq!(new, if update { p } else { old }, "slot {}", first + i);
                    }
                };
                mv(slot::MV_JOINTS, &start.mv.joints, &coded.mv.joints);
                for c in 0..2 {
                    let (s, g, at) = (&start.mv.comps[c], &coded.mv.comps[c], slot::mv(c));
                    mv(at + slot::MV_SIGN, &[s.sign], &[g.sign]);
                    mv(at + slot::MV_CLASSES, &s.classes, &g.classes);
                    mv(at + slot::MV_CLASS0, &s.class0, &g.class0);
                    mv(at + slot::MV_BITS, &s.bits, &g.bits);
                    mv(at + slot::MV_CLASS0_FP, &s.class0_fp[0], &g.class0_fp[0]);
                    mv(
                        at + slot::MV_CLASS0_FP + 3,
                        &s.class0_fp[1],
                        &g.class0_fp[1],
                    );
                    mv(at + slot::MV_FP, &s.fp, &g.fp);
                    if inter.allow_high_precision_mv {
                        mv(at + slot::MV_CLASS0_HP, &[s.class0_hp], &[g.class0_hp]);
                        mv(at + slot::MV_HP, &[s.hp], &[g.hp]);
                    } else {
                        assert_eq!((g.class0_hp, g.hp), (s.class0_hp, s.hp));
                    }
                }
                let mut buf = [0u8; 8192];
                assert!(header.write(&start, &coded, &mut buf).is_ok(), "{header:?}");
            }
        }
        // Both sides of the two-loop rule were seen.
        assert!(
            taken > 50 && refused > 10,
            "{taken} taken, {refused} refused"
        );
    }

    fn libvpx_cost_zero() -> i64 {
        i64::from(cost::bit(UPDATE_FLAG, false))
    }

    #[test]
    fn nothing_counted_changes_nothing() {
        for header in headers() {
            assert_eq!(
                choose(&FrameContext::DEFAULT, &Counts::ZERO, &header),
                FrameContext::DEFAULT
            );
        }
    }
}
