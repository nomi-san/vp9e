//! Bit costs as libvpx's encoder estimates them (`vp9_prob_cost`, `vp9_cost_tokens`): a bool coded
//! with probability `p / 256` costs `-log2(p / 256)` bits, counted in 1/512 bits. Mode decision
//! weighs these against distortion.

use crate::bool_coder::Prob;
use crate::header::Profile;
use crate::modes::{
    INTER_MODE_TREE, INTRA_MODE_TREE, MV_CLASS_TREE, MV_FR_TREE, MV_JOINT_TREE, tree_cost,
};
use crate::quant::{lookup, steps};

/// Costs count `1 << COST_SHIFT` to the bit.
pub const COST_SHIFT: u32 = 9;

/// `round(-log2(p / 256) * 512)` for each probability `p` from 1 to 255; 0, which no coded bool
/// has, costs as 1 does. libvpx's `vp9_prob_cost`.
pub const PROB_COST: [u16; 256] = [
    4096, 4096, 3584, 3284, 3072, 2907, 2772, 2659, 2560, 2473, 2395, 2325, 2260, 2201, 2147, 2096,
    2048, 2003, 1961, 1921, 1883, 1847, 1813, 1780, 1748, 1718, 1689, 1661, 1635, 1609, 1584, 1559,
    1536, 1513, 1491, 1470, 1449, 1429, 1409, 1390, 1371, 1353, 1335, 1318, 1301, 1284, 1268, 1252,
    1236, 1221, 1206, 1192, 1177, 1163, 1149, 1136, 1123, 1110, 1097, 1084, 1072, 1059, 1047, 1036,
    1024, 1013, 1001, 990, 979, 968, 958, 947, 937, 927, 917, 907, 897, 887, 878, 868, 859, 850,
    841, 832, 823, 814, 806, 797, 789, 780, 772, 764, 756, 748, 740, 732, 724, 717, 709, 702, 694,
    687, 680, 673, 665, 658, 651, 644, 637, 631, 624, 617, 611, 604, 598, 591, 585, 578, 572, 566,
    560, 554, 547, 541, 535, 530, 524, 518, 512, 506, 501, 495, 489, 484, 478, 473, 467, 462, 456,
    451, 446, 441, 435, 430, 425, 420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366, 361,
    356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311, 307, 302, 298, 294, 289, 285, 281, 277,
    273, 268, 264, 260, 256, 252, 248, 244, 240, 236, 232, 228, 224, 220, 216, 212, 209, 205, 201,
    197, 194, 190, 186, 182, 179, 175, 171, 168, 164, 161, 157, 153, 150, 146, 143, 139, 136, 132,
    129, 125, 122, 119, 115, 112, 109, 105, 102, 99, 95, 92, 89, 86, 82, 79, 76, 73, 70, 66, 63,
    60, 57, 54, 51, 48, 45, 42, 38, 35, 32, 29, 26, 23, 20, 18, 15, 12, 9, 6, 3,
];

/// The weight of rate against squared error in an inter frame of `profile` coded at `base_q_idx`,
/// libvpx's `rdmult` (`vp9_compute_rd_mult_based_on_qindex`: the DC step squared, times 4.15 plus a
/// thousandth of the index), in exact arithmetic. libvpx's `RDCOST` weighs a rate in 1/512 bits
/// by `rdmult / 512` against a squared error in sixteenths of a squared sample, times 128. At 10
/// bits the error is of 10-bit samples, 16 times that of 8-bit ones, and this weight is too; libvpx
/// divides both by 16.
pub fn rdmult(base_q_idx: u8, profile: Profile) -> u32 {
    let [dc_steps, _] = steps(profile);
    let q = u64::from(lookup(dc_steps, usize::from(base_q_idx)).unsigned_abs());
    u32::try_from(q * q * (4150 + u64::from(base_q_idx)) / 1000).unwrap_or(u32::MAX)
}

/// The weight of a bit against a sum of absolute differences at `base_q_idx` in a frame of
/// `profile`, libvpx's `sad_per_bit16lut` (`init_me_luts_bd`: `0.0418 * q + 2.4107`, truncated, `q`
/// the AC step over 4 in 8-bit samples), in exact arithmetic. At 10 bits the differences are of
/// 10-bit samples, 4 times those of 8-bit ones, and this weight is too; libvpx divides the
/// differences by 4 instead.
pub fn sad_per_bit(base_q_idx: u8, profile: Profile) -> u32 {
    let [_, ac_steps] = steps(profile);
    let q = lookup(ac_steps, usize::from(base_q_idx)).unsigned_abs();
    let scale = 1 << (profile.bit_depth() - 8);
    (418 * q + 96_428 * scale) / (40_000 * scale) * scale
}

/// The loop filter level for a frame of `profile` at `base_q_idx`: libvpx's realtime rule
/// (`vp9_pick_filter_level`, `LPF_PICK_FROM_Q`), a linear fit of the level its search found to the
/// AC step, 4 lower on key frames, and three quarters of it on P frames (D307; libvpx's realtime
/// mode with cyclic refresh takes five eighths). Moving text stays sharper under the lighter
/// filter and predicts the next frame better: at constant bitrates desktop content took 3.7% fewer
/// bits for the same quality, panning and scrolling text 17%, games 0.5%; stronger levels lost.
pub fn filter_level(base_q_idx: u8, key_frame: bool, profile: Profile) -> u8 {
    let [_, ac_steps] = steps(profile);
    // The fit's offset and its scale by bit depth, as libvpx rounds them.
    let (offset, shift) = match profile {
        Profile::Zero => (1_015_158, 18),
        Profile::Two => (4_060_632, 20),
    };
    let step = lookup(ac_steps, usize::from(base_q_idx));
    let guess = (step * 20723 + offset + (1 << (shift - 1))) >> shift;
    let guess = if key_frame {
        guess - 4
    } else {
        (3 * guess) >> 2
    };
    u8::try_from(guess.clamp(0, 63)).unwrap_or(0)
}

/// The cost of coding `bit` with `prob`, the probability of a 0 (libvpx's `vp9_cost_bit`).
pub fn bit(prob: Prob, bit: bool) -> u32 {
    let p = if bit {
        256 - usize::from(prob)
    } else {
        usize::from(prob)
    };
    PROB_COST.get(p).map_or(0, |&c| u32::from(c))
}

/// The cost of each leaf of `tree`, numbered from 0.
fn leaves<const N: usize>(tree: &[i8], probs: &[Prob]) -> [u32; N] {
    let mut costs = [0; N];
    for (cost, leaf) in costs.iter_mut().zip(0u8..) {
        *cost = tree_cost(tree, probs, leaf);
    }
    costs
}

/// Each inter mode's cost, indexed as [`crate::modes::InterMode`].
pub fn inter_modes(probs: &[Prob; 3]) -> [u32; 4] {
    leaves(&INTER_MODE_TREE, probs)
}

/// Each intra mode's cost, indexed as [`crate::modes::IntraMode`].
pub fn intra_modes(probs: &[Prob; 9]) -> [u32; 10] {
    leaves(&INTRA_MODE_TREE, probs)
}

/// Each motion vector joint's cost: neither component nonzero, the column, the row, both.
pub fn mv_joints(probs: &[Prob; 3]) -> [u32; 4] {
    leaves(&MV_JOINT_TREE, probs)
}

/// Each magnitude class's cost, for a motion vector component.
pub fn mv_classes(probs: &[Prob; 10]) -> [u32; 11] {
    leaves(&MV_CLASS_TREE, probs)
}

/// The cost of each value of a motion vector component's two fractional bits.
pub fn mv_fractions(probs: &[Prob; 3]) -> [u32; 4] {
    leaves(&MV_FR_TREE, probs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bool_coder::BoolWriter;
    use crate::modes::write_tree;
    use crate::probs::{FrameContext, Table};
    use crate::sink::Coder;

    #[test]
    fn the_table_is_its_formula() {
        for (p, &cost) in PROB_COST.iter().enumerate().skip(1) {
            let bits = -(f64::from(u32::try_from(p).unwrap()) / 256.0).log2() * 512.0;
            assert!((bits.round() - f64::from(cost)).abs() < 1e-9, "{p}");
        }
        assert_eq!(PROB_COST[0], PROB_COST[1]);
        assert_eq!(bit(128, false), 512);
        assert_eq!(bit(64, true), bit(192, false));
    }

    #[test]
    fn lambdas_are_libvpxs() {
        // DC step 93 and AC step 112 at index 100.
        assert_eq!(rdmult(100, Profile::Zero), 93 * 93 * 4250 / 1000);
        assert_eq!(sad_per_bit(100, Profile::Zero), 3);
        assert_eq!(sad_per_bit(255, Profile::Zero), 21);
        assert_eq!(rdmult(0, Profile::Zero), 4 * 4 * 4150 / 1000);
        // At 10 bits, DC steps 369 and 5347 and AC steps 441 and 7312 at indices 100 and 255.
        assert_eq!(rdmult(100, Profile::Two), 369 * 369 * 4250 / 1000);
        assert_eq!(rdmult(255, Profile::Two), 125_940_751);
        assert_eq!(sad_per_bit(100, Profile::Two), 4 * 3);
        assert_eq!(sad_per_bit(255, Profile::Two), 4 * 21);
    }

    /// Where the 10-bit steps are 4 times the 8-bit ones, within 2% from index 100 up, the weights
    /// are the 8-bit ones on the scale of 10-bit differences and squared errors.
    #[test]
    fn weights_at_10_bits_are_those_of_8_on_its_samples_scale() {
        for q in 100..=255u8 {
            let [eight, ten] = [Profile::Zero, Profile::Two].map(|p| f64::from(rdmult(q, p)));
            assert!((ten / (16.0 * eight) - 1.0).abs() < 0.03, "rdmult at {q}");
            let [eight, ten] = [Profile::Zero, Profile::Two].map(|p| sad_per_bit(q, p));
            assert!(
                ten.abs_diff(4 * eight) <= 4,
                "sad_per_bit at {q}: {eight}, {ten}"
            );
        }
    }

    #[test]
    fn filter_levels_follow_libvpxs_fit() {
        // libvpx's realtime stream at q 100 carried 9 on its key frame and 13 on P frames, of which
        // P frames here take three quarters.
        assert_eq!(filter_level(100, true, Profile::Zero), 9);
        assert_eq!(filter_level(100, false, Profile::Zero), 9);
        assert_eq!(filter_level(0, true, Profile::Zero), 0);
        assert_eq!(filter_level(0, false, Profile::Zero), 3);
        assert_eq!(filter_level(255, false, Profile::Zero), 63);
        // libvpx's 10-bit fit: 13 at AC step 441, index 100's. From there up, the 8-bit levels.
        assert_eq!(filter_level(100, true, Profile::Two), 9);
        assert_eq!(filter_level(100, false, Profile::Two), 9);
        assert_eq!(filter_level(255, false, Profile::Two), 63);
        for q in 100..=255 {
            let [eight, ten] = [Profile::Zero, Profile::Two].map(|p| filter_level(q, false, p));
            assert!(ten.abs_diff(eight) <= 1, "{q}: {eight}, {ten}");
        }
    }

    #[test]
    fn leaf_costs_follow_the_coded_path() {
        // ZEROMV is one bit, NEARESTMV two, NEARMV and NEWMV three.
        assert_eq!(inter_modes(&[128; 3]), [1024, 1536, 512, 1536]);
        let probs: [Prob; 10] = [200, 30, 128, 1, 255, 77, 140, 9, 250, 60];
        for (costs, n) in [
            (&inter_modes(&[200, 30, 128])[..], 4),
            (
                &intra_modes(&[200, 30, 128, 1, 255, 77, 140, 9, 250])[..],
                10,
            ),
            (&mv_joints(&[9, 250, 60])[..], 4),
            (&mv_classes(&probs)[..], 11),
            (&mv_fractions(&[77, 140, 9])[..], 4),
        ] {
            // The leaves' probabilities sum to 1, within the table's rounding.
            let total: f64 = costs.iter().map(|&c| (-f64::from(c) / 512.0).exp2()).sum();
            assert!((total - 1.0).abs() < 0.01, "{n} leaves: {total}");
        }
    }

    #[test]
    fn costs_estimate_the_coded_size() {
        // Many leaves of the class tree, coded: the bytes they take are what their costs add up to.
        // The coder splits its range with 8-bit precision, which the costs model only roughly at
        // the extreme probabilities, so these are moderate.
        let probs: [Prob; 10] = [180, 90, 128, 60, 200, 77, 140, 110, 150, 60];
        let costs = mv_classes(&probs);
        let mut buf = std::vec![0u8; 1 << 16];
        let mut w = BoolWriter::new(&mut buf);
        let table = Table::new(&FrameContext::DEFAULT);
        let mut coder = Coder {
            w: &mut w,
            table: &table,
        };
        let mut total = 0u32;
        let mut x = 12345u32;
        for _ in 0..20000 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let leaf = u8::try_from((x >> 16) % 11).unwrap();
            write_tree(&mut coder, &MV_CLASS_TREE, &probs, leaf);
            total += costs[usize::from(leaf)];
        }
        let bytes = f64::from(u32::try_from(w.finish().unwrap()).unwrap());
        let estimate = f64::from(total) / 512.0 / 8.0;
        assert!(
            (bytes / estimate - 1.0).abs() < 0.01,
            "{bytes} bytes, {estimate} estimated"
        );
    }
}
