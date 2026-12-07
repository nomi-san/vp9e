//! The probabilities a frame codes its symbols with (the "frame context"), and the defaults that
//! key frames and error-resilient frames start from; and the same probabilities by slot, as the
//! tiles are coded with them.

use crate::bool_coder::Prob;
use crate::tables::token::PARETO8_FULL;
use crate::tables::{coef, mode, mv};

/// Coefficient probabilities of one transform size, `[plane type][is inter][band][context][node]`.
pub type CoefProbs = [[[[[Prob; 3]; 6]; 6]; 2]; 2];

/// One motion vector component's probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvComponentProbs {
    pub sign: Prob,
    pub classes: [Prob; 10],
    pub class0: [Prob; 1],
    pub bits: [Prob; 10],
    pub class0_fp: [[Prob; 3]; 2],
    pub fp: [Prob; 3],
    pub class0_hp: Prob,
    pub hp: Prob,
}

/// Motion vector probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvProbs {
    pub joints: [Prob; 3],
    /// Vertical, then horizontal.
    pub comps: [MvComponentProbs; 2],
}

/// Every probability the compressed header can update and the tiles code with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameContext {
    /// Transform sizes, `[context][node]`, by the largest size allowed.
    pub tx_8x8: [[Prob; 1]; 2],
    pub tx_16x16: [[Prob; 2]; 2],
    pub tx_32x32: [[Prob; 3]; 2],
    /// Coefficients, by transform size from 4x4.
    pub coef: [CoefProbs; 4],
    pub skip: [Prob; 3],
    pub inter_mode: [[Prob; 3]; 7],
    pub interp_filter: [[Prob; 2]; 4],
    pub is_inter: [Prob; 4],
    pub comp_mode: [Prob; 5],
    pub single_ref: [[Prob; 2]; 5],
    pub comp_ref: [Prob; 5],
    /// Intra luma modes on inter frames, by block size group.
    pub y_mode: [[Prob; 9]; 4],
    /// Intra chroma modes on inter frames, by luma mode.
    pub uv_mode: [[Prob; 9]; 10],
    /// Partitions on inter frames.
    pub partition: [[Prob; 3]; 16],
    pub mv: MvProbs,
}

impl FrameContext {
    /// The context every key frame and error-resilient frame starts from.
    pub const DEFAULT: Self = Self {
        tx_8x8: mode::DEFAULT_TX_8X8_PROBS,
        tx_16x16: mode::DEFAULT_TX_16X16_PROBS,
        tx_32x32: mode::DEFAULT_TX_32X32_PROBS,
        coef: [
            coef::DEFAULT_COEF_PROBS_4X4,
            coef::DEFAULT_COEF_PROBS_8X8,
            coef::DEFAULT_COEF_PROBS_16X16,
            coef::DEFAULT_COEF_PROBS_32X32,
        ],
        skip: mode::DEFAULT_SKIP_PROBS,
        inter_mode: mode::DEFAULT_INTER_MODE_PROBS,
        interp_filter: mode::DEFAULT_INTERP_FILTER_PROBS,
        is_inter: mode::DEFAULT_IS_INTER_PROBS,
        comp_mode: mode::DEFAULT_COMP_MODE_PROBS,
        single_ref: mode::DEFAULT_SINGLE_REF_PROBS,
        comp_ref: mode::DEFAULT_COMP_REF_PROBS,
        y_mode: mode::DEFAULT_Y_MODE_PROBS,
        uv_mode: mode::DEFAULT_UV_MODE_PROBS,
        partition: mode::DEFAULT_PARTITION_PROBS,
        mv: default_mv(),
    };
}

/// The numbering of every probability a frame's compressed header can update, and of each
/// coefficient context's Pareto tail, which follows its pivot (node 2): a frame's [`Table`] and
/// [`crate::updates::Counts`] hold one entry per slot. The GPU kernels number them alike.
pub mod slot {
    /// Coefficients, [`COEF_NODES`] per context, `[tx size][plane type][is inter][band][context]`:
    /// node 0 says whether more coefficients follow, 1 whether the token is zero, 2 whether it is
    /// one (the pivot), 3 to 10 the rest of the token tree (the tail). Band 0's contexts 3 to 5
    /// are never coded.
    pub const COEF: usize = 0;
    pub const COEF_NODES: usize = 11;
    pub const SKIP: usize = COEF + 4 * 2 * 2 * 6 * 6 * COEF_NODES;
    pub const IS_INTER: usize = SKIP + 3;
    /// `[context][node]`.
    pub const SINGLE_REF: usize = IS_INTER + 4;
    /// `[context][node]`.
    pub const INTER_MODE: usize = SINGLE_REF + 5 * 2;
    /// Inter frames' luma modes, `[size group][node]`.
    pub const Y_MODE: usize = INTER_MODE + 7 * 3;
    /// Inter frames' partitions, `[context][node]`.
    pub const PARTITION: usize = Y_MODE + 4 * 9;
    pub const MV_JOINTS: usize = PARTITION + 16 * 3;
    /// Each motion vector component's, vertical first, [`MV_COMPONENT`] apart, at these offsets.
    pub const MV: usize = MV_JOINTS + 3;
    pub const MV_COMPONENT: usize = 33;
    pub const MV_SIGN: usize = 0;
    pub const MV_CLASSES: usize = 1;
    pub const MV_CLASS0: usize = 11;
    pub const MV_BITS: usize = 12;
    /// `[integer][node]`.
    pub const MV_CLASS0_FP: usize = 22;
    pub const MV_FP: usize = 28;
    pub const MV_CLASS0_HP: usize = 31;
    pub const MV_HP: usize = 32;
    /// Transform sizes under TX_MODE_SELECT, the compressed header's order: blocks whose largest
    /// is 8x8, then 16x16, then 32x32, each `[context][node]` (1, 2 and 3 nodes).
    pub const TX: usize = MV + 2 * MV_COMPONENT;
    pub const TX_16X16: usize = TX + 2;
    pub const TX_32X32: usize = TX_16X16 + 4;
    pub const COUNT: usize = TX_32X32 + 6;

    /// The first slot (node 0) of a coefficient context.
    pub const fn coef(tx: usize, plane: usize, inter: usize, band: usize, ctx: usize) -> usize {
        COEF + ((((tx * 2 + plane) * 2 + inter) * 6 + band) * 6 + ctx) * COEF_NODES
    }

    /// The first slot of a motion vector component's probabilities, 0 vertical.
    pub const fn mv(component: usize) -> usize {
        MV + component * MV_COMPONENT
    }
}

/// A frame's probabilities by [`slot`], as its tiles are coded with them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table(pub [Prob; slot::COUNT]);

impl Table {
    /// The probabilities of `context`, each coefficient context's tail from the Pareto table row
    /// of its pivot (`vp9_model_to_full_probs`). Band 0's padding contexts, whose probabilities
    /// are 0, stay 0.
    pub fn new(context: &FrameContext) -> Self {
        let mut table = [0; slot::COUNT];
        let mut put = |at: usize, probs: &[Prob]| {
            for (to, &p) in table.iter_mut().skip(at).zip(probs) {
                *to = p;
            }
        };
        for (tx, size) in context.coef.iter().enumerate() {
            for (plane, refs) in size.iter().enumerate() {
                for (inter, bands) in refs.iter().enumerate() {
                    for (band, contexts) in bands.iter().enumerate() {
                        for (ctx, &nodes) in contexts.iter().enumerate() {
                            let at = slot::coef(tx, plane, inter, band, ctx);
                            put(at, &nodes);
                            let tail = usize::from(nodes[2])
                                .checked_sub(1)
                                .and_then(|row| PARETO8_FULL.get(row));
                            if let Some(tail) = tail {
                                put(at + 3, tail);
                            }
                        }
                    }
                }
            }
        }
        put(slot::SKIP, &context.skip);
        put(slot::IS_INTER, &context.is_inter);
        for (ctx, nodes) in context.single_ref.iter().enumerate() {
            put(slot::SINGLE_REF + 2 * ctx, nodes);
        }
        for (ctx, nodes) in context.inter_mode.iter().enumerate() {
            put(slot::INTER_MODE + 3 * ctx, nodes);
        }
        for (group, nodes) in context.y_mode.iter().enumerate() {
            put(slot::Y_MODE + 9 * group, nodes);
        }
        for (ctx, nodes) in context.partition.iter().enumerate() {
            put(slot::PARTITION + 3 * ctx, nodes);
        }
        put(slot::MV_JOINTS, &context.mv.joints);
        for (component, p) in context.mv.comps.iter().enumerate() {
            let at = slot::mv(component);
            put(at + slot::MV_SIGN, &[p.sign]);
            put(at + slot::MV_CLASSES, &p.classes);
            put(at + slot::MV_CLASS0, &p.class0);
            put(at + slot::MV_BITS, &p.bits);
            put(at + slot::MV_CLASS0_FP, &p.class0_fp[0]);
            put(at + slot::MV_CLASS0_FP + 3, &p.class0_fp[1]);
            put(at + slot::MV_FP, &p.fp);
            put(at + slot::MV_CLASS0_HP, &[p.class0_hp]);
            put(at + slot::MV_HP, &[p.hp]);
        }
        for (ctx, nodes) in context.tx_8x8.iter().enumerate() {
            put(slot::TX + ctx, nodes);
        }
        for (ctx, nodes) in context.tx_16x16.iter().enumerate() {
            put(slot::TX_16X16 + 2 * ctx, nodes);
        }
        for (ctx, nodes) in context.tx_32x32.iter().enumerate() {
            put(slot::TX_32X32 + 3 * ctx, nodes);
        }
        Self(table)
    }

    /// The probability in `slot`.
    pub fn get(&self, slot: usize) -> Prob {
        debug_assert!(slot < slot::COUNT, "slot {slot}");
        self.0.get(slot).copied().unwrap_or(128)
    }
}

const fn default_mv() -> MvProbs {
    let [sign0, sign1] = mv::DEFAULT_MV_SIGN_PROBS;
    let [classes0, classes1] = mv::DEFAULT_MV_CLASS_PROBS;
    let [class00, class01] = mv::DEFAULT_MV_CLASS0_PROBS;
    let [bits0, bits1] = mv::DEFAULT_MV_BITS_PROBS;
    let [class0_fp0, class0_fp1] = mv::DEFAULT_MV_CLASS0_FP_PROBS;
    let [fp0, fp1] = mv::DEFAULT_MV_FP_PROBS;
    let [class0_hp0, class0_hp1] = mv::DEFAULT_MV_CLASS0_HP_PROBS;
    let [hp0, hp1] = mv::DEFAULT_MV_HP_PROBS;
    MvProbs {
        joints: mv::DEFAULT_MV_JOINT_PROBS,
        comps: [
            MvComponentProbs {
                sign: sign0,
                classes: classes0,
                class0: class00,
                bits: bits0,
                class0_fp: class0_fp0,
                fp: fp0,
                class0_hp: class0_hp0,
                hp: hp0,
            },
            MvComponentProbs {
                sign: sign1,
                classes: classes1,
                class0: class01,
                bits: bits1,
                class0_fp: class0_fp1,
                fp: fp1,
                class0_hp: class0_hp1,
                hp: hp1,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_probabilities_are_valid_and_spot_check_against_libvpx() {
        let fc = FrameContext::DEFAULT;
        // Band 0 has three contexts; the other three are padding that is never read.
        let band0_ok = fc.coef.iter().flatten().flatten().all(|band| {
            band.iter().enumerate().all(|(band_index, contexts)| {
                contexts.iter().enumerate().all(|(ctx, nodes)| {
                    let padding = band_index == 0 && ctx >= 3;
                    nodes.iter().all(|&p| if padding { p == 0 } else { p != 0 })
                })
            })
        });
        assert!(band0_ok);
        assert_eq!(fc.coef[0][0][0][0][0], [195, 29, 183]);
        assert_eq!(fc.skip, [192, 128, 64]);
        assert_eq!(fc.tx_8x8, [[100], [66]]);
        assert_eq!(fc.mv.joints, [32, 64, 96]);
        assert_eq!(fc.mv.comps[0].classes[0], 224);
        assert_eq!(fc.mv.comps[1].classes[0], 216);
        assert_eq!(fc.mv.comps[0].class0_hp, 160);
    }
}
