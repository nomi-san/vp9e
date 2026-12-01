//! The probabilities a frame codes its symbols with (the "frame context"), and the defaults that
//! key frames and error-resilient frames start from.

use crate::bool_coder::Prob;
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
