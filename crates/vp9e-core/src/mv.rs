//! Motion vector coding (specification 6.4.19 and 6.4.20; libvpx's `vp9_encode_mv` and
//! `encode_mv_component`, vp9/encoder/vp9_encodemv.c): the difference of a NEWMV vector from its
//! reference, as a joint, then each nonzero component's sign, magnitude class, integer bits, two
//! fractional bits and, where coded, an eighth-sample bit.

use crate::bool_coder::BoolWriter;
use crate::modes::{MV_CLASS_TREE, MV_FR_TREE, MV_JOINT_TREE, Mv, write_tree};
use crate::probs::{MvComponentProbs, MvProbs};
use crate::{WriteError, check};

/// The largest magnitude a component of a difference can have: class 10's largest offset, plus 1.
const MAX_MAGNITUDE: u32 = 1 << 14;

/// Codes `diff`. With `use_hp` false the decoder takes each eighth-sample bit as 1, so every
/// nonzero component must then be even.
pub(crate) fn write_mv(
    w: &mut BoolWriter<'_>,
    diff: Mv,
    probs: &MvProbs,
    use_hp: bool,
) -> Result<(), WriteError> {
    let joint = u8::from(diff.col != 0) | (u8::from(diff.row != 0) << 1);
    write_tree(w, &MV_JOINT_TREE, &probs.joints, joint);
    if diff.row != 0 {
        write_component(w, diff.row, &probs.comps[0], use_hp)?;
    }
    if diff.col != 0 {
        write_component(w, diff.col, &probs.comps[1], use_hp)?;
    }
    Ok(())
}

/// One nonzero component.
fn write_component(
    w: &mut BoolWriter<'_>,
    value: i16,
    probs: &MvComponentProbs,
    use_hp: bool,
) -> Result<(), WriteError> {
    let magnitude = i32::from(value).unsigned_abs();
    check(
        magnitude <= MAX_MAGNITUDE,
        WriteError::OutOfRange("motion vector difference"),
    )?;
    let z = magnitude - 1;
    // Class 0 covers 0..16, class c from 2 << (c + 2), up to class 10.
    let class = (1..=10u8).rev().find(|&c| z >= 2 << (c + 2)).unwrap_or(0);
    let offset = z - if class == 0 { 0 } else { 2 << (class + 2) };
    let [low, ..] = offset.to_le_bytes();
    let (integer, fraction, hp) = (offset >> 3, (low >> 1) & 3, low & 1);
    w.write(value < 0, probs.sign);
    write_tree(w, &MV_CLASS_TREE, &probs.classes, class);
    if class == 0 {
        w.write(integer == 1, probs.class0[0]);
        let fp = probs
            .class0_fp
            .get(integer as usize)
            .ok_or(WriteError::OutOfRange("motion vector difference"))?;
        write_tree(w, &MV_FR_TREE, fp, fraction);
    } else {
        for (i, &prob) in probs.bits.iter().enumerate().take(usize::from(class)) {
            w.write((integer >> i) & 1 == 1, prob);
        }
        write_tree(w, &MV_FR_TREE, &probs.fp, fraction);
    }
    if use_hp {
        w.write(
            hp == 1,
            if class == 0 {
                probs.class0_hp
            } else {
                probs.hp
            },
        );
    } else {
        check(
            hp == 1,
            WriteError::Inconsistent(
                "an eighth-sample motion vector difference without high precision",
            ),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bool_coder::tests::SpecDecoder;
    use crate::probs::FrameContext;
    use crate::test_rng::Rng;

    fn read_tree(d: &mut SpecDecoder<'_>, tree: &[i8], probs: &[u8]) -> u32 {
        let mut i = 0usize;
        loop {
            let bit = d.read(probs[i / 2]);
            let next = tree[i + usize::from(bit)];
            if next <= 0 {
                return u32::from(next.unsigned_abs());
            }
            i = usize::from(next.unsigned_abs());
        }
    }

    /// The specification's `read_mv_component`.
    fn read_component(d: &mut SpecDecoder<'_>, probs: &MvComponentProbs, use_hp: bool) -> i32 {
        let sign = d.read(probs.sign);
        let class = read_tree(d, &MV_CLASS_TREE, &probs.classes);
        let magnitude = if class == 0 {
            let bit = u32::from(d.read(probs.class0[0]));
            let fr = read_tree(d, &MV_FR_TREE, &probs.class0_fp[bit as usize]);
            let hp = if use_hp {
                u32::from(d.read(probs.class0_hp))
            } else {
                1
            };
            ((bit << 3) | (fr << 1) | hp) + 1
        } else {
            let mut integer = 0;
            for i in 0..class {
                integer |= u32::from(d.read(probs.bits[i as usize])) << i;
            }
            let fr = read_tree(d, &MV_FR_TREE, &probs.fp);
            let hp = if use_hp {
                u32::from(d.read(probs.hp))
            } else {
                1
            };
            (2 << (class + 2)) + ((integer << 3) | (fr << 1) | hp) + 1
        };
        let magnitude = i32::try_from(magnitude).unwrap();
        if sign { -magnitude } else { magnitude }
    }

    /// The specification's `read_mv`, returning the difference.
    fn read_mv(d: &mut SpecDecoder<'_>, probs: &MvProbs, use_hp: bool) -> (i32, i32) {
        let joint = read_tree(d, &MV_JOINT_TREE, &probs.joints);
        let row = if joint >= 2 {
            read_component(d, &probs.comps[0], use_hp)
        } else {
            0
        };
        let col = if joint & 1 == 1 {
            read_component(d, &probs.comps[1], use_hp)
        } else {
            0
        };
        (row, col)
    }

    #[test]
    fn differences_read_back_through_the_specification() {
        let probs = FrameContext::DEFAULT.mv;
        let mut rng = Rng::new(0x6d76);
        let mut diffs = std::vec::Vec::new();
        for _ in 0..2000 {
            // Every class: magnitudes spread over 1..=16384 on a log scale, and zeros.
            let component = |rng: &mut Rng| -> i16 {
                if rng.below(5) == 0 {
                    return 0;
                }
                let bits = rng.below(15) as u32;
                let magnitude = 1 + (rng.below(1 << bits) as i32).min((1 << 14) - 1);
                let value = if rng.below(2) == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                i16::try_from(value).unwrap()
            };
            diffs.push(Mv {
                row: component(&mut rng),
                col: component(&mut rng),
            });
        }
        diffs.push(Mv {
            row: 1 << 14,
            col: -(1 << 14),
        });
        for use_hp in [true, false] {
            let mut buf = std::vec![0u8; 1 << 16];
            let mut w = BoolWriter::new(&mut buf);
            let mut written = std::vec::Vec::new();
            for &diff in &diffs {
                // Without high precision only even differences are codable.
                let diff = if use_hp {
                    diff
                } else {
                    Mv {
                        row: diff.row & !1,
                        col: diff.col & !1,
                    }
                };
                write_mv(&mut w, diff, &probs, use_hp).unwrap();
                written.push(diff);
            }
            let len = w.finish().unwrap();
            let mut d = SpecDecoder::new(&buf[..len]);
            for diff in written {
                let (row, col) = read_mv(&mut d, &probs, use_hp);
                assert_eq!((row, col), (i32::from(diff.row), i32::from(diff.col)));
            }
        }
    }

    #[test]
    fn odd_differences_need_high_precision() {
        let mut buf = [0u8; 64];
        let mut w = BoolWriter::new(&mut buf);
        let probs = FrameContext::DEFAULT.mv;
        assert!(matches!(
            write_mv(&mut w, Mv { row: 3, col: 0 }, &probs, false),
            Err(WriteError::Inconsistent(_))
        ));
        assert!(write_mv(&mut w, Mv { row: 4, col: -2 }, &probs, false).is_ok());
    }
}
