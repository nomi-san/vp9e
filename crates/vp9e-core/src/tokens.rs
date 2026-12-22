//! Coefficient tokens (specification 6.4.24 and 9.3): one transform block's levels in scan
//! order, each as a token with its context, extra bits and sign, ended by an end-of-block flag.
//! Follows libvpx's `tokenize_b` and `pack_mb_tokens` (vp9/encoder/vp9_tokenize.c,
//! vp9/encoder/vp9_bitstream.c).

use crate::block::{TxSize, TxType};
use crate::bool_coder::Prob;
use crate::header::Profile;
use crate::modes::{tree_bits, write_tree_at};
use crate::probs::slot;
use crate::sink::Sink;
use crate::tables::{scan, token};
use crate::{WriteError, check};

const ZERO_TOKEN: u8 = 0;
const CATEGORY6_TOKEN: u8 = 10;

/// The token tree (`token_tree`), from ZERO_TOKEN (0) to DCT_VAL_CATEGORY6 (10).
const TOKEN_TREE: [i8; 20] = [
    0, 2, -1, 4, 6, 10, -2, 8, -3, -4, 12, 14, -5, -6, 16, 18, -7, -8, -9, -10,
];

/// The smallest magnitude of each token from DCT_VAL_CATEGORY1 on, then its extra bits and their
/// probabilities, in a frame of `profile`: DCT_VAL_CATEGORY6 takes 14 extra bits at 8 bits, and
/// two more above them at 10 (the specification's `high_bit`).
fn categories(profile: Profile) -> [(u32, &'static [Prob]); 6] {
    let category6: &[Prob] = match profile {
        Profile::Zero => &token::CAT6_PROBS,
        Profile::Two => &token::CAT6_PROBS_HIGH12[2..],
    };
    [
        (5, &token::CAT1_PROBS),
        (7, &token::CAT2_PROBS),
        (11, &token::CAT3_PROBS),
        (19, &token::CAT4_PROBS),
        (35, &token::CAT5_PROBS),
        (67, category6),
    ]
}

/// The largest magnitude a level can have in a frame of `profile`: DCT_VAL_CATEGORY6 with every
/// extra bit set.
pub const fn max_level(profile: Profile) -> u32 {
    67 + (1 << (profile.bit_depth() + 6)) - 1
}

/// A scan order and, for each position in it, the two earlier positions whose tokens give its
/// context.
#[derive(Debug, Clone, Copy)]
pub struct Scan {
    /// The raster position of each place in the scan.
    pub order: &'static [u16],
    pub(crate) neighbors: &'static [u16],
}

/// The scan of a transform block (the specification's `get_scan`).
pub fn scan(size: TxSize, tx_type: TxType) -> Scan {
    use scan::*;
    let (order, neighbors): (&'static [u16], &'static [u16]) = match (size, tx_type) {
        (TxSize::Tx4x4, TxType::AdstDct) => (&ROW_SCAN_4X4, &ROW_SCAN_4X4_NEIGHBORS),
        (TxSize::Tx4x4, TxType::DctAdst) => (&COL_SCAN_4X4, &COL_SCAN_4X4_NEIGHBORS),
        (TxSize::Tx4x4, _) => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NEIGHBORS),
        (TxSize::Tx8x8, TxType::AdstDct) => (&ROW_SCAN_8X8, &ROW_SCAN_8X8_NEIGHBORS),
        (TxSize::Tx8x8, TxType::DctAdst) => (&COL_SCAN_8X8, &COL_SCAN_8X8_NEIGHBORS),
        (TxSize::Tx8x8, _) => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NEIGHBORS),
        (TxSize::Tx16x16, TxType::AdstDct) => (&ROW_SCAN_16X16, &ROW_SCAN_16X16_NEIGHBORS),
        (TxSize::Tx16x16, TxType::DctAdst) => (&COL_SCAN_16X16, &COL_SCAN_16X16_NEIGHBORS),
        (TxSize::Tx16x16, _) => (&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NEIGHBORS),
        (TxSize::Tx32x32, _) => (&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32_NEIGHBORS),
    };
    Scan { order, neighbors }
}

/// The token of a level's magnitude.
fn token_of(magnitude: u32) -> u8 {
    match magnitude {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5..=6 => 5,
        7..=10 => 6,
        11..=18 => 7,
        19..=34 => 8,
        35..=66 => 9,
        _ => CATEGORY6_TOKEN,
    }
}

fn entry<T>(table: &[T], index: usize) -> Result<&T, WriteError> {
    table
        .get(index)
        .ok_or(WriteError::Inconsistent("table index out of range"))
}

/// How many bool symbols [`write_tokens`] codes for a transform block of a frame of `profile`
/// whose levels are `levels` in raster order: for each place in the scan before the end of block,
/// the "more coefficients" flag unless the level before is zero, the token's path through the
/// tree, a category's extra bits and the sign of a nonzero level; then one "no more coefficients"
/// flag if the end of block falls short of the block's last place.
pub fn token_symbols(size: TxSize, tx_type: TxType, levels: &[i32], profile: Profile) -> usize {
    let order = scan(size, tx_type).order;
    let at = |c: usize| {
        order
            .get(c)
            .and_then(|&pos| levels.get(usize::from(pos)))
            .copied()
            .unwrap_or(0)
    };
    let eob = (0..order.len())
        .rev()
        .find(|&c| at(c) != 0)
        .map_or(0, |c| c + 1);
    let categories = categories(profile);
    let mut symbols = usize::from(eob < order.len());
    for c in 0..eob {
        let magnitude = at(c).unsigned_abs();
        let token = token_of(magnitude);
        symbols += usize::from(c == 0 || at(c - 1) != 0) + tree_bits(&TOKEN_TREE, token);
        if let Some(category) = token.checked_sub(5) {
            symbols += categories
                .get(usize::from(category))
                .map_or(0, |c| c.1.len());
        }
        symbols += usize::from(magnitude != 0);
    }
    symbols
}

/// What the tokens of one transform block are coded with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TokenContext {
    /// The frame's.
    pub(crate) profile: Profile,
    pub(crate) size: TxSize,
    pub(crate) tx_type: TxType,
    /// Luma 0, chroma 1.
    pub(crate) plane_type: usize,
    pub(crate) inter: bool,
    /// 0, 1 or 2: how many of the transform blocks above and to the left have coefficients.
    pub(crate) ctx: usize,
}

/// Writes the tokens of one transform block, whose levels are `levels` in raster order, with the
/// frame's coefficient probabilities, and returns whether any level is nonzero.
pub(crate) fn write_tokens(
    w: &mut impl Sink,
    cx: &TokenContext,
    levels: &[i32],
) -> Result<bool, WriteError> {
    check(
        cx.ctx <= 2,
        WriteError::Inconsistent("a token context above 2"),
    )?;
    let scan = scan(cx.size, cx.tx_type);
    let count = scan.order.len();
    let at = |c: usize| -> Result<i32, WriteError> {
        let pos = *entry(scan.order, c)?;
        Ok(*entry(levels, usize::from(pos))?)
    };
    let mut eob = 0;
    for c in 0..count {
        if at(c)? != 0 {
            eob = c + 1;
        }
    }
    let bands: &[u8] = if cx.size == TxSize::Tx4x4 {
        &token::COEFBAND_4X4
    } else {
        &token::COEFBAND_8X8PLUS
    };
    let (categories, max_level) = (categories(cx.profile), max_level(cx.profile));
    // The energy class of the token coded at each raster position.
    let mut cache = [0u8; 32 * 32];
    let mut check_eob = true;
    for c in 0..=eob.min(count - 1) {
        let band = usize::from(*entry(bands, c)?);
        let ctx = if c == 0 {
            cx.ctx
        } else {
            let a = usize::from(*entry(scan.neighbors, 2 * c)?);
            let b = usize::from(*entry(scan.neighbors, 2 * c + 1)?);
            (1 + usize::from(*entry(&cache, a)?) + usize::from(*entry(&cache, b)?)) >> 1
        };
        let context = slot::coef(
            cx.size as usize,
            cx.plane_type,
            usize::from(cx.inter),
            band,
            ctx,
        );
        if c == eob {
            // The block ends before its last position: one "no more coefficients".
            w.slot(false, context);
            break;
        }
        if check_eob {
            w.slot(true, context);
        }
        let level = at(c)?;
        let magnitude = level.unsigned_abs();
        check(
            magnitude <= max_level,
            WriteError::OutOfRange("coefficient level"),
        )?;
        let token = token_of(magnitude);
        // The token tree's nodes are the context's from node 1 on: zero, one, then the tail.
        write_tree_at(w, &TOKEN_TREE, context + 1, token);
        *entry_mut(&mut cache, usize::from(*entry(scan.order, c)?))? =
            *entry(&token::ENERGY_CLASS, usize::from(token))?;
        if token == ZERO_TOKEN {
            check_eob = false;
            continue;
        }
        if token >= 5 {
            let (base, cat_probs) = *entry(&categories, usize::from(token - 5))?;
            let extra = magnitude - base;
            let bits = cat_probs.len();
            for (e, &p) in cat_probs.iter().enumerate() {
                w.fixed((extra >> (bits - 1 - e)) & 1 == 1, p);
            }
        }
        w.bit(level < 0);
        check_eob = true;
    }
    Ok(eob > 0)
}

fn entry_mut<T>(table: &mut [T], index: usize) -> Result<&mut T, WriteError> {
    table
        .get_mut(index)
        .ok_or(WriteError::Inconsistent("table index out of range"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bool_coder::BoolWriter;
    use crate::bool_coder::tests::SpecDecoder;
    use crate::probs::{FrameContext, Table};
    use crate::sink::Coder;
    use crate::test_rng::Rng;
    use std::vec::Vec;

    const TYPES: [TxType; 4] = [
        TxType::DctDct,
        TxType::AdstDct,
        TxType::DctAdst,
        TxType::AdstAdst,
    ];
    const SIZES: [TxSize; 4] = [
        TxSize::Tx4x4,
        TxSize::Tx8x8,
        TxSize::Tx16x16,
        TxSize::Tx32x32,
    ];
    const PROFILES: [Profile; 2] = [Profile::Zero, Profile::Two];

    /// The neighbors the specification derives for scan position `c` (the `nb` rule under the
    /// `more_coefs` probability).
    fn spec_neighbors(size: TxSize, tx_type: TxType, pos: usize, c: usize) -> [usize; 2] {
        if c == 0 {
            return [0, 0];
        }
        let n = size.width();
        let (i, j) = (pos / n, pos % n);
        let (above, left) = ((i.max(1) - 1) * n + j, i * n + j.max(1) - 1);
        let tx_type = if size == TxSize::Tx32x32 {
            TxType::DctDct
        } else {
            tx_type
        };
        match (i > 0, j > 0) {
            (true, true) => match tx_type {
                TxType::DctAdst => [above, above],
                TxType::AdstDct => [left, left],
                _ => [above, left],
            },
            (true, false) => [above, above],
            _ => [left, left],
        }
    }

    #[test]
    fn neighbor_tables_follow_the_specification_rule() {
        for size in SIZES {
            for tx_type in TYPES {
                let scan = scan(size, tx_type);
                for (c, &pos) in scan.order.iter().enumerate() {
                    let mut table = [
                        usize::from(scan.neighbors[2 * c]),
                        usize::from(scan.neighbors[2 * c + 1]),
                    ];
                    let mut rule = spec_neighbors(size, tx_type, usize::from(pos), c);
                    table.sort_unstable();
                    rule.sort_unstable();
                    assert_eq!(table, rule, "{size:?} {tx_type:?} position {c}");
                }
            }
        }
    }

    /// A context reads only places the scan has passed, so a coder that keeps the energy class of
    /// every token it codes needs no clearing between transform blocks.
    #[test]
    fn contexts_read_only_earlier_places() {
        for size in SIZES {
            for tx_type in TYPES {
                let scan = scan(size, tx_type);
                for c in 1..scan.order.len() {
                    for neighbor in &scan.neighbors[2 * c..2 * c + 2] {
                        assert!(
                            scan.order[..c].contains(neighbor),
                            "{size:?} {tx_type:?} place {c}"
                        );
                    }
                }
            }
        }
    }

    /// Every coefficient probability the tiles read at random, so that each is read only where
    /// it belongs; band 0's padding contexts stay 0.
    fn random_coef(rng: &mut Rng) -> FrameContext {
        let mut fc = FrameContext::DEFAULT;
        for size in &mut fc.coef {
            for bands in size.iter_mut().flatten() {
                for (band, contexts) in bands.iter_mut().enumerate() {
                    for nodes in contexts.iter_mut().take(if band == 0 { 3 } else { 6 }) {
                        *nodes = core::array::from_fn(|_| 1 + rng.below(255) as u8);
                    }
                }
            }
        }
        fc
    }

    /// Reads the tokens of one transform block back with the specification's syntax (6.4.24),
    /// with the probabilities of `fc`.
    fn read_tokens(d: &mut SpecDecoder<'_>, cx: &TokenContext, fc: &FrameContext) -> Vec<i32> {
        let scan = scan(cx.size, cx.tx_type);
        let n = scan.order.len();
        let mut levels = std::vec![0i32; n];
        let mut cache = std::vec![0u8; n];
        let bands: &[u8] = if cx.size == TxSize::Tx4x4 {
            &token::COEFBAND_4X4
        } else {
            &token::COEFBAND_8X8PLUS
        };
        let mut check_eob = true;
        for c in 0..n {
            let pos = usize::from(scan.order[c]);
            let band = usize::from(bands[c]);
            let ctx = if c == 0 {
                cx.ctx
            } else {
                let nb = spec_neighbors(cx.size, cx.tx_type, pos, c);
                (1 + usize::from(cache[nb[0]]) + usize::from(cache[nb[1]])) >> 1
            };
            let probs = fc.coef[cx.size as usize][cx.plane_type][usize::from(cx.inter)][band][ctx];
            if check_eob && !d.read(probs[0]) {
                break;
            }
            // The token tree, with pareto() for the nodes past the first two.
            let pareto = token::PARETO8_FULL[usize::from(probs[2]) - 1];
            let node_prob = |node: usize| match node {
                0 => probs[1],
                1 => probs[2],
                _ => pareto[node - 2],
            };
            let mut i = 0i32;
            let token = loop {
                let bit = d.read(node_prob(usize::try_from(i).unwrap() / 2));
                i = i32::from(TOKEN_TREE[usize::try_from(i).unwrap() + usize::from(bit)]);
                if i <= 0 {
                    break u8::try_from(-i).unwrap();
                }
            };
            cache[pos] = token::ENERGY_CLASS[usize::from(token)];
            if token == ZERO_TOKEN {
                check_eob = false;
                continue;
            }
            // The specification's extra_bits and cat_probs.
            let (mut magnitude, cat_probs): (u32, &[Prob]) = match token {
                5 => (5, &token::CAT1_PROBS),
                6 => (7, &token::CAT2_PROBS),
                7 => (11, &token::CAT3_PROBS),
                8 => (19, &token::CAT4_PROBS),
                9 => (35, &token::CAT5_PROBS),
                CATEGORY6_TOKEN => (67, &token::CAT6_PROBS),
                small => (u32::from(small), &[]),
            };
            if token == CATEGORY6_TOKEN {
                let bit_depth = cx.profile.bit_depth();
                for e in 0..bit_depth - 8 {
                    magnitude += u32::from(d.read(255)) << (5 + bit_depth - e);
                }
            }
            for (e, &p) in cat_probs.iter().enumerate() {
                magnitude += u32::from(d.read(p)) << (cat_probs.len() - 1 - e);
            }
            let sign = d.read(128);
            levels[pos] = if sign {
                -(magnitude as i32)
            } else {
                magnitude as i32
            };
            check_eob = true;
        }
        levels
    }

    /// The symbols of a block are as many as the specification's syntax reads back.
    #[test]
    fn token_symbols_counts_what_the_syntax_reads() {
        let fc = FrameContext::DEFAULT;
        let table = Table::new(&fc);
        let mut rng = Rng::new(0x7379_6d62);
        for (profile, size) in PROFILES.iter().flat_map(|&p| SIZES.map(|s| (p, s))) {
            for tx_type in TYPES {
                let n = size.width() * size.width();
                let mut buf = std::vec![0u8; 1 << 20];
                let mut w = BoolWriter::new(&mut buf);
                let mut coder = Coder {
                    w: &mut w,
                    table: &table,
                };
                let mut blocks = Vec::new();
                for _ in 0..40 {
                    let eob = rng.below(n as u64 + 1) as usize;
                    let levels: Vec<i32> = (0..n)
                        .map(|i| {
                            let magnitude = match rng.below(100) {
                                0..=39 => 0,
                                40..=89 => rng.below(5) as i32,
                                90..=97 => rng.below(70) as i32,
                                _ => rng.below(u64::from(max_level(profile)) + 1) as i32,
                            };
                            let magnitude = if i < eob { magnitude } else { 0 };
                            if rng.below(2) == 0 {
                                magnitude
                            } else {
                                -magnitude
                            }
                        })
                        .collect();
                    let cx = TokenContext {
                        profile,
                        size,
                        tx_type,
                        plane_type: 0,
                        inter: false,
                        ctx: rng.below(3) as usize,
                    };
                    write_tokens(&mut coder, &cx, &levels).unwrap();
                    blocks.push((cx, levels));
                }
                let len = w.finish().unwrap();
                let mut d = SpecDecoder::new(&buf[..len]);
                for (cx, levels) in &blocks {
                    let before = d.reads;
                    read_tokens(&mut d, cx, &fc);
                    assert_eq!(
                        d.reads - before,
                        token_symbols(size, tx_type, levels, profile),
                        "{profile:?} {size:?} {tx_type:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn random_blocks_read_back_with_the_specification_syntax() {
        let mut rng = Rng::new(0x746f_6b65);
        let fc = random_coef(&mut rng);
        let table = Table::new(&fc);
        for (profile, size) in PROFILES.iter().flat_map(|&p| SIZES.map(|s| (p, s))) {
            for tx_type in TYPES {
                for inter in [false, true] {
                    let n = size.width() * size.width();
                    let mut blocks = Vec::new();
                    let mut buf = std::vec![0u8; 1 << 20];
                    let mut w = BoolWriter::new(&mut buf);
                    let mut coder = Coder {
                        w: &mut w,
                        table: &table,
                    };
                    for _ in 0..40 {
                        // Mostly small levels, some zero runs, a few large ones, a short tail.
                        let eob = rng.below(n as u64 + 1) as usize;
                        let levels: Vec<i32> = (0..n)
                            .map(|i| {
                                let r = rng.below(100);
                                let magnitude = match r {
                                    0..=39 => 0,
                                    40..=89 => rng.below(5) as i32,
                                    90..=97 => rng.below(70) as i32,
                                    _ => rng.below(u64::from(max_level(profile)) + 1) as i32,
                                };
                                let magnitude = if i < eob { magnitude } else { 0 };
                                if rng.below(2) == 0 {
                                    magnitude
                                } else {
                                    -magnitude
                                }
                            })
                            .collect();
                        let cx = TokenContext {
                            profile,
                            size,
                            tx_type,
                            plane_type: usize::from(inter),
                            inter,
                            ctx: rng.below(3) as usize,
                        };
                        let nonzero = write_tokens(&mut coder, &cx, &levels).unwrap();
                        assert_eq!(nonzero, levels.iter().any(|&l| l != 0));
                        blocks.push((cx, levels));
                    }
                    let len = w.finish().unwrap();
                    let mut d = SpecDecoder::new(&buf[..len]);
                    for (cx, levels) in &blocks {
                        assert_eq!(
                            &read_tokens(&mut d, cx, &fc),
                            levels,
                            "{profile:?} {size:?} {tx_type:?}"
                        );
                    }
                }
            }
        }
    }
}
