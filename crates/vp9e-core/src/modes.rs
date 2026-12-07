//! Prediction modes, references, each block's decisions, and tree coding.
//!
//! The trees are the specification's (and libvpx's `vp9_*_tree`): pairs of entries, where a
//! positive entry is the index of the next pair and zero or a negative entry is a leaf, the
//! negated symbol.

use crate::block::{BlockSize, TxSize, TxType};
use crate::bool_coder::Prob;
use crate::sink::Sink;

/// Intra prediction modes, in libvpx's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntraMode {
    Dc,
    V,
    H,
    D45,
    D135,
    D117,
    D153,
    D207,
    D63,
    Tm,
}

impl IntraMode {
    /// The transform type the mode implies for luma (the specification's `mode2txfm_map`).
    pub const fn tx_type(self) -> TxType {
        match self {
            Self::Dc | Self::D45 => TxType::DctDct,
            Self::V | Self::D117 | Self::D63 => TxType::AdstDct,
            Self::H | Self::D153 | Self::D207 => TxType::DctAdst,
            Self::D135 | Self::Tm => TxType::AdstAdst,
        }
    }
}

/// The transform type of one transform block (the specification's `get_scan`): chroma, 32x32
/// and inter blocks use DCT_DCT, as do lossless 4x4 blocks; otherwise the luma mode decides.
pub const fn tx_type(
    plane: usize,
    tx_size: TxSize,
    lossless: bool,
    prediction: Prediction,
) -> TxType {
    match prediction {
        Prediction::Intra { y, .. }
            if plane == 0
                && !matches!(tx_size, TxSize::Tx32x32)
                && !(lossless && matches!(tx_size, TxSize::Tx4x4)) =>
        {
            y.tx_type()
        }
        _ => TxType::DctDct,
    }
}

/// Inter prediction modes, in libvpx's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterMode {
    /// The first motion vector candidate.
    Nearest,
    /// The second.
    Near,
    Zero,
    /// A coded motion vector, relative to the first candidate.
    New,
}

/// A motion vector, in eighths of a luma sample: rows down, columns right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub const ZERO: Self = Self { row: 0, col: 0 };
}

/// What a block predicts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefFrame {
    Intra,
    Last,
    Golden,
    AltRef,
}

/// How a block is predicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prediction {
    Intra {
        y: IntraMode,
        uv: IntraMode,
    },
    Inter {
        reference: RefFrame,
        mode: InterMode,
        /// The motion vector the block predicts with: coded for NEWMV, otherwise the one its
        /// mode implies.
        mv: Mv,
    },
}

/// One block's decisions. The mode-info grid holds a copy in every 8x8 cell the block covers,
/// as libvpx's does, because neighbors read their contexts from the cell beside them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockInfo {
    pub size: BlockSize,
    /// The block carries no residual.
    pub skip: bool,
    pub segment_id: u8,
    pub prediction: Prediction,
    /// The luma transform size: what the frame's mode sets ([`TxMode::tx_size`]), but under
    /// `Select` the block's own where it is intra or has residual.
    ///
    /// [`TxMode::tx_size`]: crate::compressed::TxMode::tx_size
    pub tx_size: TxSize,
}

impl BlockInfo {
    /// The luma mode neighbors see for context: inter blocks look like DC.
    pub(crate) fn context_mode(&self) -> IntraMode {
        match self.prediction {
            Prediction::Intra { y, .. } => y,
            Prediction::Inter { .. } => IntraMode::Dc,
        }
    }

    /// The block's reference, `Intra` for an intra block.
    pub fn reference(&self) -> RefFrame {
        match self.prediction {
            Prediction::Intra { .. } => RefFrame::Intra,
            Prediction::Inter { reference, .. } => reference,
        }
    }

    /// The block's motion vector; zero for an intra block.
    pub fn mv(&self) -> Mv {
        match self.prediction {
            Prediction::Intra { .. } => Mv::ZERO,
            Prediction::Inter { mv, .. } => mv,
        }
    }

    /// The luma mode as the specification numbers `y_mode`: the ten intra modes, then NEARESTMV,
    /// NEARMV, ZEROMV and NEWMV.
    pub(crate) fn y_mode(&self) -> usize {
        match self.prediction {
            Prediction::Intra { y, .. } => y as usize,
            Prediction::Inter { mode, .. } => 10 + mode as usize,
        }
    }
}

/// The intra mode tree.
pub(crate) const INTRA_MODE_TREE: [i8; 18] = [
    -(IntraMode::Dc as i8),
    2,
    -(IntraMode::Tm as i8),
    4,
    -(IntraMode::V as i8),
    6,
    8,
    12,
    -(IntraMode::H as i8),
    10,
    -(IntraMode::D135 as i8),
    -(IntraMode::D117 as i8),
    -(IntraMode::D45 as i8),
    14,
    -(IntraMode::D63 as i8),
    16,
    -(IntraMode::D153 as i8),
    -(IntraMode::D207 as i8),
];

/// The partition tree: NONE, HORZ, VERT, SPLIT.
pub(crate) const PARTITION_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];

/// The inter mode tree, ZEROMV first.
pub(crate) const INTER_MODE_TREE: [i8; 6] = [
    -(InterMode::Zero as i8),
    2,
    -(InterMode::Nearest as i8),
    4,
    -(InterMode::Near as i8),
    -(InterMode::New as i8),
];

/// Which motion vector components are nonzero: none, the column, the row, both.
pub(crate) const MV_JOINT_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];

/// A motion vector component's magnitude class.
pub(crate) const MV_CLASS_TREE: [i8; 20] = [
    0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10,
];

/// The two fractional bits of a motion vector component.
pub(crate) const MV_FR_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];

/// A block's segment id, 0 to 7.
pub(crate) const SEGMENT_TREE: [i8; 14] = [2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7];

/// Codes `leaf` with `tree` and the probabilities of its nodes (`probs[node / 2]`), which no
/// header updates.
pub(crate) fn write_tree(w: &mut impl Sink, tree: &[i8], probs: &[Prob], leaf: u8) {
    walk_tree(tree, leaf, |bit, node| {
        w.fixed(bit, probs.get(node).copied().unwrap_or(128));
    });
}

/// Codes `leaf` with `tree`, the probability of node `node / 2` in slot `first + node / 2`
/// ([`crate::probs::slot`]).
pub(crate) fn write_tree_at(w: &mut impl Sink, tree: &[i8], first: usize, leaf: u8) {
    walk_tree(tree, leaf, |bit, node| w.slot(bit, first + node));
}

/// What coding `leaf` as [`write_tree`] does costs ([`crate::cost`]).
pub(crate) fn tree_cost(tree: &[i8], probs: &[Prob], leaf: u8) -> u32 {
    let mut cost = 0;
    walk_tree(tree, leaf, |bit, node| {
        cost += crate::cost::bit(probs.get(node).copied().unwrap_or(128), bit);
    });
    cost
}

/// How many bits [`write_tree`] codes for `leaf`.
pub(crate) fn tree_bits(tree: &[i8], leaf: u8) -> usize {
    let mut bits = 0;
    walk_tree(tree, leaf, |_, _| bits += 1);
    bits
}

/// Calls `each` with every bit on the path from the root of `tree` to `leaf`, and the node it is
/// coded at (`index / 2`, which numbers the tree's probabilities).
fn walk_tree(tree: &[i8], leaf: u8, mut each: impl FnMut(bool, usize)) {
    let mut path = [false; 16];
    let Some(len) = find(tree, 0, -i16::from(leaf), &mut path, 0) else {
        debug_assert!(false, "leaf {leaf} is not in the tree");
        return;
    };
    let mut node = 0usize;
    for &bit in path.iter().take(len) {
        each(bit, node / 2);
        node = tree
            .get(node + usize::from(bit))
            .map_or(0, |&n| usize::from(n.unsigned_abs()));
    }
}

/// The branch bits from `node` to `leaf` (stored negated), and their count.
fn find(tree: &[i8], node: usize, leaf: i16, path: &mut [bool; 16], depth: usize) -> Option<usize> {
    for bit in [false, true] {
        let next = i16::from(*tree.get(node + usize::from(bit))?);
        *path.get_mut(depth)? = bit;
        if next <= 0 {
            if next == leaf {
                return Some(depth + 1);
            }
        } else if let Some(len) = find(
            tree,
            usize::from(next.unsigned_abs()),
            leaf,
            path,
            depth + 1,
        ) {
            return Some(len);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bool_coder::BoolWriter;
    use crate::bool_coder::tests::SpecDecoder;
    use crate::probs::{FrameContext, Table};
    use crate::sink::Coder;

    /// libvpx's `vpx_read_tree`.
    fn read_tree(d: &mut SpecDecoder<'_>, tree: &[i8], probs: &[Prob]) -> u8 {
        let mut i = 0i16;
        loop {
            let bit = d.read(probs[usize::try_from(i).unwrap() / 2]);
            i = i16::from(tree[usize::try_from(i).unwrap() + usize::from(bit)]);
            if i <= 0 {
                return u8::try_from(-i).unwrap();
            }
        }
    }

    #[test]
    fn every_leaf_of_every_tree_round_trips() {
        let probs: [Prob; 10] = [200, 30, 128, 1, 255, 77, 140, 9, 250, 60];
        for (tree, leaves) in [
            (&INTRA_MODE_TREE[..], 10u8),
            (&PARTITION_TREE[..], 4),
            (&INTER_MODE_TREE[..], 4),
            (&MV_CLASS_TREE[..], 11),
            (&SEGMENT_TREE[..], 8),
        ] {
            let mut buf = [0u8; 128];
            let mut w = BoolWriter::new(&mut buf);
            let table = Table::new(&FrameContext::DEFAULT);
            let mut coder = Coder {
                w: &mut w,
                table: &table,
            };
            for leaf in 0..leaves {
                write_tree(&mut coder, tree, &probs, leaf);
            }
            let len = w.finish().unwrap();
            let mut d = SpecDecoder::new(&buf[..len]);
            for leaf in 0..leaves {
                assert_eq!(read_tree(&mut d, tree, &probs), leaf);
            }
        }
    }
}
