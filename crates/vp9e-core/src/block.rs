//! Block and transform sizes, partitions and the partition context (libvpx's `subsize_lookup`,
//! `partition_context_lookup` and `max_txsize_lookup`, vp9/common/vp9_common_data.c).

/// A block size, in libvpx's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlockSize {
    B4x4,
    B4x8,
    B8x4,
    B8x8,
    B8x16,
    B16x8,
    B16x16,
    B16x32,
    B32x16,
    B32x32,
    B32x64,
    B64x32,
    B64x64,
}

/// How a square block divides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Partition {
    None,
    /// Two halves, one above the other.
    Horz,
    /// Two halves, side by side.
    Vert,
    /// Four quarters.
    Split,
}

/// A transform size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TxSize {
    Tx4x4,
    Tx8x8,
    Tx16x16,
    Tx32x32,
}

impl TxSize {
    /// The base-2 logarithm of the width: 2 for 4x4 to 5 for 32x32.
    pub const fn log2(self) -> u32 {
        2 + self as u32
    }

    /// The width in samples.
    pub const fn width(self) -> usize {
        1 << self.log2()
    }
}

/// The 1D transforms of a transform block: the vertical one, applied to columns, then the
/// horizontal one, applied to rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TxType {
    DctDct,
    AdstDct,
    DctAdst,
    AdstAdst,
}

impl TxType {
    /// The columns use the ADST.
    pub const fn adst_columns(self) -> bool {
        matches!(self, Self::AdstDct | Self::AdstAdst)
    }

    /// The rows use the ADST.
    pub const fn adst_rows(self) -> bool {
        matches!(self, Self::DctAdst | Self::AdstAdst)
    }
}

impl BlockSize {
    /// Width and height in pixels.
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::B4x4 => (4, 4),
            Self::B4x8 => (4, 8),
            Self::B8x4 => (8, 4),
            Self::B8x8 => (8, 8),
            Self::B8x16 => (8, 16),
            Self::B16x8 => (16, 8),
            Self::B16x16 => (16, 16),
            Self::B16x32 => (16, 32),
            Self::B32x16 => (32, 16),
            Self::B32x32 => (32, 32),
            Self::B32x64 => (32, 64),
            Self::B64x32 => (64, 32),
            Self::B64x64 => (64, 64),
        }
    }

    /// Width and height in 8x8 mode-info units; blocks below 8x8 occupy one.
    pub const fn mi_dimensions(self) -> (u32, u32) {
        let (w, h) = self.dimensions();
        (if w < 8 { 1 } else { w / 8 }, if h < 8 { 1 } else { h / 8 })
    }

    /// The group whose probabilities code the luma mode of an intra block in an inter frame
    /// (the specification's `size_group_lookup`).
    pub const fn size_group(self) -> usize {
        match self {
            Self::B4x4 | Self::B4x8 | Self::B8x4 => 0,
            Self::B8x8 | Self::B8x16 | Self::B16x8 => 1,
            Self::B16x16 | Self::B16x32 | Self::B32x16 => 2,
            Self::B32x32 | Self::B32x64 | Self::B64x32 | Self::B64x64 => 3,
        }
    }

    /// The largest transform that fits (libvpx's `max_txsize_lookup`).
    pub const fn max_tx_size(self) -> TxSize {
        let (w, h) = self.dimensions();
        match if w < h { w } else { h } {
            4 => TxSize::Tx4x4,
            8 => TxSize::Tx8x8,
            16 => TxSize::Tx16x16,
            _ => TxSize::Tx32x32,
        }
    }

    /// The transform size of a block of this size with luma transform `tx`, in a 4:2:0 chroma
    /// plane (the specification's `get_uv_tx_size`).
    pub const fn uv_tx_size(self, tx: TxSize) -> TxSize {
        let (w, h) = self.dimensions();
        if w < 8 || h < 8 {
            return TxSize::Tx4x4;
        }
        let chroma = match if w < h { w } else { h } / 2 {
            4 => TxSize::Tx4x4,
            8 => TxSize::Tx8x8,
            16 => TxSize::Tx16x16,
            _ => TxSize::Tx32x32,
        };
        if (tx as u8) < (chroma as u8) {
            tx
        } else {
            chroma
        }
    }

    /// The size of each part when the square at `level` (8x8 is 0, 64x64 is 3) is partitioned.
    pub const fn part(level: u8, partition: Partition) -> Self {
        use BlockSize::*;
        let (none, horz, vert, split) = match level {
            0 => (B8x8, B8x4, B4x8, B4x4),
            1 => (B16x16, B16x8, B8x16, B8x8),
            2 => (B32x32, B32x16, B16x32, B16x16),
            _ => (B64x64, B64x32, B32x64, B32x32),
        };
        match partition {
            Partition::None => none,
            Partition::Horz => horz,
            Partition::Vert => vert,
            Partition::Split => split,
        }
    }

    /// The partition of the square at `level` that yields a block of size `block`, or `Split`
    /// when `block` is smaller than any single partition gives (libvpx's `partition_lookup`).
    pub fn partition_to(level: u8, block: Self) -> Partition {
        [Partition::None, Partition::Horz, Partition::Vert]
            .into_iter()
            .find(|&p| Self::part(level, p) == block)
            .unwrap_or(Partition::Split)
    }

    /// The above and left partition-context bytes a block of this size leaves behind: one bit
    /// per square level, set for every level larger than the block.
    pub(crate) const fn partition_context(self) -> (u8, u8) {
        match self {
            Self::B4x4 => (15, 15),
            Self::B4x8 => (15, 14),
            Self::B8x4 => (14, 15),
            Self::B8x8 => (14, 14),
            Self::B8x16 => (14, 12),
            Self::B16x8 => (12, 14),
            Self::B16x16 => (12, 12),
            Self::B16x32 => (12, 8),
            Self::B32x16 => (8, 12),
            Self::B32x32 => (8, 8),
            Self::B32x64 => (8, 0),
            Self::B64x32 => (0, 8),
            Self::B64x64 => (0, 0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_round_trip_through_their_parts() {
        for level in 0..4 {
            for p in [Partition::None, Partition::Horz, Partition::Vert] {
                assert_eq!(BlockSize::partition_to(level, BlockSize::part(level, p)), p);
            }
            assert_eq!(
                BlockSize::partition_to(level, BlockSize::B4x4),
                Partition::Split
            );
        }
        assert_eq!(BlockSize::B4x8.mi_dimensions(), (1, 1));
        assert_eq!(BlockSize::B32x64.mi_dimensions(), (4, 8));
    }
}
