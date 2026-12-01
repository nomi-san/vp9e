//! Block sizes, partitions and the partition context (libvpx's `subsize_lookup` and
//! `partition_context_lookup`, vp9/common/vp9_common_data.c).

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

    /// The size of each part when the square at `level` (8x8 is 0, 64x64 is 3) is partitioned.
    pub(crate) const fn part(level: u8, partition: Partition) -> Self {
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
    pub(crate) fn partition_to(level: u8, block: Self) -> Partition {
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
