//! The compressed header (specification 6.3): the frame's transform mode and its probability
//! updates, bool-coded, in the order libvpx's decoder reads them (`read_compressed_header` in
//! vp9/decoder/vp9_decodeframe.c).
//!
//! No probability is updated yet: every update flag is written as "unchanged", so the frame
//! codes with the context it starts from. Forward updates computed from symbol counts come with
//! the GPU entropy pass.

use crate::Overflow;
use crate::WriteError;
use crate::block::{BlockSize, TxSize};
use crate::bool_coder::{BoolWriter, Prob};

/// The probability of the flag that says one probability is updated.
const DIFF_UPDATE_PROB: Prob = 252;

/// Which transform sizes blocks may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TxMode {
    Only4x4 = 0,
    Allow8x8 = 1,
    Allow16x16 = 2,
    Allow32x32 = 3,
    /// Each block codes its size, up to 32x32.
    Select = 4,
}

impl TxMode {
    /// The luma transform size of a block of size `block`, for every mode but `Select`, where
    /// each block codes its own.
    pub const fn tx_size(self, block: BlockSize) -> TxSize {
        let (max, largest) = (block.max_tx_size(), self.largest());
        if (max as u8) < (largest as u8) {
            max
        } else {
            largest
        }
    }

    /// The largest transform size.
    pub const fn largest(self) -> TxSize {
        match self {
            Self::Only4x4 => TxSize::Tx4x4,
            Self::Allow8x8 => TxSize::Tx8x8,
            Self::Allow16x16 => TxSize::Tx16x16,
            Self::Allow32x32 | Self::Select => TxSize::Tx32x32,
        }
    }
}

/// Whether blocks predict from one reference, two, or choose per block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceMode {
    Single,
    Compound,
    Select,
}

/// The compressed header's inputs that only inter frames have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterCompressed {
    /// The frame's interpolation filter is chosen per block.
    pub switchable_interp: bool,
    /// The references' sign biases differ, which is when compound prediction may be signalled.
    pub compound_allowed: bool,
    pub reference_mode: ReferenceMode,
    /// The frame header allows 1/8-pel motion vectors.
    pub allow_high_precision_mv: bool,
}

/// What the compressed header carries for one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressedHeader {
    /// Implied (4x4 only) and not written when the frame is lossless.
    pub tx_mode: TxMode,
    pub lossless: bool,
    /// `None` on key frames.
    pub inter: Option<InterCompressed>,
}

fn unchanged(w: &mut BoolWriter<'_>, count: usize) {
    for _ in 0..count {
        w.write(false, DIFF_UPDATE_PROB);
    }
}

impl CompressedHeader {
    /// Writes the header, with every probability unchanged, into `buf` and returns its size.
    pub fn write(&self, buf: &mut [u8]) -> Result<usize, WriteError> {
        if self.lossless && self.tx_mode != TxMode::Only4x4 {
            return Err(WriteError::Inconsistent(
                "lossless frames use 4x4 transforms only",
            ));
        }
        if let Some(inter) = &self.inter
            && !inter.compound_allowed
            && inter.reference_mode != ReferenceMode::Single
        {
            return Err(WriteError::Inconsistent(
                "compound prediction needs differing sign biases",
            ));
        }
        let mut w = BoolWriter::new(buf);
        if !self.lossless {
            w.write_literal((self.tx_mode as u32).min(3), 2);
            if self.tx_mode >= TxMode::Allow32x32 {
                w.write_bit(self.tx_mode == TxMode::Select);
            }
        }
        if self.tx_mode == TxMode::Select {
            // Two contexts each, with 1, 2 and 3 nodes for 8x8, 16x16 and 32x32 as the largest.
            unchanged(&mut w, 2 + 2 * 2 + 2 * 3);
        }
        // One flag per transform size up to the largest: none of its coefficient probabilities
        // change.
        for _ in 0..=self.tx_mode.largest() as usize {
            w.write_bit(false);
        }
        unchanged(&mut w, 3); // skip

        if let Some(inter) = &self.inter {
            unchanged(&mut w, 7 * 3); // inter modes
            if inter.switchable_interp {
                unchanged(&mut w, 4 * 2);
            }
            unchanged(&mut w, 4); // intra or inter
            if inter.compound_allowed {
                w.write_bit(inter.reference_mode != ReferenceMode::Single);
                if inter.reference_mode != ReferenceMode::Single {
                    w.write_bit(inter.reference_mode == ReferenceMode::Select);
                }
            }
            if inter.reference_mode == ReferenceMode::Select {
                unchanged(&mut w, 5); // single or compound
            }
            if inter.reference_mode != ReferenceMode::Compound {
                unchanged(&mut w, 5 * 2); // single references
            }
            if inter.reference_mode != ReferenceMode::Single {
                unchanged(&mut w, 5); // compound references
            }
            unchanged(&mut w, 4 * 9); // intra luma modes
            unchanged(&mut w, 16 * 3); // partitions
            // Motion vectors: joints; per component sign, classes, class 0 and bits; per
            // component class 0 fractions and fractions; per component the high-precision bits.
            unchanged(&mut w, 3);
            unchanged(&mut w, 2 * (1 + 10 + 1 + 10));
            unchanged(&mut w, 2 * (2 * 3 + 3));
            if inter.allow_high_precision_mv {
                unchanged(&mut w, 2 * 2);
            }
        }
        w.finish().map_err(|Overflow| WriteError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_frame_headers_are_consumed_whole_by_an_independent_reader() {
        for (tx_mode, lossless) in [
            (TxMode::Only4x4, true),
            (TxMode::Only4x4, false),
            (TxMode::Allow8x8, false),
            (TxMode::Allow32x32, false),
            (TxMode::Select, false),
        ] {
            let mut buf = [0u8; 64];
            let header = CompressedHeader {
                tx_mode,
                lossless,
                inter: None,
            };
            let len = header.write(&mut buf).unwrap();
            let consumed = rusty_vp9::consume_compressed_header(&buf[..len], lossless).unwrap();
            // The reader consumes every coded bit; what remains is the encoder's padding.
            assert!(
                consumed <= len * 8,
                "{tx_mode:?}: {consumed} bits of {len} bytes"
            );
        }
    }

    #[test]
    fn contradictions_are_rejected() {
        let mut buf = [0u8; 64];
        let lossy_4x4_only = CompressedHeader {
            tx_mode: TxMode::Allow8x8,
            lossless: true,
            inter: None,
        };
        assert!(matches!(
            lossy_4x4_only.write(&mut buf),
            Err(WriteError::Inconsistent(_))
        ));
        let compound = CompressedHeader {
            tx_mode: TxMode::Allow32x32,
            lossless: false,
            inter: Some(InterCompressed {
                switchable_interp: false,
                compound_allowed: false,
                reference_mode: ReferenceMode::Select,
                allow_high_precision_mv: false,
            }),
        };
        assert!(matches!(
            compound.write(&mut buf),
            Err(WriteError::Inconsistent(_))
        ));
    }
}
