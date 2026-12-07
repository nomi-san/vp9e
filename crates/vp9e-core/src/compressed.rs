//! The compressed header (specification 6.3): the frame's transform mode and its probability
//! updates, bool-coded, in the order libvpx's decoder reads them (`read_compressed_header` in
//! vp9/decoder/vp9_decodeframe.c). A probability is updated where the context the frame codes
//! its tiles with differs from the one it starts from; [`crate::updates`] chooses where.

use crate::Overflow;
use crate::WriteError;
use crate::block::{BlockSize, TxSize};
use crate::bool_coder::{BoolWriter, Prob};
use crate::probs::FrameContext;
use crate::updates::{UPDATE_FLAG, write_delta};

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
    /// The luma transform size of a block of size `block`. Under `Select` it is the size of a
    /// skipped inter block, the largest that fits; the others code their own.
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

/// Codes `coded` against `decoded`, the decoder's copy of the same probabilities: kept where they
/// agree; elsewhere updated, with the delta (libvpx's `vp9_cond_prob_diff_update` once it has
/// chosen), after which the decoder holds `coded`.
fn diff(w: &mut BoolWriter<'_>, decoded: &mut [Prob], coded: &[Prob]) {
    for (d, &c) in decoded.iter_mut().zip(coded) {
        w.write(*d != c, UPDATE_FLAG);
        if *d != c {
            write_delta(w, c, *d);
            *d = c;
        }
    }
}

/// [`diff`] for motion vector probabilities, an update carrying the upper 7 bits of the new one,
/// which the decoder makes odd (libvpx's `update_mv`).
fn diff_mv(w: &mut BoolWriter<'_>, decoded: &mut [Prob], coded: &[Prob]) {
    for (d, &c) in decoded.iter_mut().zip(coded) {
        w.write(*d != c, UPDATE_FLAG);
        if *d != c {
            w.write_literal(u32::from(c >> 1), 7);
            *d = c | 1;
        }
    }
}

impl CompressedHeader {
    /// Writes the header into `buf` and returns its size: an update of each probability in which
    /// `coded`, the context the frame codes its tiles with, differs from `start`, the one it
    /// starts from. Refuses a `coded` the header cannot reach: one that differs where this
    /// frame's header carries no update, or in a motion vector probability that is even.
    pub fn write(
        &self,
        start: &FrameContext,
        coded: &FrameContext,
        buf: &mut [u8],
    ) -> Result<usize, WriteError> {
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
        // The decoder's context, as the header updates it.
        let mut decoded = *start;
        if !self.lossless {
            w.write_literal((self.tx_mode as u32).min(3), 2);
            if self.tx_mode >= TxMode::Allow32x32 {
                w.write_bit(self.tx_mode == TxMode::Select);
            }
        }
        if self.tx_mode == TxMode::Select {
            // Two contexts each, with 1, 2 and 3 nodes for 8x8, 16x16 and 32x32 as the largest.
            for (d, c) in decoded.tx_8x8.iter_mut().zip(&coded.tx_8x8) {
                diff(&mut w, d, c);
            }
            for (d, c) in decoded.tx_16x16.iter_mut().zip(&coded.tx_16x16) {
                diff(&mut w, d, c);
            }
            for (d, c) in decoded.tx_32x32.iter_mut().zip(&coded.tx_32x32) {
                diff(&mut w, d, c);
            }
        }
        // Per transform size up to the largest, whether any of its coefficient probabilities
        // change, then each, in band 0's three contexts and the other bands' six.
        let sizes = self.tx_mode.largest() as usize + 1;
        for (d, c) in decoded.coef.iter_mut().zip(&coded.coef).take(sizes) {
            let update = d != c;
            w.write_bit(update);
            if update {
                for (d, c) in d.iter_mut().flatten().zip(c.iter().flatten()) {
                    for (band, (d, c)) in d.iter_mut().zip(c).enumerate() {
                        let used = if band == 0 { 3 } else { 6 };
                        for (d, c) in d.iter_mut().zip(c).take(used) {
                            diff(&mut w, d, c);
                        }
                    }
                }
            }
        }
        diff(&mut w, &mut decoded.skip, &coded.skip);

        if let Some(inter) = &self.inter {
            for (d, c) in decoded.inter_mode.iter_mut().zip(&coded.inter_mode) {
                diff(&mut w, d, c);
            }
            if inter.switchable_interp {
                for (d, c) in decoded.interp_filter.iter_mut().zip(&coded.interp_filter) {
                    diff(&mut w, d, c);
                }
            }
            diff(&mut w, &mut decoded.is_inter, &coded.is_inter);
            if inter.compound_allowed {
                w.write_bit(inter.reference_mode != ReferenceMode::Single);
                if inter.reference_mode != ReferenceMode::Single {
                    w.write_bit(inter.reference_mode == ReferenceMode::Select);
                }
            }
            if inter.reference_mode == ReferenceMode::Select {
                diff(&mut w, &mut decoded.comp_mode, &coded.comp_mode);
            }
            if inter.reference_mode != ReferenceMode::Compound {
                for (d, c) in decoded.single_ref.iter_mut().zip(&coded.single_ref) {
                    diff(&mut w, d, c);
                }
            }
            if inter.reference_mode != ReferenceMode::Single {
                diff(&mut w, &mut decoded.comp_ref, &coded.comp_ref);
            }
            for (d, c) in decoded.y_mode.iter_mut().zip(&coded.y_mode) {
                diff(&mut w, d, c);
            }
            for (d, c) in decoded.partition.iter_mut().zip(&coded.partition) {
                diff(&mut w, d, c);
            }
            // Motion vectors: joints; per component sign, classes, class 0 and bits; per
            // component class 0 fractions and fractions; per component the high-precision bits.
            let (d, c) = (&mut decoded.mv, &coded.mv);
            diff_mv(&mut w, &mut d.joints, &c.joints);
            for (d, c) in d.comps.iter_mut().zip(&c.comps) {
                diff_mv(&mut w, core::slice::from_mut(&mut d.sign), &[c.sign]);
                diff_mv(&mut w, &mut d.classes, &c.classes);
                diff_mv(&mut w, &mut d.class0, &c.class0);
                diff_mv(&mut w, &mut d.bits, &c.bits);
            }
            for (d, c) in d.comps.iter_mut().zip(&c.comps) {
                for (d, c) in d.class0_fp.iter_mut().zip(&c.class0_fp) {
                    diff_mv(&mut w, d, c);
                }
                diff_mv(&mut w, &mut d.fp, &c.fp);
            }
            if inter.allow_high_precision_mv {
                for (d, c) in d.comps.iter_mut().zip(&c.comps) {
                    diff_mv(
                        &mut w,
                        core::slice::from_mut(&mut d.class0_hp),
                        &[c.class0_hp],
                    );
                    diff_mv(&mut w, core::slice::from_mut(&mut d.hp), &[c.hp]);
                }
            }
        }
        if decoded != *coded {
            return Err(WriteError::Inconsistent(
                "probabilities the compressed header cannot update",
            ));
        }
        w.finish().map_err(|Overflow| WriteError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bool_coder::tests::SpecDecoder;
    use crate::test_rng::Rng;

    /// The specification's `inv_map_table` (6.3.5).
    const INV_MAP_TABLE: [u8; 255] = [
        7, 20, 33, 46, 59, 72, 85, 98, 111, 124, 137, 150, 163, 176, 189, 202, //
        215, 228, 241, 254, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, //
        14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, //
        31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, //
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 65, //
        66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, //
        83, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 99, 100, //
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116, 117, //
        118, 119, 120, 121, 122, 123, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, //
        135, 136, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 151, 152, //
        153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 164, 165, 166, 167, 168, 169, //
        170, 171, 172, 173, 174, 175, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, //
        187, 188, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 203, 204, //
        205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 216, 217, 218, 219, 220, 221, //
        222, 223, 224, 225, 226, 227, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, //
        239, 240, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 253,
    ];

    /// The specification's `inv_recenter_nonneg` (6.3.6).
    fn inv_recenter_nonneg(v: u32, m: u32) -> u32 {
        if v > 2 * m {
            v
        } else if v & 1 == 1 {
            m - ((v + 1) >> 1)
        } else {
            m + (v >> 1)
        }
    }

    /// The specification's `diff_update_prob` (6.3.3 to 6.3.5).
    fn read_diff(d: &mut SpecDecoder<'_>, probs: &mut [Prob]) {
        for prob in probs {
            if !d.read(252) {
                continue;
            }
            let delta = if d.read_literal(1) == 0 {
                d.read_literal(4)
            } else if d.read_literal(1) == 0 {
                d.read_literal(4) + 16
            } else if d.read_literal(1) == 0 {
                d.read_literal(5) + 32
            } else {
                let v = d.read_literal(7);
                if v < 65 {
                    v + 64
                } else {
                    (v << 1) - 1 + d.read_literal(1)
                }
            };
            let v = u32::from(INV_MAP_TABLE[delta as usize]);
            let m = u32::from(*prob) - 1;
            let new = if (m << 1) <= 255 {
                1 + inv_recenter_nonneg(v, m)
            } else {
                255 - inv_recenter_nonneg(v, 255 - 1 - m)
            };
            *prob = u8::try_from(new).unwrap();
        }
    }

    /// The specification's `update_mv_prob` (6.3.17).
    fn read_mv(d: &mut SpecDecoder<'_>, probs: &mut [Prob]) {
        for prob in probs {
            if d.read(252) {
                *prob = u8::try_from((d.read_literal(7) << 1) | 1).unwrap();
            }
        }
    }

    /// The specification's `compressed_header` (6.3): the context a decoder holds after reading
    /// it from `start`.
    fn read_header(data: &[u8], header: &CompressedHeader, start: &FrameContext) -> FrameContext {
        let d = &mut SpecDecoder::new(data);
        let mut fc = *start;
        let tx_mode = if header.lossless {
            0
        } else {
            let mode = d.read_literal(2);
            if mode == 3 {
                mode + d.read_literal(1)
            } else {
                mode
            }
        };
        assert_eq!(tx_mode, header.tx_mode as u32);
        if tx_mode == 4 {
            fc.tx_8x8.iter_mut().for_each(|p| read_diff(d, p));
            fc.tx_16x16.iter_mut().for_each(|p| read_diff(d, p));
            fc.tx_32x32.iter_mut().for_each(|p| read_diff(d, p));
        }
        let largest = [0, 1, 2, 3, 3][tx_mode as usize];
        for size in fc.coef.iter_mut().take(largest + 1) {
            if d.read_literal(1) == 1 {
                for bands in size.iter_mut().flatten() {
                    for (band, contexts) in bands.iter_mut().enumerate() {
                        for nodes in contexts.iter_mut().take(if band == 0 { 3 } else { 6 }) {
                            read_diff(d, nodes);
                        }
                    }
                }
            }
        }
        read_diff(d, &mut fc.skip);
        let Some(inter) = header.inter else {
            return fc;
        };
        fc.inter_mode.iter_mut().for_each(|p| read_diff(d, p));
        if inter.switchable_interp {
            fc.interp_filter.iter_mut().for_each(|p| read_diff(d, p));
        }
        read_diff(d, &mut fc.is_inter);
        let mode = if inter.compound_allowed && d.read_literal(1) == 1 {
            if d.read_literal(1) == 1 {
                ReferenceMode::Select
            } else {
                ReferenceMode::Compound
            }
        } else {
            ReferenceMode::Single
        };
        assert_eq!(mode, inter.reference_mode);
        if mode == ReferenceMode::Select {
            read_diff(d, &mut fc.comp_mode);
        }
        if mode != ReferenceMode::Compound {
            fc.single_ref.iter_mut().for_each(|p| read_diff(d, p));
        }
        if mode != ReferenceMode::Single {
            read_diff(d, &mut fc.comp_ref);
        }
        fc.y_mode.iter_mut().for_each(|p| read_diff(d, p));
        fc.partition.iter_mut().for_each(|p| read_diff(d, p));
        read_mv(d, &mut fc.mv.joints);
        for c in &mut fc.mv.comps {
            read_mv(d, core::slice::from_mut(&mut c.sign));
            read_mv(d, &mut c.classes);
            read_mv(d, &mut c.class0);
            read_mv(d, &mut c.bits);
        }
        for c in &mut fc.mv.comps {
            c.class0_fp.iter_mut().for_each(|p| read_mv(d, p));
            read_mv(d, &mut c.fp);
        }
        if inter.allow_high_precision_mv {
            for c in &mut fc.mv.comps {
                read_mv(d, core::slice::from_mut(&mut c.class0_hp));
                read_mv(d, core::slice::from_mut(&mut c.hp));
            }
        }
        fc
    }

    /// About a third of `probs` at random, odd for motion vectors.
    fn change(rng: &mut Rng, probs: &mut [Prob], odd: bool) {
        for p in probs {
            if rng.below(3) == 0 {
                let new = 1 + rng.below(255) as u8;
                *p = if odd { new | 1 } else { new };
            }
        }
    }

    /// `start` with random changes to the probabilities `header` carries: each transform size's
    /// coefficients or none of them, then everything else the frame's syntax includes.
    fn random_updates(
        rng: &mut Rng,
        start: &FrameContext,
        header: &CompressedHeader,
    ) -> FrameContext {
        let mut fc = *start;
        if header.tx_mode == TxMode::Select {
            fc.tx_8x8.iter_mut().for_each(|p| change(rng, p, false));
            fc.tx_16x16.iter_mut().for_each(|p| change(rng, p, false));
            fc.tx_32x32.iter_mut().for_each(|p| change(rng, p, false));
        }
        for size in fc
            .coef
            .iter_mut()
            .take(header.tx_mode.largest() as usize + 1)
        {
            if rng.below(3) == 0 {
                continue;
            }
            for bands in size.iter_mut().flatten() {
                for (band, contexts) in bands.iter_mut().enumerate() {
                    for nodes in contexts.iter_mut().take(if band == 0 { 3 } else { 6 }) {
                        change(rng, nodes, false);
                    }
                }
            }
        }
        change(rng, &mut fc.skip, false);
        let Some(inter) = header.inter else {
            return fc;
        };
        fc.inter_mode.iter_mut().for_each(|p| change(rng, p, false));
        if inter.switchable_interp {
            fc.interp_filter
                .iter_mut()
                .for_each(|p| change(rng, p, false));
        }
        change(rng, &mut fc.is_inter, false);
        if inter.reference_mode == ReferenceMode::Select {
            change(rng, &mut fc.comp_mode, false);
        }
        if inter.reference_mode != ReferenceMode::Compound {
            fc.single_ref.iter_mut().for_each(|p| change(rng, p, false));
        }
        if inter.reference_mode != ReferenceMode::Single {
            change(rng, &mut fc.comp_ref, false);
        }
        fc.y_mode.iter_mut().for_each(|p| change(rng, p, false));
        fc.partition.iter_mut().for_each(|p| change(rng, p, false));
        change(rng, &mut fc.mv.joints, true);
        for c in &mut fc.mv.comps {
            change(rng, core::slice::from_mut(&mut c.sign), true);
            change(rng, &mut c.classes, true);
            change(rng, &mut c.class0, true);
            change(rng, &mut c.bits, true);
            c.class0_fp.iter_mut().for_each(|p| change(rng, p, true));
            change(rng, &mut c.fp, true);
            if inter.allow_high_precision_mv {
                change(rng, core::slice::from_mut(&mut c.class0_hp), true);
                change(rng, core::slice::from_mut(&mut c.hp), true);
            }
        }
        fc
    }

    /// Key frames in every transform mode, and inter frames in every combination of the inter
    /// syntax's options.
    fn headers() -> std::vec::Vec<CompressedHeader> {
        let mut headers = std::vec::Vec::new();
        for (tx_mode, lossless) in [
            (TxMode::Only4x4, true),
            (TxMode::Only4x4, false),
            (TxMode::Allow8x8, false),
            (TxMode::Allow16x16, false),
            (TxMode::Allow32x32, false),
            (TxMode::Select, false),
        ] {
            headers.push(CompressedHeader {
                tx_mode,
                lossless,
                inter: None,
            });
            for switchable_interp in [false, true] {
                for allow_high_precision_mv in [false, true] {
                    for (compound_allowed, reference_mode) in [
                        (false, ReferenceMode::Single),
                        (true, ReferenceMode::Single),
                        (true, ReferenceMode::Compound),
                        (true, ReferenceMode::Select),
                    ] {
                        headers.push(CompressedHeader {
                            tx_mode,
                            lossless,
                            inter: Some(InterCompressed {
                                switchable_interp,
                                compound_allowed,
                                reference_mode,
                                allow_high_precision_mv,
                            }),
                        });
                    }
                }
            }
        }
        headers
    }

    #[test]
    fn updates_read_back_through_the_specification() {
        let mut rng = Rng::new(0x7570_6461_7465);
        let start = FrameContext::DEFAULT;
        for header in headers() {
            for _ in 0..4 {
                let coded = random_updates(&mut rng, &start, &header);
                let mut buf = [0u8; 8192];
                let len = header.write(&start, &coded, &mut buf).unwrap();
                assert_eq!(
                    read_header(&buf[..len], &header, &start),
                    coded,
                    "{header:?}"
                );
            }
            // With nothing to update, the header says so.
            let mut buf = [0u8; 8192];
            let len = header.write(&start, &start, &mut buf).unwrap();
            assert_eq!(
                read_header(&buf[..len], &header, &start),
                start,
                "{header:?}"
            );
        }
    }

    #[test]
    fn contexts_the_header_cannot_reach_are_refused() {
        let start = FrameContext::DEFAULT;
        let key = CompressedHeader {
            tx_mode: TxMode::Allow8x8,
            lossless: false,
            inter: None,
        };
        let inter = CompressedHeader {
            inter: Some(InterCompressed {
                switchable_interp: false,
                compound_allowed: false,
                reference_mode: ReferenceMode::Single,
                allow_high_precision_mv: false,
            }),
            ..key
        };
        let mut buf = [0u8; 8192];
        let refused = |header: &CompressedHeader, coded: &FrameContext, buf: &mut [u8]| {
            matches!(
                header.write(&start, coded, buf),
                Err(WriteError::Inconsistent(_))
            )
        };
        // Coefficients of a transform size larger than the frame allows.
        let mut coded = start;
        coded.coef[2][0][0][1][0][0] ^= 1;
        assert!(refused(&inter, &coded, &mut buf));
        // Band 0's padding contexts.
        let mut coded = start;
        coded.coef[0][0][0][0][4][0] = 7;
        assert!(refused(&inter, &coded, &mut buf));
        // Chroma modes, which no header updates.
        let mut coded = start;
        coded.uv_mode[3][2] ^= 1;
        assert!(refused(&inter, &coded, &mut buf));
        // Inter probabilities on a key frame.
        let mut coded = start;
        coded.partition[5][1] ^= 1;
        assert!(refused(&key, &coded, &mut buf));
        assert!(inter.write(&start, &coded, &mut buf).is_ok());
        // An even motion vector probability, and the high-precision bits without high precision.
        let mut coded = start;
        coded.mv.comps[1].bits[3] = 100;
        assert!(refused(&inter, &coded, &mut buf));
        let mut coded = start;
        coded.mv.comps[0].hp = 99;
        assert!(refused(&inter, &coded, &mut buf));
        // Interpolation filters without switching, single references with compound only.
        let mut coded = start;
        coded.interp_filter[2][0] ^= 1;
        assert!(refused(&inter, &coded, &mut buf));
        let compound = CompressedHeader {
            inter: inter.inter.map(|i| InterCompressed {
                compound_allowed: true,
                reference_mode: ReferenceMode::Compound,
                ..i
            }),
            ..inter
        };
        let mut coded = start;
        coded.single_ref[1][0] ^= 1;
        assert!(refused(&compound, &coded, &mut buf));
        assert!(inter.write(&start, &coded, &mut buf).is_ok());
    }

    #[test]
    fn key_frame_headers_are_consumed_whole_by_an_independent_reader() {
        for (tx_mode, lossless) in [
            (TxMode::Only4x4, true),
            (TxMode::Only4x4, false),
            (TxMode::Allow8x8, false),
            (TxMode::Allow32x32, false),
            (TxMode::Select, false),
        ] {
            let header = CompressedHeader {
                tx_mode,
                lossless,
                inter: None,
            };
            let start = FrameContext::DEFAULT;
            let mut rng = Rng::new(tx_mode as u64);
            for coded in [start, random_updates(&mut rng, &start, &header)] {
                let mut buf = [0u8; 8192];
                let len = header.write(&start, &coded, &mut buf).unwrap();
                let consumed = rusty_vp9::consume_compressed_header(&buf[..len], lossless).unwrap();
                // The reader consumes every coded bit; what remains is the encoder's padding.
                assert!(
                    consumed <= len * 8,
                    "{tx_mode:?}: {consumed} bits of {len} bytes"
                );
            }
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
        let start = FrameContext::DEFAULT;
        assert!(matches!(
            lossy_4x4_only.write(&start, &start, &mut buf),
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
            compound.write(&start, &start, &mut buf),
            Err(WriteError::Inconsistent(_))
        ));
    }
}
