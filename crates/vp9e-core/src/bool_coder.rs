//! The boolean arithmetic coder ("bool coder") that carries every compressed symbol in VP9: the
//! compressed header, and each tile's modes, motion vectors and coefficients.
//!
//! The encoder is a port of libvpx's `vpx_writer` (vpx_dsp/bitwriter.h and bitwriter.c,
//! BSD-3-Clause, Copyright (c) 2010 The WebM Project authors; see THIRD_PARTY_NOTICES). Its
//! output must decode under the specification's process (9.2), which the tests implement
//! independently.

use crate::Overflow;

/// The probability, in 256ths, that a coded bit is 0. VP9 never codes with probability 0.
pub type Prob = u8;

/// The probability of an equiprobable bit.
pub const HALF: Prob = 128;

/// Codes bits with given probabilities into a caller-supplied buffer.
#[derive(Debug)]
pub struct BoolWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    /// The low end of the coding interval, holding `bits` pending bits above its low 24.
    low: u32,
    /// The interval's width, 128..=255 between calls.
    range: u32,
    /// Bits accumulated in `low` and not yet emitted, 0..=23 between calls. (libvpx counts the
    /// same quantity as `count = bits - 24`.)
    bits: u32,
    overflow: bool,
}

impl<'a> BoolWriter<'a> {
    /// Starts a coded segment in `buf`, with the leading marker bit (0) every decoder checks.
    pub fn new(buf: &'a mut [u8]) -> Self {
        let mut writer = Self {
            buf,
            pos: 0,
            low: 0,
            range: 255,
            bits: 0,
            overflow: false,
        };
        writer.write_bit(false);
        writer
    }

    /// Codes `bit`, which is 0 with probability `prob / 256`.
    pub fn write(&mut self, bit: bool, prob: Prob) {
        debug_assert!(prob != 0, "VP9 never codes with probability 0");
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let (mut low, mut range) = if bit {
            (self.low.wrapping_add(split), self.range - split)
        } else {
            (self.low, split)
        };
        // Renormalize the interval to 128..=255.
        let shift = range.leading_zeros() - 24;
        range <<= shift;
        let total = self.bits + shift;
        if total >= 24 {
            // A byte is complete: emit it, carrying into the bytes already written if the
            // interval's low end passed a byte boundary.
            let offset = 24 - self.bits;
            if (low << (offset - 1)) & 0x8000_0000 != 0 {
                self.propagate_carry();
            }
            let [byte, ..] = (low >> self.bits).to_le_bytes();
            self.push(byte);
            low <<= offset;
            low &= 0x00ff_ffff;
            low <<= total - 24;
            self.bits = total - 8;
        } else {
            low <<= shift;
            self.bits = total;
        }
        self.low = low;
        self.range = range;
    }

    /// The bits coded so far, those written and those waiting in the interval: each symbol adds
    /// the bits its renormalization shifts, so the difference between two positions is what the
    /// symbols between them cost.
    pub fn position(&self) -> u64 {
        u64::try_from(self.pos).unwrap_or(u64::MAX) * 8 + u64::from(self.bits)
    }

    /// Codes an equiprobable bit.
    pub fn write_bit(&mut self, bit: bool) {
        self.write(bit, HALF);
    }

    /// `L(n)`: the low `bits` bits of `value`, most significant first, each equiprobable.
    pub fn write_literal(&mut self, value: u32, bits: u32) {
        debug_assert!(
            bits <= 32 && (bits == 32 || value >> bits == 0),
            "{value} in {bits} bits"
        );
        for i in (0..bits).rev() {
            self.write_bit((value >> i) & 1 != 0);
        }
    }

    /// Ends the segment and returns the number of bytes written. The padding keeps the last
    /// byte from reading as a superframe index marker.
    pub fn finish(mut self) -> Result<usize, Overflow> {
        for _ in 0..32 {
            self.write_bit(false);
        }
        if self
            .pos
            .checked_sub(1)
            .and_then(|last| self.buf.get(last))
            .is_some_and(|&b| b & 0xe0 == 0xc0)
        {
            self.push(0);
        }
        if self.overflow {
            Err(Overflow)
        } else {
            Ok(self.pos)
        }
    }

    fn push(&mut self, byte: u8) {
        if self.overflow {
            return;
        }
        match self.buf.get_mut(self.pos) {
            Some(slot) => {
                *slot = byte;
                self.pos += 1;
            }
            None => self.overflow = true,
        }
    }

    fn propagate_carry(&mut self) {
        if self.overflow {
            return;
        }
        let mut end = self.pos;
        while let Some(index) = end.checked_sub(1) {
            let Some(byte) = self.buf.get_mut(index) else {
                return;
            };
            if *byte == 0xff {
                *byte = 0;
                end = index;
            } else {
                *byte += 1;
                return;
            }
        }
        // Unreachable: the leading marker bit keeps the first byte below 0x80, so no carry runs
        // past it.
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_rng::Rng;
    use std::vec::Vec;

    /// The specification's bool decoding process (9.2), written from the text rather than from
    /// the encoder.
    pub(crate) struct SpecDecoder<'a> {
        data: &'a [u8],
        bit_pos: usize,
        value: u64,
        range: u64,
        max_bits: i64,
        /// The bools read so far, the marker included.
        pub(crate) reads: usize,
    }

    impl<'a> SpecDecoder<'a> {
        pub(crate) fn new(data: &'a [u8]) -> Self {
            let mut d = Self {
                data,
                bit_pos: 0,
                value: 0,
                range: 255,
                max_bits: 8 * data.len() as i64 - 8,
                reads: 0,
            };
            d.value = d.read_raw(8);
            assert!(!d.read(HALF), "the marker bit must be 0");
            d
        }

        fn read_raw(&mut self, n: usize) -> u64 {
            let mut v = 0;
            for _ in 0..n {
                let byte = self.data.get(self.bit_pos / 8).copied().unwrap_or(0);
                v = (v << 1) | u64::from((byte >> (7 - self.bit_pos % 8)) & 1);
                self.bit_pos += 1;
            }
            v
        }

        pub(crate) fn read(&mut self, prob: Prob) -> bool {
            self.reads += 1;
            let split = 1 + (((self.range - 1) * u64::from(prob)) >> 8);
            let bit = if self.value < split {
                self.range = split;
                false
            } else {
                self.range -= split;
                self.value -= split;
                true
            };
            while self.range < 128 {
                let new_bit = if self.max_bits > 0 {
                    self.max_bits -= 1;
                    self.read_raw(1)
                } else {
                    0
                };
                self.range *= 2;
                self.value = (self.value << 1) + new_bit;
            }
            bit
        }

        pub(crate) fn read_literal(&mut self, bits: u32) -> u32 {
            (0..bits).fold(0, |v, _| (v << 1) | u32::from(self.read(HALF)))
        }
    }

    fn encode(symbols: &[(bool, Prob)]) -> Vec<u8> {
        // No symbol costs more than 8 bits (probability 1 or 255, against the odds).
        let mut buf = std::vec![0u8; symbols.len() + 64];
        let mut w = BoolWriter::new(&mut buf);
        for &(bit, prob) in symbols {
            w.write(bit, prob);
        }
        let len = w.finish().unwrap();
        buf.truncate(len);
        buf
    }

    /// Random symbols whose bits follow their probabilities, as real streams' do.
    fn random_symbols(rng: &mut Rng, len: usize) -> Vec<(bool, Prob)> {
        (0..len)
            .map(|_| {
                let prob = u8::try_from(1 + rng.below(255)).unwrap();
                (rng.below(256) >= u64::from(prob), prob)
            })
            .collect()
    }

    #[test]
    fn random_streams_round_trip_through_the_spec_decoder() {
        let mut rng = Rng::new(0x5eed);
        for case in 0..400 {
            let len =
                usize::try_from(rng.below(if case % 10 == 0 { 20_000 } else { 600 })).unwrap();
            let symbols = random_symbols(&mut rng, len);
            let coded = encode(&symbols);
            let mut d = SpecDecoder::new(&coded);
            for (i, &(bit, prob)) in symbols.iter().enumerate() {
                assert_eq!(d.read(prob), bit, "case {case} symbol {i} of {len}");
            }
            assert_ne!(
                coded.last().map(|b| b & 0xe0),
                Some(0xc0),
                "case {case} ends in a marker"
            );
        }
    }

    #[test]
    fn extreme_probabilities_and_long_carry_chains_round_trip() {
        // Probability 255 with 1 bits and probability 1 with 0 bits are the least likely
        // outcomes: each widens the interval's low end, the case that carries through runs of
        // 0xff bytes.
        let mut rng = Rng::new(7);
        let symbols: Vec<(bool, Prob)> = (0..50_000)
            .map(|i| match rng.below(4) {
                0 => (true, 255),
                1 => (false, 1),
                _ => (i % 3 == 0, u8::try_from(1 + rng.below(255)).unwrap()),
            })
            .collect();
        let coded = encode(&symbols);
        let mut d = SpecDecoder::new(&coded);
        for (i, &(bit, prob)) in symbols.iter().enumerate() {
            assert_eq!(d.read(prob), bit, "symbol {i}");
        }
    }

    #[test]
    fn literals_round_trip() {
        let mut buf = [0u8; 64];
        let mut w = BoolWriter::new(&mut buf);
        for (value, bits) in [
            (0, 1),
            (1, 1),
            (5, 3),
            (0xab, 8),
            (0x1234, 16),
            (u32::MAX, 32),
        ] {
            w.write_literal(value, bits);
        }
        let len = w.finish().unwrap();
        let mut d = SpecDecoder::new(&buf[..len]);
        for (value, bits) in [
            (0, 1),
            (1, 1),
            (5, 3),
            (0xab, 8),
            (0x1234, 16),
            (u32::MAX, 32),
        ] {
            assert_eq!(d.read_literal(bits), value);
        }
    }

    #[test]
    fn an_empty_segment_is_only_the_marker_and_padding() {
        let mut buf = [0xffu8; 8];
        let len = BoolWriter::new(&mut buf).finish().unwrap();
        assert!(
            len > 0 && buf[..len].iter().all(|&b| b == 0),
            "{:?}",
            &buf[..len]
        );
    }

    #[test]
    fn running_out_of_buffer_is_reported() {
        let mut rng = Rng::new(3);
        let symbols = random_symbols(&mut rng, 10_000);
        let mut buf = [0u8; 16];
        let mut w = BoolWriter::new(&mut buf);
        for &(bit, prob) in &symbols {
            w.write(bit, prob);
        }
        assert_eq!(w.finish(), Err(Overflow));
    }
}
