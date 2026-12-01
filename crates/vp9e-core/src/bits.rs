//! The plain bit writer: the uncompressed frame header is written most significant bit first,
//! with the specification's `f(n)` and `su(n)` descriptors.

use crate::Overflow;

/// Writes bits into a caller-supplied buffer, most significant bit of each byte first.
#[derive(Debug)]
pub struct BitWriter<'a> {
    buf: &'a mut [u8],
    bit: usize,
    overflow: bool,
}

impl<'a> BitWriter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            bit: 0,
            overflow: false,
        }
    }

    /// One bit.
    pub fn write_bit(&mut self, bit: bool) {
        let shift = 7 - self.bit % 8;
        match self.buf.get_mut(self.bit / 8) {
            Some(byte) => {
                // A byte is cleared when its first bit is written, so trailing bits are zero.
                if shift == 7 {
                    *byte = 0;
                }
                *byte |= u8::from(bit) << shift;
            }
            None => self.overflow = true,
        }
        self.bit += 1;
    }

    /// `f(n)`: the low `bits` bits of `value`, most significant first.
    pub fn write_literal(&mut self, value: u32, bits: u32) {
        debug_assert!(
            bits <= 32 && (bits == 32 || value >> bits == 0),
            "{value} in {bits} bits"
        );
        for i in (0..bits).rev() {
            self.write_bit((value >> i) & 1 != 0);
        }
    }

    /// `su(n)`: the magnitude of `value` in `bits` bits, then its sign.
    pub fn write_signed(&mut self, value: i32, bits: u32) {
        self.write_literal(value.unsigned_abs(), bits);
        self.write_bit(value < 0);
    }

    /// Bits written so far.
    pub fn bit_position(&self) -> usize {
        self.bit
    }

    /// Ends the bitstream at the next byte boundary, with zero bits as padding, and returns the
    /// number of bytes written.
    pub fn finish(self) -> Result<usize, Overflow> {
        if self.overflow {
            return Err(Overflow);
        }
        Ok(self.bit.div_ceil(8))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_are_most_significant_bit_first() {
        let mut buf = [0xaa; 4];
        let mut w = BitWriter::new(&mut buf);
        w.write_literal(0b10, 2);
        w.write_literal(0x49, 8);
        w.write_bit(true);
        assert_eq!(w.finish(), Ok(2));
        // 10 01001001 1 then five zero bits of padding.
        assert_eq!(buf[..2], [0b1001_0010, 0b0110_0000]);
    }

    #[test]
    fn signed_values_are_magnitude_then_sign() {
        let mut buf = [0; 2];
        let mut w = BitWriter::new(&mut buf);
        w.write_signed(-5, 4);
        w.write_signed(3, 4);
        assert_eq!(w.finish(), Ok(2));
        assert_eq!(buf, [0b0101_1001, 0b1000_0000]);
    }

    #[test]
    fn writing_past_the_end_is_reported() {
        let mut buf = [0; 1];
        let mut w = BitWriter::new(&mut buf);
        w.write_literal(0x1ff, 9);
        assert_eq!(w.finish(), Err(Overflow));
    }
}
