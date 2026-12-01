//! CPU reference implementations of every bit-exact stage of the encoder: transforms,
//! quantization, prediction, the loop filter, contexts and tokens.
//!
//! Each GPU kernel that must match the decoder is property-tested against its reference here,
//! on random inputs, on every GPU runtime. The references favour obvious correctness over
//! speed and follow the specification's integer arithmetic step by step.

#![cfg_attr(test, allow(clippy::cast_possible_truncation))]

pub mod encoder;
pub mod fdct;
pub mod intra;
pub mod quant;
pub mod transform;

#[cfg(test)]
pub(crate) mod test_rng {
    /// A small deterministic generator for randomized tests: xorshift64*.
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        pub(crate) fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// A value in `0..bound`.
        pub(crate) fn below(&mut self, bound: u64) -> u64 {
            self.next_u64() % bound
        }
    }
}
