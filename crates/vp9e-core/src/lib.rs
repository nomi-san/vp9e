//! The bitstream and rate-control core: the bool coder, frame headers, probability tables,
//! symbol contexts and rate control.
//!
//! Nothing here touches a GPU, a thread, a clock or the operating system. Time and measured
//! frame sizes arrive as parameters, which keeps every decision deterministic and lets the
//! crate test on any machine. `no_std` is the enforcement: clocks, threads and I/O are
//! unavailable by construction rather than by review.

#![no_std]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::mem_forget
)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic
    )
)]

#[cfg(test)]
extern crate std;

pub mod bits;
pub mod bool_coder;
pub mod compressed;
pub mod header;
pub mod ivf;
pub mod probs;
pub mod tables;

use core::fmt;

/// The output buffer was too small for what was written into it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Overflow;

impl fmt::Display for Overflow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("output buffer too small")
    }
}

impl core::error::Error for Overflow {}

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
