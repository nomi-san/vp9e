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
        clippy::panic,
        clippy::cast_possible_truncation
    )
)]

#[cfg(test)]
extern crate std;

pub mod bits;
pub mod block;
pub mod bool_coder;
pub mod compressed;
pub mod cost;
pub mod frame;
pub mod header;
pub mod ivf;
pub mod loopfilter;
pub mod modes;
mod mv;
pub mod mvref;
pub mod probs;
pub mod quant;
pub mod rate;
mod sink;
pub mod tables;
mod tile;
pub mod tokens;
pub mod updates;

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

/// Something that cannot be written as given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteError {
    /// A value is outside the range its syntax element can carry.
    OutOfRange(&'static str),
    /// Values contradict each other, or the bitstream has no way to say them.
    Inconsistent(&'static str),
    /// A feature not implemented yet.
    Unsupported(&'static str),
    /// The output buffer is too small.
    Overflow,
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(field) => write!(f, "out of range: {field}"),
            Self::Inconsistent(what) => write!(f, "inconsistent: {what}"),
            Self::Unsupported(what) => write!(f, "not supported yet: {what}"),
            Self::Overflow => f.write_str("output buffer too small"),
        }
    }
}

impl core::error::Error for WriteError {}

/// `Ok` when `ok` holds, otherwise `error`.
pub(crate) fn check(ok: bool, error: WriteError) -> Result<(), WriteError> {
    if ok { Ok(()) } else { Err(error) }
}

impl From<Overflow> for WriteError {
    fn from(Overflow: Overflow) -> Self {
        Self::Overflow
    }
}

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
