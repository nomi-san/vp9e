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
