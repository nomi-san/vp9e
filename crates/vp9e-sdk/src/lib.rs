//! The C ABI: `vp9e.dll` and `include/vp9e.h`, a thin layer over the `vp9e` crate.
//!
//! Names here follow the header's C conventions, the one place in the workspace that does. Every
//! entry point catches unwinding at the boundary: a panic crossing into a C caller would be
//! undefined behaviour in someone else's process.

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

use std::panic::{UnwindSafe, catch_unwind};

/// A call's outcome. Zero is success; every failure keeps its number across releases.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum vp9e_status {
    VP9E_OK = 0,
    /// An argument is null, out of range, or inconsistent with another.
    VP9E_ERROR_INVALID_ARGUMENT = 1,
    /// The library failed internally; the failure was contained at the call.
    VP9E_ERROR_INTERNAL = 2,
}

/// Runs an entry point's body, turning a panic into `fallback`.
fn guard<T>(fallback: T, body: impl FnOnce() -> T + UnwindSafe) -> T {
    catch_unwind(body).unwrap_or(fallback)
}

/// The library's version, packed as `major << 22 | minor << 12 | patch` so that later versions
/// compare greater as plain integers.
#[unsafe(no_mangle)]
pub extern "C" fn vp9e_get_version() -> u32 {
    guard(0, || api::VERSION.packed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_version_is_the_api_crate_version() {
        assert_eq!(vp9e_get_version(), api::VERSION.packed());
    }

    #[test]
    #[expect(clippy::panic, reason = "the panic is what the guard must contain")]
    fn a_panic_becomes_the_fallback() {
        assert_eq!(
            guard(vp9e_status::VP9E_ERROR_INTERNAL, || panic!("contained")),
            vp9e_status::VP9E_ERROR_INTERNAL
        );
    }
}
