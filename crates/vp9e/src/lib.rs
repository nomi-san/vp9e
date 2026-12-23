//! A realtime VP9 encoder on GPU compute: the safe Rust API.
//!
//! The C ABI in `vp9e-sdk` is a thin layer over this crate.

#![cfg_attr(test, allow(clippy::cast_possible_truncation))]

pub mod codec;
#[cfg(windows)]
mod d3d11;
pub mod entropy;
pub mod estimate;
pub mod frame;
pub mod inter;
pub mod intra;
pub mod loopfilter;
pub mod motion;
pub mod pick;
#[cfg(windows)]
pub mod priority;
pub mod rate;
pub mod recovery;
pub mod replace;
#[cfg(windows)]
pub mod runtime;
pub mod session;
pub mod source;
pub mod statics;

/// A semantic version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u16,
    pub minor: u16,
    pub patch: u16,
}

impl Version {
    /// The version packed as `major << 22 | minor << 12 | patch`, the layout Vulkan uses, so
    /// it orders correctly as a plain integer.
    pub const fn packed(self) -> u32 {
        ((self.major as u32) << 22)
            | ((self.minor as u32 & 0x3ff) << 12)
            | (self.patch as u32 & 0xfff)
    }
}

/// The version of this library.
pub const VERSION: Version = Version {
    major: parse_u16(env!("CARGO_PKG_VERSION_MAJOR")),
    minor: parse_u16(env!("CARGO_PKG_VERSION_MINOR")),
    patch: parse_u16(env!("CARGO_PKG_VERSION_PATCH")),
};

/// Parses a decimal version component at compile time.
const fn parse_u16(s: &str) -> u16 {
    let bytes = s.as_bytes();
    let mut value: u16 = 0;
    let mut i = 0;
    while i < bytes.len() {
        value = value * 10 + (bytes[i] - b'0') as u16;
        i += 1;
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_the_manifest() {
        let text = env!("CARGO_PKG_VERSION");
        let expected = format!("{}.{}.{}", VERSION.major, VERSION.minor, VERSION.patch);
        assert_eq!(text, expected);
    }

    #[test]
    fn packed_version_orders_like_the_triple() {
        let a = Version {
            major: 0,
            minor: 9,
            patch: 4095,
        };
        let b = Version {
            major: 0,
            minor: 10,
            patch: 0,
        };
        let c = Version {
            major: 1,
            minor: 0,
            patch: 0,
        };
        assert!(a.packed() < b.packed() && b.packed() < c.packed());
    }
}
