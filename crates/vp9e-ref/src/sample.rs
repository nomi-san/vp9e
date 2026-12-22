//! The samples the reference codes, whose type sets the bit depth of everything done with them.

use std::fmt::Debug;

use vp9e_core::header::Profile;

/// A sample of a picture: `u8` at 8 bits, the bitstream's profile 0, and `u16` at 10 bits, its
/// profile 2.
pub trait Sample: Copy + Debug + Default + Eq {
    const PROFILE: Profile;
    /// The specification's `BitDepth`.
    const BIT_DEPTH: u32 = Self::PROFILE.bit_depth();

    /// `value` clipped to a sample's range: the specification's `Clip1`.
    fn clip(value: i64) -> Self;

    fn value(self) -> i32;

    /// The bytes decoders write it as, and the GPU keeps it as: at 10 bits, a little-endian 16-bit
    /// word.
    fn bytes(self) -> impl Iterator<Item = u8>;

    /// The samples of which `bytes` holds the bytes.
    fn read(bytes: &[u8]) -> Vec<Self>;
}

impl Sample for u8 {
    const PROFILE: Profile = Profile::Zero;

    #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
    fn clip(value: i64) -> Self {
        value.clamp(0, 255) as Self
    }

    fn value(self) -> i32 {
        i32::from(self)
    }

    fn bytes(self) -> impl Iterator<Item = u8> {
        std::iter::once(self)
    }

    fn read(bytes: &[u8]) -> Vec<Self> {
        bytes.to_vec()
    }
}

impl Sample for u16 {
    const PROFILE: Profile = Profile::Two;

    #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=1023")]
    fn clip(value: i64) -> Self {
        value.clamp(0, 1023) as Self
    }

    fn value(self) -> i32 {
        i32::from(self)
    }

    fn bytes(self) -> impl Iterator<Item = u8> {
        self.to_le_bytes().into_iter()
    }

    fn read(bytes: &[u8]) -> Vec<Self> {
        let words = bytes.as_chunks::<2>().0;
        words.iter().map(|&b| Self::from_le_bytes(b)).collect()
    }
}
