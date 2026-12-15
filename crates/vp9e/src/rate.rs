//! A session's rate control settings, and the configuration of the rate control they give
//! ([`vp9e_core::rate`]).

use vp9e_core::rate::{Config, Mode};

/// The best quantizer index a bitrate chooses by default, Chromium remoting's (D46): refinement
/// of a still picture stops there, as finer would spend bandwidth on differences that are hardly
/// seen, and changed content almost never goes finer at real-time bitrates anyway.
pub const DEFAULT_MIN_Q: u8 = 40;

/// How a session's frames get their quantizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RateMode {
    /// Every frame at this quantizer index, 1 to 255, unless the size cap needs a coarser one.
    ConstantQ(u8),
    /// A constant bitrate, in bits per second: libvpx's one-pass CBR.
    Cbr { bitrate: u32 },
}

/// The VBV (D8): its size, and its fullness when the stream starts, in frames at the starting
/// frame rate or in milliseconds. The fullness is at most the size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Vbv {
    Frames { size: u32, initial: u32 },
    Millis { size: u32, initial: u32 },
}

impl Vbv {
    /// One frame, full at the start: the ultra-low-latency default (D8).
    pub const ONE_FRAME: Self = Self::Frames {
        size: 1,
        initial: 1,
    };
}

/// A session's rate control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rate {
    pub mode: RateMode,
    /// The frame rate to start from, in frames per second: `frame_rate.0 / frame_rate.1`.
    pub frame_rate: (u32, u32),
    /// Ticks per second of the inputs' timestamps, which the rate control then follows the frame
    /// rate by (D40); zero when they carry no time, and the rate stays at `frame_rate`.
    pub ticks_per_second: u64,
    pub vbv: Vbv,
    /// The quantizer indices a bitrate may choose from, best first: [`DEFAULT_MIN_Q`] and 255 by
    /// default. Refinement of unchanged content stops at the best (D45).
    pub q_range: (u8, u8),
    /// The largest frame: the smaller of this percentage of the raw 4:2:0 picture and this many
    /// bytes, 75% and 6,000,000 by default, under every hardware decoder's limit found (D39, D42).
    /// A frame that would be larger is replaced, and so is one the entropy coder has no room for
    /// ([`crate::entropy::byte_room`]), about 30% of the raw picture from 640x360 up.
    pub max_frame_percent: u32,
    pub max_frame_bytes: u64,
}

impl Rate {
    /// Every frame at quantizer index `q`, with the defaults.
    pub const fn constant_q(q: u8) -> Self {
        Self {
            mode: RateMode::ConstantQ(q),
            frame_rate: (60, 1),
            ticks_per_second: 0,
            vbv: Vbv::ONE_FRAME,
            q_range: (DEFAULT_MIN_Q, 255),
            max_frame_percent: 75,
            max_frame_bytes: 6_000_000,
        }
    }

    /// `bitrate` bits per second at `frame_rate` frames per second, with the defaults.
    pub const fn cbr(bitrate: u32, frame_rate: (u32, u32)) -> Self {
        Self {
            mode: RateMode::Cbr { bitrate },
            frame_rate,
            ..Self::constant_q(1)
        }
    }

    /// The rate control's configuration for frames of `width` by `height`, of screen content if
    /// `screen`; `None` when a size overflows or the cap is none at all.
    pub(crate) fn config(&self, width: usize, height: usize, screen: bool) -> Option<Config> {
        if self.max_frame_percent == 0 || self.max_frame_bytes == 0 {
            return None;
        }
        let (num, den) = self.frame_rate;
        let mode = match self.mode {
            RateMode::ConstantQ(q) => Mode::ConstantQ(q),
            RateMode::Cbr { bitrate } => Mode::Cbr {
                bitrate: bitrate.into(),
            },
        };
        let bitrate = match self.mode {
            RateMode::ConstantQ(_) => 0,
            RateMode::Cbr { bitrate } => u64::from(bitrate),
        };
        // A VBV's frames or milliseconds, in bits.
        let bits = |amount: u32| -> Option<u64> {
            let amount = u64::from(amount);
            match self.vbv {
                Vbv::Frames { .. } => amount
                    .checked_mul(bitrate)?
                    .checked_mul(den.into())?
                    .checked_div(num.into()),
                Vbv::Millis { .. } => Some(amount.checked_mul(bitrate)? / 1000),
            }
        };
        let (size, initial) = match self.vbv {
            Vbv::Frames { size, initial } | Vbv::Millis { size, initial } => (size, initial),
        };
        let (width_u, height_u) = (u64::try_from(width).ok()?, u64::try_from(height).ok()?);
        let raw = width_u
            .checked_mul(height_u)?
            .checked_add(2 * width_u.div_ceil(2) * height_u.div_ceil(2))?;
        Some(Config {
            mode,
            width: u32::try_from(width).ok()?,
            height: u32::try_from(height).ok()?,
            frame_rate: self.frame_rate,
            ticks_per_second: self.ticks_per_second,
            vbv: bits(size)?,
            vbv_initial: bits(initial)?,
            q_range: self.q_range,
            screen,
            cap: (raw.checked_mul(self.max_frame_percent.into())? / 100).min(self.max_frame_bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_is_the_smaller_of_its_two_limits() {
        let rate = Rate::cbr(10_000_000, (60, 1));
        let cap = |w, h| rate.config(w, h, false).unwrap().cap;
        // 75% of 1080p's raw 3,110,400 bytes; 4K's 75% is over 6 MB.
        assert_eq!(cap(1920, 1080), 2_332_800);
        assert_eq!(cap(3840, 2160), 6_000_000);
        // Odd sizes count their chroma rounded up.
        assert_eq!(cap(3, 3), (9 + 2 * 4) * 75 / 100);
        for zero in [
            Rate {
                max_frame_percent: 0,
                ..rate
            },
            Rate {
                max_frame_bytes: 0,
                ..rate
            },
        ] {
            assert!(zero.config(1920, 1080, false).is_none());
        }
    }
}
