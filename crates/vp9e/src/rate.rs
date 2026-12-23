//! A session's rate control settings, and the configuration of the rate control they give
//! ([`vp9e_core::rate`]).

use vp9e_core::header::Profile;
use vp9e_core::rate::{Config, Mode};

/// The best quantizer index a bitrate chooses by default, Chromium remoting's (D46): refinement
/// of a still picture stops there, as finer would spend bandwidth on differences that are hardly
/// seen, and changed content almost never goes finer at real-time bitrates anyway.
pub const DEFAULT_MIN_Q: u8 = 40;

/// The same for 10-bit frames, whose steps are finer at the finest indices: the index with
/// [`DEFAULT_MIN_Q`]'s step. At finer ones a dense key frame may have more to code than the entropy
/// coder has room for ([`crate::entropy::symbol_room`]).
pub const DEFAULT_MIN_Q_10: u8 = 46;

/// The same for HDR frames ([`crate::session::Color::Bt2020Pq`]). PQ spreads its codes evenly over
/// what an eye tells apart, where SDR's lie closest near white, so at one index an HDR picture
/// comes out further from its source as it is seen, a white page most of all. At this one it is as
/// close as an SDR picture at [`DEFAULT_MIN_Q_10`], for as many bits.
pub const DEFAULT_MIN_Q_HDR: u8 = 24;

/// How a session's frames get their quantizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RateMode {
    /// Every frame at this quantizer index, 1 to 255, unless the size cap needs a coarser one.
    ConstantQ(u8),
    /// A constant bitrate, in bits per second: libvpx's one-pass CBR.
    Cbr { bitrate: u32 },
}

/// The VBV (D8): its size, and its fullness when the stream starts, in frames at the frame rate
/// last given or in milliseconds. The fullness is at most the size.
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
    /// default; 10-bit frames should start from [`DEFAULT_MIN_Q_10`], or in HDR
    /// [`DEFAULT_MIN_Q_HDR`]. Refinement of unchanged content stops at the best (D45).
    pub q_range: (u8, u8),
    /// The largest frame: the smaller of this percentage of the raw 4:2:0 picture, a byte a sample
    /// at 10 bits too, and this many bytes, 75% and 6,000,000 by default, under every hardware
    /// decoder's limit found (D39, D42).
    /// A frame that would be larger is replaced, and so is one the entropy coder has no room for
    /// ([`crate::entropy::byte_room`]), about 30% of the raw picture from 640x360 up.
    pub max_frame_percent: u32,
    pub max_frame_bytes: u64,
}

/// What [`crate::session::Session::reconfigure`] changes of a session's rate: a field left `None`
/// stays as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RateChange {
    /// The bitrate, in bits per second.
    pub bitrate: Option<u32>,
    /// The frame rate, in frames per second: `frame_rate.0 / frame_rate.1`, from which the rate
    /// control goes on following timestamps that carry time.
    pub frame_rate: Option<(u32, u32)>,
    /// The VBV. Its fullness at the start counts only before the first frame.
    pub vbv: Option<Vbv>,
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

    /// These settings with `change` made to them; `None` at a constant quantizer, for which none
    /// of them count.
    pub(crate) fn changed(&self, change: &RateChange) -> Option<Self> {
        let RateMode::Cbr { bitrate } = self.mode else {
            return None;
        };
        Some(Self {
            mode: RateMode::Cbr {
                bitrate: change.bitrate.unwrap_or(bitrate),
            },
            frame_rate: change.frame_rate.unwrap_or(self.frame_rate),
            vbv: change.vbv.unwrap_or(self.vbv),
            ..*self
        })
    }

    /// The VBV's size and its fullness at the start, in bits; `None` when they overflow.
    pub(crate) fn vbv_bits(&self) -> Option<(u64, u64)> {
        let (num, den) = self.frame_rate;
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
        Some((bits(size)?, bits(initial)?))
    }

    /// The rate control's configuration for frames of `width` by `height` in `profile`, of screen
    /// content if `screen` and in HDR if `hdr`; `None` when a size overflows or the cap is none at
    /// all.
    pub(crate) fn config(
        &self,
        width: usize,
        height: usize,
        profile: Profile,
        screen: bool,
        hdr: bool,
    ) -> Option<Config> {
        if self.max_frame_percent == 0 || self.max_frame_bytes == 0 {
            return None;
        }
        let mode = match self.mode {
            RateMode::ConstantQ(q) => Mode::ConstantQ(q),
            RateMode::Cbr { bitrate } => Mode::Cbr {
                bitrate: bitrate.into(),
            },
        };
        let (vbv, vbv_initial) = self.vbv_bits()?;
        let (width_u, height_u) = (u64::try_from(width).ok()?, u64::try_from(height).ok()?);
        let raw = width_u
            .checked_mul(height_u)?
            .checked_add(2 * width_u.div_ceil(2) * height_u.div_ceil(2))?;
        Some(Config {
            mode,
            width: u32::try_from(width).ok()?,
            height: u32::try_from(height).ok()?,
            profile,
            frame_rate: self.frame_rate,
            ticks_per_second: self.ticks_per_second,
            vbv,
            vbv_initial,
            q_range: self.q_range,
            screen,
            hdr,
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
        let cap = |w, h| rate.config(w, h, Profile::Zero, false, false).unwrap().cap;
        // 75% of 1080p's raw 3,110,400 bytes; 4K's 75% is over 6 MB.
        assert_eq!(cap(1920, 1080), 2_332_800);
        assert_eq!(cap(3840, 2160), 6_000_000);
        // Odd sizes count their chroma rounded up.
        assert_eq!(cap(3, 3), (9 + 2 * 4) * 75 / 100);
        // Samples count a byte each at 10 bits too: the entropy coder's room and the decoders'
        // limits do not grow with the depth.
        let ten = rate.config(1920, 1080, Profile::Two, false, false).unwrap();
        assert_eq!((ten.profile, ten.cap), (Profile::Two, 2_332_800));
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
            assert!(
                zero.config(1920, 1080, Profile::Zero, false, false)
                    .is_none()
            );
        }
    }

    #[test]
    fn a_change_keeps_what_it_does_not_name() {
        let rate = Rate::cbr(6_000_000, (60, 1));
        let none = RateChange::default();
        assert_eq!(rate.changed(&none), Some(rate));
        // A VBV of a frame stays one, at each of the rates.
        let slower = RateChange {
            bitrate: Some(3_000_000),
            ..none
        };
        let slow = rate.changed(&slower).unwrap();
        assert_eq!(slow, Rate::cbr(3_000_000, (60, 1)));
        assert_eq!(slow.vbv_bits(), Some((50_000, 50_000)));
        let rarer = RateChange {
            frame_rate: Some((30, 1)),
            ..none
        };
        let rare = slow.changed(&rarer).unwrap();
        assert_eq!(rare, Rate::cbr(3_000_000, (30, 1)));
        assert_eq!(rare.vbv_bits(), Some((100_000, 100_000)));
        // One of half a second stays that.
        let vbv = Vbv::Millis {
            size: 500,
            initial: 250,
        };
        let longer = RateChange {
            vbv: Some(vbv),
            ..none
        };
        let long = rare.changed(&longer).unwrap();
        assert_eq!(long, Rate { vbv, ..rare });
        let half = long.changed(&slower).and_then(|rate| rate.vbv_bits());
        assert_eq!(half, Some((1_500_000, 750_000)));
        assert_eq!(Rate::constant_q(100).changed(&slower), None);
    }
}
