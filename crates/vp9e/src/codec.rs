//! The codec string a viewer's decoder is configured with, `vp09.02.41.10.00.09.16.09.00` say: the
//! profile, the level, the bits of a sample, the chroma format, the colour primaries, the
//! transfer, the matrix and whether the range is full, as the "VP Codec ISO Media File Format
//! Binding" lays them out. A stream itself names only its matrix, and Chrome takes its colours from
//! the string alone, so the string always has every field.

use std::fmt;

use vp9e_core::header::Profile;

use crate::rate::{Rate, RateMode};
use crate::session::{Color, SessionParams};

/// A stream as its codec string names it, which [`fmt::Display`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codec {
    pub profile: Profile,
    /// The level, 41 for level 4.1: the first that holds the stream's size, luma samples a second
    /// and bitrate, or 62, the last. Browsers ask only that it exists.
    pub level: u8,
    pub color: Color,
}

impl Codec {
    /// A session's stream, at `rate`.
    pub(crate) fn new(params: &SessionParams, rate: &Rate) -> Self {
        Self {
            profile: params.profile,
            level: level(params.width, params.height, rate),
            color: params.color,
        }
    }
}

impl fmt::Display for Codec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let profile = match self.profile {
            Profile::Zero => 0,
            Profile::Two => 2,
        };
        // Primaries, transfer and matrix as ITU-T H.273 numbers them, in limited range.
        let (primaries, transfer, matrix) = match self.color {
            Color::Bt709 => (1, 1, 1),
            Color::Bt2020Pq => (9, 16, 9),
        };
        // Chroma 00, sited between two rows but on a column. The other 4:2:0, 01, is on a row too;
        // the converters average four pixels, which is between columns as well.
        write!(
            f,
            "vp09.{profile:02}.{:02}.{:02}.00.{primaries:02}.{transfer:02}.{matrix:02}.00",
            self.level,
            self.profile.bit_depth(),
        )
    }
}

/// The levels of <https://www.webmproject.org/vp9/levels/>: each one's number, and the most luma
/// samples a second, luma samples a picture, samples each way and kilobits a second it holds.
const LEVELS: [(u8, u64, u64, usize, u32); 14] = [
    (10, 829_440, 36_864, 512, 200),
    (11, 2_764_800, 73_728, 768, 800),
    (20, 4_608_000, 122_880, 960, 1_800),
    (21, 9_216_000, 245_760, 1_344, 3_600),
    (30, 20_736_000, 552_960, 2_048, 7_200),
    (31, 36_864_000, 983_040, 2_752, 12_000),
    (40, 83_558_400, 2_228_224, 4_160, 18_000),
    (41, 160_432_128, 2_228_224, 4_160, 30_000),
    (50, 311_951_360, 8_912_896, 8_384, 60_000),
    (51, 588_251_136, 8_912_896, 8_384, 120_000),
    (52, 1_176_502_272, 8_912_896, 8_384, 180_000),
    (60, 1_176_502_272, 35_651_584, 16_832, 180_000),
    (61, 2_353_004_544, 35_651_584, 16_832, 240_000),
    (62, 4_706_009_088, 35_651_584, 16_832, 480_000),
];

/// The level of frames of `width` by `height` at `rate`. A constant quantizer has no bitrate to
/// count.
fn level(width: usize, height: usize, rate: &Rate) -> u8 {
    let samples = width as u64 * height as u64;
    let (num, den) = rate.frame_rate;
    let bitrate = match rate.mode {
        RateMode::ConstantQ(_) => 0,
        RateMode::Cbr { bitrate } => bitrate,
    };
    LEVELS
        .iter()
        .find(|&&(_, second, picture, breadth, kilobits)| {
            u128::from(samples) * u128::from(num) <= u128::from(second) * u128::from(den)
                && samples <= picture
                && width.max(height) <= breadth
                && bitrate <= 1000 * kilobits
        })
        .map_or(62, |&(level, ..)| level)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The level of frames of a size, at a frame rate and a bitrate.
    fn at((width, height): (usize, usize), frame_rate: (u32, u32), bitrate: u32) -> u8 {
        level(width, height, &Rate::cbr(bitrate, frame_rate))
    }

    /// The frame sizes and rates the levels' page gives as examples of each.
    #[test]
    fn the_levels_examples_take_their_levels() {
        for (level, size, fps) in [
            (10, (256, 144), 15),
            (11, (384, 192), 30),
            (20, (480, 256), 30),
            (21, (640, 384), 30),
            (30, (1080, 512), 30),
            (31, (1280, 768), 30),
            (40, (2048, 1088), 30),
            (41, (2048, 1088), 60),
            (50, (4096, 2176), 30),
            (51, (4096, 2176), 60),
            (52, (4096, 2176), 120),
            (60, (8192, 4352), 30),
            (61, (8192, 4352), 60),
            (62, (8192, 4352), 120),
        ] {
            assert_eq!(at(size, (fps, 1), 1), level, "{size:?} at {fps}");
        }
    }

    /// Each limit of the levels holds what is exactly at it, and what is one past it takes the next
    /// level whose limit is higher.
    #[test]
    fn a_stream_past_a_limit_takes_a_higher_level() {
        let small = (64, 64);
        for (kilobits, level, next) in [
            (200, 10, 11),
            (800, 11, 20),
            (1_800, 20, 21),
            (3_600, 21, 30),
            (7_200, 30, 31),
            (12_000, 31, 40),
            (18_000, 40, 41),
            (30_000, 41, 50),
            (60_000, 50, 51),
            (120_000, 51, 52),
            (180_000, 52, 61),
            (240_000, 61, 62),
            (480_000, 62, 62),
        ] {
            assert_eq!(at(small, (1, 1), 1000 * kilobits), level, "{kilobits}");
            assert_eq!(at(small, (1, 1), 1000 * kilobits + 1), next, "{kilobits}");
        }
        for (second, level, next) in [
            (829_440, 10, 11),
            (2_764_800, 11, 20),
            (4_608_000, 20, 21),
            (9_216_000, 21, 30),
            (20_736_000, 30, 31),
            (36_864_000, 31, 40),
            (83_558_400, 40, 41),
            (160_432_128, 41, 50),
            (311_951_360, 50, 51),
            (588_251_136, 51, 52),
            (1_176_502_272, 52, 61),
            (2_353_004_544, 61, 62),
        ] {
            assert_eq!(at(small, (second, 64 * 64), 1), level, "{second}");
            assert_eq!(at(small, (second + 1, 64 * 64), 1), next, "{second}");
        }
        for (breadth, level, next) in [
            (512, 10, 11),
            (768, 11, 20),
            (960, 20, 21),
            (1_344, 21, 30),
            (2_048, 30, 31),
            (2_752, 31, 40),
            (4_160, 40, 50),
            (8_384, 50, 60),
            (16_832, 60, 62),
        ] {
            for size in [(breadth, 1), (1, breadth)] {
                assert_eq!(at(size, (1, 1), 1), level, "{size:?}");
            }
            for size in [(breadth + 1, 1), (1, breadth + 1)] {
                assert_eq!(at(size, (1, 1), 1), next, "{size:?}");
            }
        }
        for ((width, height), level, next) in [
            ((256, 144), 10, 11),
            ((256, 288), 11, 20),
            ((256, 480), 20, 21),
            ((256, 960), 21, 30),
            ((512, 1080), 30, 31),
            ((1024, 960), 31, 40),
            ((2048, 1088), 40, 50),
            ((4096, 2176), 50, 60),
            ((8192, 4352), 60, 62),
        ] {
            assert_eq!(at((width, height), (1, 1), 1), level, "{width}x{height}");
            assert_eq!(at((width, height + 1), (1, 1), 1), next, "{width}x{height}");
        }
        // What no level holds, and a constant quantizer, which has no bitrate to count.
        assert_eq!(at((65536, 65536), (u32::MAX, 1), u32::MAX), 62);
        let rate = Rate {
            frame_rate: (60, 1),
            ..Rate::constant_q(1)
        };
        assert_eq!(level(1920, 1080, &rate), 41);
    }

    #[test]
    fn strings_have_every_field() {
        let string = |profile, color, size: (usize, usize), bitrate| {
            let rate = Rate::cbr(bitrate, (60, 1));
            let params = SessionParams {
                profile,
                color,
                ..SessionParams::new(size.0, size.1, rate)
            };
            Codec::new(&params, &rate).to_string()
        };
        let (zero, two) = (Profile::Zero, Profile::Two);
        let hd = (1920, 1080);
        for (codec, expected) in [
            (
                string(zero, Color::Bt709, hd, 20_000_000),
                "vp09.00.41.08.00.01.01.01.00",
            ),
            (
                string(two, Color::Bt709, hd, 20_000_000),
                "vp09.02.41.10.00.01.01.01.00",
            ),
            (
                string(two, Color::Bt2020Pq, hd, 50_000_000),
                "vp09.02.50.10.00.09.16.09.00",
            ),
            (
                string(two, Color::Bt2020Pq, (3840, 2160), 60_000_000),
                "vp09.02.51.10.00.09.16.09.00",
            ),
        ] {
            assert_eq!(codec, expected);
        }
    }
}
