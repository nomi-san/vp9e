//! HDR pictures into the encoder's source picture: half-float scRGB, or HDR10's R10G10B10A2, to
//! 10-bit planar 4:2:0 in BT.2020 with PQ and limited range, laid out as [`crate::color`]'s
//! pictures are. A picture larger than the frame is first scaled down to it ([`scale_hdr`]). The
//! GPU's kernels must produce exactly these samples.
//!
//! The arithmetic is integer, so that every backend agrees bit for bit. Light is linear, in units
//! of 2^-24 of scRGB's 80 nits, the smallest step of a half float, up to PQ's 10,000 nits. A signal
//! is PQ's (SMPTE ST 2084) in 16 bits, full range.

use vp9e_core::tables::pq::{PQ_LIGHTS, PQ_SIGNALS};

use crate::color::{axis, mean, rgb_to_picture, weights};
use crate::encoder::Picture;

/// PQ's 10,000 nits.
const MOST: u32 = 125 << 24;

/// BT.709's primaries in BT.2020's (BT.2087), a row for each component there, in 16 bits; each row
/// sums to 1, so every grey stays grey.
const TO_2020: [[i64; 3]; 3] = [
    [41118, 21580, 2838],
    [4528, 60263, 745],
    [1074, 5768, 58694],
];

/// BT.2020's luma weights scaled to the 876 codes of limited range, for signals of 16 bits, in
/// 22-bit fixed point.
const Y: [u64; 3] = [14728, 38012, 3325];
/// The chroma weights, scaled to 896 codes, for the sum of four signals, in 21-bit fixed point;
/// each row sums to zero, so every grey is exactly 512.
const U: [i64; 3] = [-1001, -2583, 3584];
const V: [i64; 3] = [3584, -3296, -288];

/// The pixels of an HDR picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Half floats of red, green, blue and alpha: linear light in BT.709's primaries, 1.0 at 80
    /// nits, negative in a component outside them.
    Rgba16f,
    /// Red, green and blue of 10 bits from the lowest up, and alpha: PQ in BT.2020's primaries,
    /// full range.
    Rgb10a2,
}

impl Format {
    /// The bytes of a pixel.
    pub fn bytes(self) -> usize {
        match self {
            Self::Rgba16f => 8,
            Self::Rgb10a2 => 4,
        }
    }
}

/// The light of a half float, exact but held to 10,000 nits either way. A NaN has none.
pub fn light_of(half: u16) -> i32 {
    let (exponent, mantissa) = (half >> 10 & 31, u32::from(half & 1023));
    let light = match exponent {
        0 => mantissa,
        31 if mantissa != 0 => 0,
        // 128 of scRGB's units and more.
        22.. => MOST,
        _ => ((1024 + mantissa) << (exponent - 1)).min(MOST),
    };
    let light = i32::try_from(light).unwrap_or(i32::MAX);
    if half >> 15 == 0 { light } else { -light }
}

/// Light in BT.709's primaries in BT.2020's. What a colour lacks outside BT.2020 is zero.
fn light_2020(rgb: [i32; 3]) -> [u32; 3] {
    TO_2020.map(|row| {
        let sum: i64 = row.iter().zip(rgb).map(|(w, v)| w * i64::from(v)).sum();
        u32::try_from((sum + (1 << 15)) >> 16).unwrap_or(0)
    })
}

/// The signal of `light`, along the straight line through its interval of [`PQ_SIGNALS`].
pub fn signal(light: u32) -> u16 {
    let shift = (light.max(32).ilog2() - 5) as usize;
    let index = 32 * shift + (light >> shift) as usize;
    let rest = u64::from(light) % (1 << shift);
    let interval = u64::from(PQ_SIGNALS[index]);
    let step = ((interval >> 16) * (rest << 16 >> shift) + (1 << 15)) >> 16;
    u16::try_from((interval & 0xffff) + step).unwrap_or(u16::MAX)
}

fn luma(signals: [u16; 3]) -> u16 {
    let sum: u64 = Y.iter().zip(signals).map(|(w, s)| w * u64::from(s)).sum();
    u16::try_from(64 + ((sum + (1 << 21)) >> 22)).unwrap_or(u16::MAX)
}

/// The chroma of a block from the sums of its four pixels' signals.
fn chroma(weights: &[i64; 3], sums: [i32; 3]) -> u16 {
    let sum: i64 = weights
        .iter()
        .zip(sums)
        .map(|(w, s)| w * i64::from(s))
        .sum();
    u16::try_from(512 + ((sum + (1 << 20)) >> 21)).unwrap_or(0)
}

/// Pixel (x, y) of a picture in half floats, rows `pitch` bytes apart, as light in BT.2020.
fn rgba16f(pixels: &[u8], pitch: usize, x: usize, y: usize) -> [u32; 3] {
    let at = y * pitch + x * 8;
    let half = |i: usize| {
        light_of(u16::from_le_bytes([
            pixels[at + 2 * i],
            pixels[at + 2 * i + 1],
        ]))
    };
    light_2020([half(0), half(1), half(2)])
}

/// The 10-bit codes of pixel (x, y) of a picture in R10G10B10A2, rows `pitch` bytes apart.
fn rgb10a2(pixels: &[u8], pitch: usize, x: usize, y: usize) -> [u16; 3] {
    let at = y * pitch + x * 4;
    let word = [0, 1, 2, 3].map(|i| u32::from(pixels[at + i]) << (8 * i));
    let word: u32 = word.iter().sum();
    [0, 10, 20].map(|shift| (word >> shift & 1023) as u16)
}

/// Converts a `width` by `height` HDR picture, rows `pitch` bytes apart.
pub fn hdr_to_picture(
    format: Format,
    pixels: &[u8],
    pitch: usize,
    width: usize,
    height: usize,
) -> Picture<u16> {
    let pixel = |x: usize, y: usize| match format {
        Format::Rgba16f => rgba16f(pixels, pitch, x, y).map(signal),
        // Codes of 10 bits stretched to 16, 1023 to 65535.
        Format::Rgb10a2 => rgb10a2(pixels, pitch, x, y).map(|c| c << 6 | c >> 4),
    };
    let uv = |sums: [i32; 3]| [chroma(&U, sums), chroma(&V, sums)];
    rgb_to_picture(width, height, pixel, luma, uv)
}

/// Scales an HDR picture, rows `pitch` bytes apart, down to `to_width` by `to_height`, no larger
/// either way, into R10G10B10A2, rows packed: by area averaging as [`crate::color::scale_down`]
/// does it, but of light, which PQ's signals are not proportional to.
pub fn scale_hdr(
    format: Format,
    pixels: &[u8],
    pitch: usize,
    (width, height): (usize, usize),
    (to_width, to_height): (usize, usize),
) -> Vec<u8> {
    let light = |x: usize, y: usize| match format {
        Format::Rgba16f => rgba16f(pixels, pitch, x, y),
        Format::Rgb10a2 => rgb10a2(pixels, pitch, x, y).map(|c| PQ_LIGHTS[usize::from(c)]),
    };
    let (sx, sy) = (axis(width, to_width), axis(height, to_height));
    let mut out = Vec::with_capacity(4 * to_width * to_height);
    for y in 0..to_height {
        for x in 0..to_width {
            let mut sums = [0; 3];
            for (row, wy) in weights(y, sy) {
                let mut line = [0; 3];
                for (col, wx) in weights(x, sx) {
                    for (sum, light) in line.iter_mut().zip(light(col, row)) {
                        *sum += wx * light as usize;
                    }
                }
                for (sum, line) in sums.iter_mut().zip(line) {
                    *sum += wy * mean(line, sx.0);
                }
            }
            let word = sums.iter().rev().fold(0, |word, &sum| {
                let light = u32::try_from(mean(sum, sy.0)).unwrap_or(u32::MAX);
                let s = u32::from(signal(light));
                word << 10 | (s * 1023 + (1 << 15)) >> 16
            });
            out.extend(word.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::Rng;

    /// PQ's signal, 0 to 1, of light in units of 2^-24 of 80 nits (SMPTE ST 2084).
    fn pq(light: f64) -> f64 {
        let p = (light / f64::from(MOST)).powf(2610.0 / 16384.0);
        let over = 3424.0 / 4096.0 + 2413.0 / 128.0 * p;
        (over / (1.0 + 2392.0 / 128.0 * p)).powf(2523.0 / 32.0)
    }

    /// The Y, U and V of signals from 0 to 1, unrounded (BT.2020, non-constant luminance).
    fn yuv([r, g, b]: [f64; 3]) -> [f64; 3] {
        let y = 0.2627 * r + 0.6780 * g + 0.0593 * b;
        let (u, v) = ((b - y) / 1.8814, (r - y) / 1.4746);
        [64.0 + 876.0 * y, 512.0 + 896.0 * u, 512.0 + 896.0 * v]
    }

    /// The Y, U and V of a flat picture.
    fn flat(format: Format, pixel: &[u8]) -> [u16; 3] {
        let picture = hdr_to_picture(format, &pixel.repeat(4), 2 * format.bytes(), 2, 2);
        [0, 1, 2].map(|p| picture.planes[p][0])
    }

    fn scrgb(halves: [u16; 3]) -> Vec<u8> {
        let [r, g, b] = halves;
        [r, g, b, 0x3c00]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect()
    }

    #[test]
    fn known_light_has_its_published_code() {
        // Half floats of 0, 100, 1000, 4000 and 10,000 nits over 80, and what lies outside.
        let cases = [
            (0x0000, 64),
            (0x3d00, 509),
            (0x4a40, 723),
            (0x5240, 855),
            (0x57d0, 940),
            (0x7bff, 940),
            (0x7c00, 940),
            (0x7e00, 64),
            (0x8000, 64),
            (0xbc00, 64),
            (0xfc00, 64),
        ];
        for (half, code) in cases {
            let got = flat(Format::Rgba16f, &scrgb([half; 3]));
            assert_eq!(got, [code, 512, 512], "{half:#06x}");
        }
        assert_eq!([0x0001, 0x83ff, 0x0400].map(light_of), [1, -1023, 1024]);
    }

    #[test]
    fn scrgb_converts_as_floating_point_does() {
        let to_2020 = [
            [0.627_403_896, 0.329_283_038, 0.043_313_066],
            [0.069_097_289, 0.919_540_395, 0.011_362_316],
            [0.016_391_439, 0.088_013_308, 0.895_595_253],
        ];
        let mut rng = Rng::new(0x7363_7262);
        for case in 0..50_000 {
            // Any light up to 10,000 nits, or what a desktop shows.
            let halves = [0; 3].map(|_| match case % 2 {
                0 => rng.below(0x57d1) as u16,
                _ => 0x2c00 + rng.below(0x1800) as u16,
            });
            let exact = |halves: [u16; 3]| {
                let light = halves.map(|h| f64::from(light_of(h)));
                to_2020.map(|row| {
                    row.iter()
                        .zip(light)
                        .map(|(w, v)| w * v)
                        .sum::<f64>()
                        .max(0.0)
                })
            };
            let yuv = yuv(exact(halves).map(pq));
            for (got, exact) in flat(Format::Rgba16f, &scrgb(halves)).iter().zip(yuv) {
                let off = (f64::from(*got) - exact).abs();
                assert!(off < 0.54, "{halves:x?}: {got}, not {exact}");
            }
            // Outside BT.709 the components may cancel to next to no light, whose signal an error
            // far under a half float's own moves by codes: the light itself is what is close.
            let outside = halves.map(|h| if rng.below(2) == 0 { h } else { h | 0x8000 });
            let light = outside.map(light_of);
            let most: f64 = light.iter().map(|&v| f64::from(v).abs()).sum();
            for (got, exact) in light_2020(light).iter().zip(exact(outside)) {
                let off = (f64::from(*got) - exact).abs();
                assert!(off <= 1.0 + 1e-5 * most, "{outside:x?}: {got}, not {exact}");
            }
        }
    }

    #[test]
    fn hdr10_converts_as_floating_point_does() {
        let mut rng = Rng::new(0x6864_7231);
        for case in 0..50_000 {
            let codes = [0; 3].map(|_| rng.below(1024) as u32);
            let codes = if case < 1024 { [case; 3] } else { codes };
            let word = codes[0] | codes[1] << 10 | codes[2] << 20 | 3 << 30;
            let exact = yuv(codes.map(|c| f64::from(c) / 1023.0));
            for (got, exact) in flat(Format::Rgb10a2, &word.to_le_bytes()).iter().zip(exact) {
                let off = (f64::from(*got) - exact).abs();
                assert!(off < 0.54, "{codes:?}: {got}, not {exact}");
            }
        }
    }

    #[test]
    fn greys_are_neutral_and_never_fall() {
        let mut last = 0;
        for half in 0..=0x7c00 {
            let [y, u, v] = flat(Format::Rgba16f, &scrgb([half; 3]));
            assert!(
                y >= last && (u, v) == (512, 512),
                "{half:#06x}: {y} {u} {v}"
            );
            last = y;
        }
    }

    #[test]
    fn scaling_down_averages_light() {
        let codes = |out: &[u8]| rgb10a2(out, 4, 0, 0);
        // A pixel of 240 nits beside a black one: 120 nits.
        let pair = [scrgb([0x4200; 3]), scrgb([0; 3])].concat();
        let out = scale_hdr(Format::Rgba16f, &pair, 16, (2, 1), (1, 1));
        let exact = 1023.0 * pq(f64::from(3 << 23));
        for code in codes(&out) {
            assert!((f64::from(code) - exact).abs() < 0.6, "{code}, not {exact}");
        }
        // Flat pictures stay flat, at any size.
        for code in 0..1024u32 {
            let word = code | (1023 - code) << 10 | code << 20;
            let pixels = word.to_le_bytes().repeat(7 * 5);
            let out = scale_hdr(Format::Rgb10a2, &pixels, 28, (7, 5), (3, 2));
            assert_eq!(out, word.to_le_bytes().repeat(3 * 2), "{code}");
        }
    }
}
