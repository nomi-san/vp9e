//! libyuv's BT.709 limited-range YUV to RGB conversion: the one Firefox applies to the pictures
//! its WebCodecs decoder hands out, as RGB, so they can be compared bit for bit with a reference
//! picture converted the same way.
//!
//! Ported from libyuv (https://chromium.googlesource.com/libyuv/libyuv), version 1989,
//! `source/row_common.cc`: `YuvPixel` with `kYuvH709Constants`, the C path without
//! `LIBYUV_UNLIMITED_DATA`. BSD-3-Clause, Copyright 2011 The LibYuv Project Authors; see
//! THIRD_PARTY_NOTICES.

/// round(1.164 * 64 * 256 * 256 / 257)
const YG: u32 = 18997;
/// 1.164 * 64 * -16 + 64 / 2
const YB: i32 = -1160;
/// max(128, round(2.112 * 64)): libyuv's limit for its SIMD paths.
const UB: i32 = 128;
/// round(0.213 * 64)
const UG: i32 = 14;
/// round(0.533 * 64)
const VG: i32 = 34;
/// round(1.793 * 64)
const VR: i32 = 115;

/// One pixel as B, G, R.
fn pixel(y: u8, u: u8, v: u8) -> [u8; 3] {
    let y1 = i32::try_from((u32::from(y) * 0x0101 * YG) >> 16).unwrap_or(0) + YB;
    let (u, v) = (i32::from(u) - 128, i32::from(v) - 128);
    let clamp = |x: i32| u8::try_from((x >> 6).clamp(0, 255)).unwrap_or(u8::MAX);
    [
        clamp(y1 + u * UB),
        clamp(y1 - (u * UG + v * VG)),
        clamp(y1 + v * VR),
    ]
}

/// A picture's visible I420 samples (Y, then U and V each at half the size, rounded up) as B, G,
/// R bytes, each pixel taking the chroma of the 2x2 block it is in.
pub(crate) fn bgr709(i420: &[u8], width: usize, height: usize) -> Vec<u8> {
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let (y, chroma) = i420.split_at(width * height);
    let (u, v) = chroma.split_at(cw * ch);
    let mut out = Vec::with_capacity(width * height * 3);
    for row in 0..height {
        for col in 0..width {
            let c = (row / 2) * cw + col / 2;
            out.extend(pixel(y[row * width + col], u[c], v[c]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixels_convert_as_libyuv_computes_them() {
        // Video black and white, and blue at full: worked through YuvPixel by hand.
        assert_eq!(pixel(16, 128, 128), [0, 0, 0]);
        assert_eq!(pixel(235, 128, 128), [255, 255, 255]);
        assert_eq!(pixel(128, 255, 128), [255, 103, 130]);
        // libyuv's B takes U at 2.0, not BT.709's 2.112: a U step of 32 moves B by 64.
        let b = |u: u8| i32::from(pixel(128, u, 128)[0]);
        assert_eq!(b(160) - b(128), 64);
    }

    #[test]
    fn chroma_covers_each_two_by_two_block() {
        // 3x3: chroma 2x2, the last column and row taking the last sample.
        let mut i420 = vec![128u8; 9];
        i420.extend([100, 255, 128, 128]);
        i420.extend([128; 4]);
        let bgr = bgr709(&i420, 3, 3);
        let blue = |x: usize, y: usize| bgr[(y * 3 + x) * 3];
        assert_eq!(
            [blue(0, 0), blue(1, 1), blue(2, 0), blue(2, 2)],
            [74, 74, 255, 130]
        );
    }
}
