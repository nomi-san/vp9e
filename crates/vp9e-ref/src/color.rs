//! Colour conversion into the encoder's source picture: BGRA8 or NV12 to planar 4:2:0 with
//! BT.709 limited-range values, its planes padded to 64 luma samples by repeating the last
//! visible column and row. The GPU conversion kernels must produce exactly these samples.
//!
//! The arithmetic is integer fixed point, so that every backend agrees bit for bit. Each chroma
//! sample averages the four pixels it covers (libyuv's box filter, chroma centred between them);
//! where the frame has an odd size, the last pixel is counted twice.

use crate::encoder::Picture;

/// BT.709 luma weights scaled to the 219 codes of limited range, in 16-bit fixed point.
const Y: [i32; 3] = [11966, 40254, 4064];
/// The chroma weights, scaled to 224 codes; each row sums to zero, so every gray is exactly 128.
const U: [i32; 3] = [-6596, -22188, 28784];
const V: [i32; 3] = [28784, -26145, -2639];

/// The luma of one pixel.
pub fn luma(r: u8, g: u8, b: u8) -> u8 {
    let sum = Y[0] * i32::from(r) + Y[1] * i32::from(g) + Y[2] * i32::from(b);
    clamp_u8((sum + (16 << 16) + (1 << 15)) >> 16)
}

/// The chroma of a block from the sums of its four pixels' red, green and blue.
pub fn chroma(weights: &[i32; 3], r: i32, g: i32, b: i32) -> u8 {
    let sum = weights[0] * r + weights[1] * g + weights[2] * b;
    clamp_u8((sum + (128 << 18) + (1 << 17)) >> 18)
}

#[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
fn clamp_u8(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Converts a `width` by `height` BGRA8 picture, rows `pitch` bytes apart.
pub fn bgra_to_picture(bgra: &[u8], width: usize, height: usize, pitch: usize) -> Picture {
    let mut picture = Picture::new(width, height, 0);
    let pixel = |x: usize, y: usize| {
        let at = y.min(height - 1) * pitch + x.min(width - 1) * 4;
        (bgra[at + 2], bgra[at + 1], bgra[at])
    };
    let (stride, rows) = (
        picture.strides[0],
        picture.planes[0].len() / picture.strides[0],
    );
    for y in 0..rows {
        for x in 0..stride {
            let (r, g, b) = pixel(x, y);
            picture.planes[0][y * stride + x] = luma(r, g, b);
        }
    }
    let (chroma_width, chroma_height) = picture.plane_size(1);
    let stride = picture.strides[1];
    for cy in 0..rows / 2 {
        for cx in 0..stride {
            // Padding repeats the last visible chroma sample.
            let (x, y) = (2 * cx.min(chroma_width - 1), 2 * cy.min(chroma_height - 1));
            let (mut r, mut g, mut b) = (0, 0, 0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (pr, pg, pb) = pixel(x + dx, y + dy);
                r += i32::from(pr);
                g += i32::from(pg);
                b += i32::from(pb);
            }
            picture.planes[1][cy * stride + cx] = chroma(&U, r, g, b);
            picture.planes[2][cy * stride + cx] = chroma(&V, r, g, b);
        }
    }
    picture
}

/// Copies an NV12 picture: a luma plane, rows `y_pitch` bytes apart, and interleaved U and V,
/// rows `uv_pitch` bytes apart.
pub fn nv12_to_picture(
    luma_plane: &[u8],
    y_pitch: usize,
    uv: &[u8],
    uv_pitch: usize,
    width: usize,
    height: usize,
) -> Picture {
    let mut picture = Picture::new(width, height, 0);
    let (stride, rows) = (
        picture.strides[0],
        picture.planes[0].len() / picture.strides[0],
    );
    for y in 0..rows {
        for x in 0..stride {
            picture.planes[0][y * stride + x] =
                luma_plane[y.min(height - 1) * y_pitch + x.min(width - 1)];
        }
    }
    let (chroma_width, chroma_height) = picture.plane_size(1);
    let stride = picture.strides[1];
    for cy in 0..rows / 2 {
        for cx in 0..stride {
            let at = cy.min(chroma_height - 1) * uv_pitch + 2 * cx.min(chroma_width - 1);
            picture.planes[1][cy * stride + cx] = uv[at];
            picture.planes[2][cy * stride + cx] = uv[at + 1];
        }
    }
    picture
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primaries_and_grays_have_their_bt709_limited_values() {
        let cases = [
            ((0, 0, 0), (16, 128, 128)),
            ((255, 255, 255), (235, 128, 128)),
            ((128, 128, 128), (126, 128, 128)),
            ((255, 0, 0), (63, 102, 240)),
            ((0, 255, 0), (173, 42, 26)),
            ((0, 0, 255), (32, 240, 118)),
        ];
        for ((r, g, b), expected) in cases {
            let (sr, sg, sb) = (4 * i32::from(r), 4 * i32::from(g), 4 * i32::from(b));
            let got = (
                luma(r, g, b),
                chroma(&U, sr, sg, sb),
                chroma(&V, sr, sg, sb),
            );
            assert_eq!(got, expected, "rgb {r} {g} {b}");
        }
        for gray in 0..=255 {
            let s = 4 * gray;
            assert_eq!((chroma(&U, s, s, s), chroma(&V, s, s, s)), (128, 128));
        }
    }

    #[test]
    fn padding_repeats_the_last_visible_samples() {
        // 3x3, odd in both directions: the last column and row of 2x2 blocks are half outside.
        let mut bgra = std::vec![0u8; 3 * 16];
        for (i, px) in bgra.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let i = u8::try_from(i).unwrap();
            px.copy_from_slice(&[i * 20, 255 - i * 9, i * 7, 255]);
        }
        let picture = bgra_to_picture(&bgra, 3, 3, 16);
        let padded = picture.clone();
        let mut extended = picture;
        extended.extend_edges();
        assert!(padded == extended);
    }

    #[test]
    fn nv12_planes_copy_through() {
        let (width, height) = (5, 3);
        let luma_plane: Vec<u8> = (0..8 * 3).map(|i| u8::try_from(i * 3).unwrap()).collect();
        let uv: Vec<u8> = (0..8 * 2).map(|i| u8::try_from(100 + i).unwrap()).collect();
        let picture = nv12_to_picture(&luma_plane, 8, &uv, 8, width, height);
        assert_eq!(picture.visible(0)[..5], [0, 3, 6, 9, 12]);
        assert_eq!(picture.visible(1), [100, 102, 104, 108, 110, 112]);
        assert_eq!(picture.visible(2), [101, 103, 105, 109, 111, 113]);
        let mut extended = picture.clone();
        extended.extend_edges();
        assert!(picture == extended);
    }
}
