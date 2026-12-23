//! Colour conversion into the encoder's source picture: BGRA8 or NV12 to planar 4:2:0 with
//! BT.709 limited-range values, or P010 to 10-bit planar 4:2:0, its planes padded to 64 luma
//! samples by repeating the last visible column and row. The GPU conversion kernels must produce
//! exactly these samples. HDR pictures' colours are [`crate::hdr`]'s.
//!
//! The arithmetic is integer fixed point, so that every backend agrees bit for bit. Each chroma
//! sample averages the four pixels it covers (libyuv's box filter, chroma centred between them);
//! where the frame has an odd size, the last pixel is counted twice.
//!
//! A picture larger than the frame is first scaled down to it by area averaging ([`scale_down`]).

use crate::encoder::Picture;
use crate::sample::Sample;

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

/// An axis scaled from `n` samples to `m`, both divided by their greatest common divisor.
pub(crate) fn axis(n: usize, m: usize) -> (usize, usize) {
    let (mut a, mut b) = (n, m);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (n / a, m / a)
}

/// The input samples output sample `i` covers along an axis, each with its weight.
pub(crate) fn weights(i: usize, (n, m): (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
    let (start, end) = (i * n, (i + 1) * n);
    (start / m..=(end - 1) / m).map(move |j| (j, end.min((j + 1) * m) - start.max(j * m)))
}

/// The mean, rounded half up, of samples whose weighed `sum` has weights adding up to `total`.
pub(crate) fn mean(sum: usize, total: usize) -> usize {
    (sum + total / 2) / total
}

/// Scales a plane of `channels` interleaved channels down from `width` by `height` samples, rows
/// `pitch` bytes apart, to `to_width` by `to_height`, no larger either way, by area averaging: each
/// output sample is the mean of the input over the area it covers, rounded along each input row
/// first, then down the column of row means. Along an axis scaled from `n` samples to `m`, output
/// sample `i` covers `[i n, (i + 1) n)` in units of `1 / m` of an input sample, so input sample
/// `j` weighs the overlap of `[j m, (j + 1) m)` with that span; the weights sum to `n`. `n` and
/// `m` are divided by their greatest common divisor first, as the GPU's kernel does to stay within
/// 32 bits; the means are the same. Returns the plane, rows `to_width * channels` bytes apart.
pub fn scale_down(
    plane: &[u8],
    pitch: usize,
    channels: usize,
    (width, height): (usize, usize),
    (to_width, to_height): (usize, usize),
) -> Vec<u8> {
    let (sx, sy) = (axis(width, to_width), axis(height, to_height));
    let mut out = vec![0u8; to_width * to_height * channels];
    for y in 0..to_height {
        for x in 0..to_width {
            for c in 0..channels {
                let mut sum = 0;
                for (row, wy) in weights(y, sy) {
                    let line: usize = weights(x, sx)
                        .map(|(col, wx)| wx * usize::from(plane[row * pitch + col * channels + c]))
                        .sum();
                    sum += wy * mean(line, sx.0);
                }
                out[(y * to_width + x) * channels + c] =
                    u8::try_from(mean(sum, sy.0)).unwrap_or(u8::MAX);
            }
        }
    }
    out
}

/// Converts a `width` by `height` BGRA8 picture, rows `pitch` bytes apart.
pub fn bgra_to_picture(bgra: &[u8], width: usize, height: usize, pitch: usize) -> Picture {
    let pixel = |x: usize, y: usize| {
        let at = y * pitch + x * 4;
        [bgra[at + 2], bgra[at + 1], bgra[at]]
    };
    let uv = |[r, g, b]: [i32; 3]| [chroma(&U, r, g, b), chroma(&V, r, g, b)];
    rgb_to_picture(width, height, pixel, |[r, g, b]| luma(r, g, b), uv)
}

/// Converts a picture of `width` by `height` pixels, each of three components: `luma` of a pixel,
/// and U and V, `chroma` of the sums of the four pixels a sample covers.
pub(crate) fn rgb_to_picture<T: Copy + Into<i32>, S: Sample>(
    width: usize,
    height: usize,
    pixel: impl Fn(usize, usize) -> [T; 3],
    luma: impl Fn([T; 3]) -> S,
    chroma: impl Fn([i32; 3]) -> [S; 2],
) -> Picture<S> {
    let mut picture = Picture::new(width, height, S::default());
    let pixel = |x: usize, y: usize| pixel(x.min(width - 1), y.min(height - 1));
    let (stride, rows) = (
        picture.strides[0],
        picture.planes[0].len() / picture.strides[0],
    );
    for y in 0..rows {
        for x in 0..stride {
            picture.planes[0][y * stride + x] = luma(pixel(x, y));
        }
    }
    let (chroma_width, chroma_height) = picture.plane_size(1);
    let stride = picture.strides[1];
    for cy in 0..rows / 2 {
        for cx in 0..stride {
            // Padding repeats the last visible chroma sample.
            let (x, y) = (2 * cx.min(chroma_width - 1), 2 * cy.min(chroma_height - 1));
            let mut sums = [0; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                for (sum, component) in sums.iter_mut().zip(pixel(x + dx, y + dy)) {
                    *sum += component.into();
                }
            }
            let [u, v] = chroma(sums);
            picture.planes[1][cy * stride + cx] = u;
            picture.planes[2][cy * stride + cx] = v;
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
    let sample = |row: &[u8], i: usize| row[i];
    copy_planes(luma_plane, y_pitch, uv, uv_pitch, width, height, sample)
}

/// Copies a P010 picture, laid out as [`nv12_to_picture`]'s: each sample the top 10 bits of a
/// little-endian 16-bit word.
pub fn p010_to_picture(
    luma_plane: &[u8],
    y_pitch: usize,
    uv: &[u8],
    uv_pitch: usize,
    width: usize,
    height: usize,
) -> Picture<u16> {
    let sample = |row: &[u8], i: usize| u16::from_le_bytes([row[2 * i], row[2 * i + 1]]) >> 6;
    copy_planes(luma_plane, y_pitch, uv, uv_pitch, width, height, sample)
}

/// Copies a picture of a luma plane and one of interleaved U and V, rows `y_pitch` and `uv_pitch`
/// bytes apart, `sample(row, i)` sample `i` of a row.
fn copy_planes<S: Sample>(
    luma_plane: &[u8],
    y_pitch: usize,
    uv: &[u8],
    uv_pitch: usize,
    width: usize,
    height: usize,
    sample: impl Fn(&[u8], usize) -> S,
) -> Picture<S> {
    let mut picture = Picture::new(width, height, S::default());
    let (stride, rows) = (
        picture.strides[0],
        picture.planes[0].len() / picture.strides[0],
    );
    for y in 0..rows {
        let row = &luma_plane[y.min(height - 1) * y_pitch..];
        for x in 0..stride {
            picture.planes[0][y * stride + x] = sample(row, x.min(width - 1));
        }
    }
    let (chroma_width, chroma_height) = picture.plane_size(1);
    let stride = picture.strides[1];
    for cy in 0..rows / 2 {
        let row = &uv[cy.min(chroma_height - 1) * uv_pitch..];
        for cx in 0..stride {
            let i = 2 * cx.min(chroma_width - 1);
            picture.planes[1][cy * stride + cx] = sample(row, i);
            picture.planes[2][cy * stride + cx] = sample(row, i + 1);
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
    fn scaling_down_averages_the_area_each_sample_covers() {
        // The same size copies; half the size averages squares of four.
        let plane = [10u8, 20, 30, 40, 50, 60, 70, 80];
        assert_eq!(scale_down(&plane, 4, 1, (4, 2), (4, 2)), plane);
        assert_eq!(
            scale_down(&plane, 4, 1, (4, 2), (2, 1)),
            [(10 + 20 + 50 + 60) / 4, (30 + 40 + 70 + 80) / 4]
        );
        // Three samples to two: the middle one is shared half and half, (0 + 0.5 x 90) / 1.5 = 30.
        assert_eq!(scale_down(&[0, 90, 0], 3, 1, (3, 1), (2, 1)), [30, 30]);
        // Channels average apart; the mean rounds to the nearest, half up.
        assert_eq!(
            scale_down(&[1, 200, 2, 201], 4, 2, (2, 1), (1, 1)),
            [2, 201]
        );
        // A flat picture stays flat at any size.
        let flat = [77u8; 7 * 5];
        assert!(
            scale_down(&flat, 7, 1, (7, 5), (3, 2))
                .iter()
                .all(|&v| v == 77)
        );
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

    #[test]
    fn p010_planes_keep_the_top_ten_bits() {
        let (width, height) = (3, 2);
        // The low 6 bits, not all 0 as P010's should be, are dropped.
        let bytes = |samples: &[u16]| -> Vec<u8> {
            let words = samples.iter().map(|s| s << 6 | (s & 63));
            words.flat_map(u16::to_le_bytes).collect()
        };
        let luma_plane = bytes(&[0, 1, 1023, 9, 512, 65, 7, 9]);
        let uv = bytes(&[256, 513, 1022, 3]);
        let picture = p010_to_picture(&luma_plane, 8, &uv, 8, width, height);
        assert_eq!(picture.visible(0), [0, 1, 1023, 512, 65, 7]);
        assert_eq!(picture.visible(1), [256, 1022]);
        assert_eq!(picture.visible(2), [513, 3]);
        let mut extended = picture.clone();
        extended.extend_edges();
        assert!(picture == extended);
    }
}
