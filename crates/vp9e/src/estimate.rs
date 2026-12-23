//! A scene change's size before it is coded (D269, D270). On a frame whose pick will detect a
//! scene change, `kernels/scene_estimate.slang` measures each superblock it codes: each 8x8 block of
//! the three planes takes the cheaper, by the sum of magnitudes, of two unnormalized 8x8 Hadamard
//! transforms, of its source without the DC coefficient (coded afresh) and of its difference from
//! LAST (predicted unmoved), and its coefficients' magnitudes go into a histogram, four bins an
//! octave ([`bin`]). The pick weighs the frame's histogram by [`bound_weights`] to bound the frame's
//! size at each quantizer index and codes it at the finest whose bound fits its target
//! ([`vp9e_core::rate::change_q`]).
//!
//! The bound is a log model, a coefficient of magnitude `c` taking log2(1 + c / (4 step)) bits at
//! quantizer step `step`, times bits per unit of it that held 27 changes measured on screen clips
//! at or under it, the typical ones at 70 to 100% of it, the others well under (D269). The
//! functions here are the kernel's on the CPU, for tests.

use vp9e_core::header::Profile;
use vp9e_core::quant::steps;
use vp9e_core::rate::{ESTIMATE_BINS, Scene};
use vp9e_gpu::{Error, Gpu, GpuBuffer};
use vp9e_kernels::rate_pick::Bounds;
use vp9e_kernels::scene_estimate;

use crate::intra::word;
use crate::source::{GpuPicture, check_profile, kernel_of};
use crate::statics::StaticMap;

/// The histogram's bins.
pub const BINS: usize = ESTIMATE_BINS;
const _: () = assert!(scene_estimate::BINS == BINS);

/// A coefficient magnitude's bin, on the scale of 8-bit samples: itself below 4, then four bins an
/// octave; 51 holds the largest an 8x8 block gives, 64 x 255 or, at 10 bits, a quarter of 64 x 1023.
pub fn bin(v: u32) -> usize {
    if v < 4 {
        return v as usize;
    }
    let e = 31 - v.leading_zeros();
    (4 * (e - 1) + ((v >> (e - 2)) & 3)) as usize
}

/// The middle of a bin's magnitudes.
fn center(bin: usize) -> f64 {
    if bin < 4 {
        return bin as f64;
    }
    let (e, m) = (bin / 4 + 1, bin % 4);
    let width = 1usize << (e - 2);
    (((4 + m) << (e - 2)) + (width - 1) / 2) as f64
}

/// The bits per unit of the log model at quantizer index `q`, at the top of the typical changes'
/// cluster (D269): measured at 100, 140, 180, 220 and 255, straight between them, flat below.
fn factor(q: u8) -> f64 {
    const POINTS: [(f64, f64); 5] = [
        (100.0, 5.9),
        (140.0, 6.5),
        (180.0, 7.0),
        (220.0, 7.7),
        (255.0, 10.8),
    ];
    let q = f64::from(q);
    let mut last = POINTS[0];
    if q <= last.0 {
        return last.1;
    }
    for point in POINTS {
        if q <= point.0 {
            return last.1 + (point.1 - last.1) * (q - last.0) / (point.0 - last.0);
        }
        last = point;
    }
    last.1
}

/// For each quantizer index of `profile`, the bits each bin's coefficient may take there, scaled by
/// 2^8: the table the pick bounds a scene change with. The bins are on the scale of 8-bit samples,
/// and so are the steps here.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a weight is at least 0 and under 2^16: 256 x 10.8 x log2(1 + 16320 / 4)"
)]
pub fn bound_weights(profile: Profile) -> Box<[[u32; BINS]; 256]> {
    let [_, ac_steps] = steps(profile);
    let scale = f64::from(1 << (profile.bit_depth() - 8));
    let mut weights = Box::new([[0u32; BINS]; 256]);
    for (q, row) in (0..=u8::MAX).zip(weights.iter_mut()) {
        let step = 4.0 * f64::from(ac_steps[usize::from(q)]) / scale;
        for (b, weight) in row.iter_mut().enumerate() {
            let bits = factor(q) * (1.0 + center(b) / step).log2();
            *weight = (256.0 * bits).round() as u32;
        }
    }
    weights
}

/// The unnormalized 8x8 Hadamard transform, rows then columns; `x[0]` ends as the DC coefficient.
fn hadamard8(mut x: [i32; 64]) -> [i32; 64] {
    for pass in 0..2 {
        for line in 0..8 {
            for len in [1, 2, 4] {
                for i in (0..8).filter(|i| i & len == 0) {
                    let (a, b) = if pass == 0 {
                        (line * 8 + i, line * 8 + i + len)
                    } else {
                        (i * 8 + line, (i + len) * 8 + line)
                    };
                    let (u, v) = (x[a], x[b]);
                    x[a] = u + v;
                    x[b] = u - v;
                }
            }
        }
    }
    x
}

/// Adds an 8x8 block of a frame of `profile`, its source and LAST in raster order, to `histogram` as
/// the kernel does.
pub fn add_block(
    histogram: &mut [u32; BINS],
    source: &[i32; 64],
    last: &[i32; 64],
    profile: Profile,
) {
    let inter = hadamard8(core::array::from_fn(|k| source[k] - last[k]));
    let mut intra = hadamard8(*source);
    intra[0] = 0;
    let sum = |x: &[i32; 64]| x.iter().map(|c| c.unsigned_abs()).sum::<u32>();
    let chosen = if sum(&inter) < sum(&intra) {
        inter
    } else {
        intra
    };
    // On the scale of 8-bit samples.
    let scale = 1 << (profile.bit_depth() - 8);
    for c in chosen {
        let v = (c.unsigned_abs() + scale / 2) / scale;
        if v != 0 {
            histogram[bin(v)] += 1;
        }
    }
}

/// Each superblock's histogram, in raster order, as the kernel leaves them on a scene change:
/// `source` and `last` a frame's planes of `profile`'s samples, `strides` to their rows, of `width` by
/// `height` luma samples; an empty histogram where `unchanged`.
pub fn superblock_histograms<S: Copy + Into<i32>>(
    source: [&[S]; 3],
    last: [&[S]; 3],
    strides: [usize; 3],
    (width, height): (usize, usize),
    unchanged: &[bool],
    profile: Profile,
) -> Vec<[u32; BINS]> {
    let sb_cols = width.div_ceil(64);
    let sizes = [
        (width, height),
        (width.div_ceil(2), height.div_ceil(2)),
        (width.div_ceil(2), height.div_ceil(2)),
    ];
    let mut out = vec![[0u32; BINS]; unchanged.len()];
    for (sb, histogram) in out.iter_mut().enumerate() {
        if unchanged[sb] {
            continue;
        }
        let (sx, sy) = (sb % sb_cols, sb / sb_cols);
        for p in 0..3 {
            let (span, blocks) = if p == 0 { (64, 8) } else { (32, 4) };
            let (w, h) = sizes[p];
            for b in 0..blocks * blocks {
                let (x0, y0) = (sx * span + (b % blocks) * 8, sy * span + (b / blocks) * 8);
                if x0 + 8 > w || y0 + 8 > h {
                    continue;
                }
                let at =
                    |plane: &[S], k: usize| plane[(y0 + k / 8) * strides[p] + x0 + k % 8].into();
                let s = core::array::from_fn(|k| at(source[p], k));
                let l = core::array::from_fn(|k| at(last[p], k));
                add_block(histogram, &s, &l, profile);
            }
        }
    }
    out
}

/// The kernel, loaded, for frames of one bit depth.
#[derive(Debug)]
pub struct SceneEstimate<K> {
    kernel: K,
    profile: Profile,
}

impl<K> SceneEstimate<K> {
    /// Loads the kernel for frames of `profile`.
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let kernel = kernel_of(profile, scene_estimate::KERNEL, scene_estimate::KERNEL_10);
        Ok(Self {
            kernel: gpu.load(&kernel)?,
            profile,
        })
    }

    /// Records the measure of the frame `source`, predicting from `last`, after change detection
    /// has left its classes and sums in `statics`: each superblock's histogram added into
    /// [`StaticMap::histogram`], if the frame's pick, by `scene`, will find a scene change. The
    /// pick reads it then, and zeroes it.
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        source: &GpuPicture<G::Buffer>,
        last: &GpuPicture<G::Buffer>,
        statics: &StaticMap<G::Buffer>,
        scene: Scene,
    ) -> Result<(), Error> {
        check_profile(source, self.profile)?;
        check_profile(last, self.profile)?;
        let (width, height) = (source.width, source.height);
        if (last.width, last.height) != (width, height)
            || (statics.width, statics.height) != (width, height)
        {
            return Err(Error::OutOfBounds);
        }
        let (sb_cols, sb_rows) = (width.div_ceil(64), height.div_ceil(64));
        let strides = source.strides();
        let params = scene_estimate::Params {
            source_y: source.planes[0].address(),
            source_u: source.planes[1].address(),
            source_v: source.planes[2].address(),
            last_y: last.planes[0].address(),
            last_u: last.planes[1].address(),
            last_v: last.planes[2].address(),
            statics: statics.statics.address(),
            sads: statics.sads.address(),
            scene: statics.scene.address(),
            histogram: statics.histogram.address(),
            stride_y: word(strides[0])?,
            stride_uv: word(strides[1])?,
            width: word(width)?,
            height: word(height)?,
            sb_cols: word(sb_cols)?,
            sb_count: word(sb_cols * sb_rows)?,
            scene_mode: match scene {
                Scene::Off => 0,
                Scene::Track => 1,
                Scene::Detect => 2,
            },
            pad: 0,
        };
        gpu.dispatch(
            batch,
            &self.kernel,
            [word(sb_cols * sb_rows)?, 1, 1],
            &params,
        )
    }
}

/// The weights as the pick kernel reads them.
pub(crate) fn bounds(profile: Profile) -> Box<Bounds> {
    Box::new(Bounds {
        weights: *bound_weights(profile),
    })
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
mod tests {
    use super::*;

    #[test]
    fn bins_take_four_an_octave() {
        assert_eq!(
            (0..8).map(bin).collect::<Vec<_>>(),
            (0..8).collect::<Vec<_>>()
        );
        assert_eq!(
            [bin(8), bin(9), bin(10), bin(15), bin(16)],
            [8, 8, 9, 11, 12]
        );
        assert_eq!(bin(64 * 255), BINS - 1);
        assert_eq!(bin((64 * 1023 + 2) / 4), BINS - 1);
        for b in 4..BINS {
            assert_eq!(bin(center(b) as u32), b, "bin {b}");
        }
    }

    #[test]
    fn the_bound_falls_with_the_quantizer() {
        for profile in [Profile::Zero, Profile::Two] {
            let weights = bound_weights(profile);
            assert!(weights.iter().all(|row| row[0] == 0));
            for b in 1..BINS {
                for q in 1..256 {
                    assert!(
                        weights[q][b] <= weights[q - 1][b] || factor(q as u8) > factor(q as u8 - 1),
                        "bin {b} at {q}"
                    );
                }
                assert!(weights[255][b] < weights[0][b], "bin {b}");
            }
            // A magnitude at the step's four times takes the factor's bit.
            let depth = f64::from(1 << (profile.bit_depth() - 8));
            let step = 4.0 * f64::from(steps(profile)[1][180]) / depth;
            let b = bin(step as u32);
            let expected = 256.0 * 7.0 * (1.0 + center(b) / step).log2();
            assert!((f64::from(weights[180][b]) - expected).abs() <= 0.5);
        }
        // Where the two depths' steps are alike, so are the bounds; at 50 a 10-bit step is finer,
        // and a coefficient takes more bits.
        let [eight, ten] = [Profile::Zero, Profile::Two].map(bound_weights);
        for b in 1..BINS {
            assert!(
                ten[180][b].abs_diff(eight[180][b]) * 100 <= eight[180][b],
                "bin {b}"
            );
            assert!(ten[50][b] > eight[50][b], "bin {b}");
        }
    }

    #[test]
    fn a_block_takes_the_cheaper_transform() {
        // Unmoved: the difference is zero, nothing to code.
        let flat = [100; 64];
        let textured: [i32; 64] = core::array::from_fn(|k| (k * 37 % 251) as i32);
        let mut histogram = [0; BINS];
        add_block(&mut histogram, &textured, &textured, Profile::Zero);
        assert_eq!(histogram, [0; BINS]);
        // Flat after texture: afresh, no AC coefficient.
        add_block(&mut histogram, &flat, &textured, Profile::Zero);
        assert_eq!(histogram, [0; BINS]);
        // Texture after flat: afresh, 63 AC coefficients at most, no DC.
        add_block(&mut histogram, &textured, &flat, Profile::Zero);
        let coded: u32 = histogram.iter().sum();
        assert!(coded > 0 && coded <= 63, "{coded}");
        // The same picture in 10-bit samples: the same histogram.
        let [flat, textured] = [flat, textured].map(|block| block.map(|s| 4 * s));
        let mut ten = [0; BINS];
        add_block(&mut ten, &textured, &flat, Profile::Two);
        assert_eq!(ten, histogram);
    }
}
