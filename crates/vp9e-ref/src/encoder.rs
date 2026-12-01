//! A minimal CPU encoder for tests: it codes key frames whose partitions and modes the caller
//! decided, and reconstructs them exactly as a decoder does.

use vp9e_core::block::{BlockSize, Partition, TxSize};
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::tile_offset;
use vp9e_core::header::Quantization;
use vp9e_core::modes::{BlockInfo, Prediction};

use crate::fdct::forward_transform;
use crate::intra::{Edges, PlaneMut, predict};
use crate::quant;
use crate::transform::{NonConformant, reconstruct};

/// A 4:2:0 picture. Its planes extend to the frame size rounded up to 64 luma samples, so that
/// every transform block that starts inside the frame fits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// The visible size in luma samples.
    pub width: usize,
    pub height: usize,
    pub planes: [Vec<u8>; 3],
    /// The allocated width of each plane, which is also its stride.
    pub strides: [usize; 3],
}

impl Picture {
    /// A picture of `width` by `height` with every sample set to `value`.
    pub fn new(width: usize, height: usize, value: u8) -> Self {
        let (w, h) = (width.next_multiple_of(64), height.next_multiple_of(64));
        Self {
            width,
            height,
            planes: [
                std::vec![value; w * h],
                std::vec![value; w * h / 4],
                std::vec![value; w * h / 4],
            ],
            strides: [w, w / 2, w / 2],
        }
    }

    /// The visible size of plane `p`.
    pub fn plane_size(&self, p: usize) -> (usize, usize) {
        if p == 0 {
            (self.width, self.height)
        } else {
            (self.width.div_ceil(2), self.height.div_ceil(2))
        }
    }

    /// The visible samples of plane `p`, row after row.
    pub fn visible(&self, p: usize) -> Vec<u8> {
        let (w, h) = self.plane_size(p);
        (0..h)
            .flat_map(|row| {
                let start = row * self.strides[p];
                self.planes[p][start..start + w].iter().copied()
            })
            .collect()
    }

    /// Fills the samples outside the visible area by repeating the last visible column and row,
    /// as encoders do with a source picture.
    pub fn extend_edges(&mut self) {
        for p in 0..3 {
            let (w, h) = self.plane_size(p);
            let stride = self.strides[p];
            let rows = self.planes[p].len() / stride;
            let samples = &mut self.planes[p];
            for row in 0..h {
                let last = samples[row * stride + w - 1];
                samples[row * stride + w..(row + 1) * stride].fill(last);
            }
            for row in h..rows {
                samples.copy_within((h - 1) * stride..h * stride, row * stride);
            }
        }
    }
}

/// What the frame's blocks share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub tile_cols_log2: u8,
    pub tx_mode: TxMode,
}

impl Layout {
    /// The layout of a `width` by `height` frame.
    pub fn new(width: usize, height: usize, tile_cols_log2: u8, tx_mode: TxMode) -> Self {
        Self {
            mi_rows: height.div_ceil(8),
            mi_cols: width.div_ceil(8),
            tile_cols_log2,
            tx_mode,
        }
    }
}

/// Where a block starts, and the first mi column of its tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockAt {
    pub mi_row: usize,
    pub mi_col: usize,
    pub tile_start: usize,
}

/// The blocks of `grid` in decoding order.
///
/// Superblocks go row by row, and tile by tile within a row: every block's upper and left
/// neighbors come before it, which is all prediction depends on.
pub fn blocks_in_order(grid: &[BlockInfo], layout: &Layout) -> Vec<BlockAt> {
    let mut out = Vec::new();
    let tiles = 1usize << layout.tile_cols_log2;
    for sb_row in (0..layout.mi_rows).step_by(8) {
        for tile in 0..tiles {
            let start = tile_offset(tile, layout.mi_cols, layout.tile_cols_log2);
            let end = tile_offset(tile + 1, layout.mi_cols, layout.tile_cols_log2);
            for sb_col in (start..end).step_by(8) {
                partition_order(grid, layout, sb_row, sb_col, 3, start, &mut out);
            }
        }
    }
    out
}

fn partition_order(
    grid: &[BlockInfo],
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    level: u8,
    tile_start: usize,
    out: &mut Vec<BlockAt>,
) {
    if mi_row >= layout.mi_rows || mi_col >= layout.mi_cols {
        return;
    }
    let half = (1usize << level) >> 1;
    let partition = BlockSize::partition_to(level, grid[mi_row * layout.mi_cols + mi_col].size);
    let mut push = |mi_row, mi_col| {
        out.push(BlockAt {
            mi_row,
            mi_col,
            tile_start,
        });
    };
    if level == 0 {
        push(mi_row, mi_col);
        return;
    }
    match partition {
        Partition::None => push(mi_row, mi_col),
        Partition::Horz => {
            push(mi_row, mi_col);
            if mi_row + half < layout.mi_rows {
                push(mi_row + half, mi_col);
            }
        }
        Partition::Vert => {
            push(mi_row, mi_col);
            if mi_col + half < layout.mi_cols {
                push(mi_row, mi_col + half);
            }
        }
        Partition::Split => {
            for (r, c) in [
                (mi_row, mi_col),
                (mi_row, mi_col + half),
                (mi_row + half, mi_col),
                (mi_row + half, mi_col + half),
            ] {
                partition_order(grid, layout, r, c, level - 1, tile_start, out);
            }
        }
    }
}

/// One transform block of a block, as the residual syntax visits it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxBlock {
    pub plane: usize,
    /// The top-left sample in the plane.
    pub x: usize,
    pub y: usize,
    pub size: TxSize,
    pub edges: Edges,
}

/// The transform blocks of the block at `(mi_row, mi_col)` that start inside the frame, in the
/// residual syntax's order: plane by plane, raster order within each.
pub fn tx_blocks(
    layout: &Layout,
    mi_row: usize,
    mi_col: usize,
    tile_start: usize,
    block: &BlockInfo,
) -> Vec<TxBlock> {
    let luma_tx = layout.tx_mode.tx_size(block.size);
    let (width, height) = block.size.dimensions();
    let mut out = Vec::new();
    for plane in 0..3 {
        let ss = usize::from(plane > 0);
        let size = if plane == 0 {
            luma_tx
        } else {
            block.size.uv_tx_size(luma_tx)
        };
        let step = size.width() / 4;
        let num4x4w = (width as usize >> ss) / 4;
        let num4x4h = (height as usize >> ss) / 4;
        let (base_x, base_y) = ((mi_col * 8) >> ss, (mi_row * 8) >> ss);
        let (max_x, max_y) = ((layout.mi_cols * 8) >> ss, (layout.mi_rows * 8) >> ss);
        for y in (0..num4x4h).step_by(step) {
            for x in (0..num4x4w).step_by(step) {
                let (start_x, start_y) = (base_x + 4 * x, base_y + 4 * y);
                if start_x < max_x && start_y < max_y {
                    out.push(TxBlock {
                        plane,
                        x: start_x,
                        y: start_y,
                        size,
                        edges: Edges {
                            have_left: mi_col > tile_start || x > 0,
                            have_above: mi_row > 0 || y > 0,
                            not_on_right: x + step < num4x4w,
                        },
                    });
                }
            }
        }
    }
    out
}

/// Plane `plane` of `picture`, with the frame limits prediction reads within.
pub fn plane_mut<'a>(picture: &'a mut Picture, layout: &Layout, plane: usize) -> PlaneMut<'a> {
    let ss = usize::from(plane > 0);
    PlaneMut {
        stride: picture.strides[plane],
        samples: &mut picture.planes[plane],
        max_x: ((layout.mi_cols * 8) >> ss) - 1,
        max_y: ((layout.mi_rows * 8) >> ss) - 1,
    }
}

/// Reconstructs a key frame of skipped blocks: prediction only, which is what a decoder outputs
/// for it.
pub fn predict_skipped_key_frame(
    grid: &[BlockInfo],
    layout: &Layout,
    width: usize,
    height: usize,
) -> Picture {
    let mut recon = Picture::new(width, height, 0);
    for at in blocks_in_order(grid, layout) {
        let block = &grid[at.mi_row * layout.mi_cols + at.mi_col];
        let Prediction::Intra { y, uv } = block.prediction else {
            continue;
        };
        for tx in tx_blocks(layout, at.mi_row, at.mi_col, at.tile_start, block) {
            let mode = if tx.plane == 0 { y } else { uv };
            let mut plane = plane_mut(&mut recon, layout, tx.plane);
            predict(&mut plane, tx.x, tx.y, tx.edges, tx.size, mode);
        }
    }
    recon
}

/// A coded key frame: what a decoder reconstructs, and the coefficient levels of each plane, laid
/// out like the reconstruction's samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyFrame {
    pub recon: Picture,
    pub levels: [Vec<i32>; 3],
}

/// Codes a key frame whose partitions and intra modes `grid` holds: every transform block is
/// predicted from the reconstruction so far, its residual transformed and quantized, and the
/// result reconstructed, in decoding order. A block left without a nonzero level is marked
/// skipped in `grid`.
pub fn encode_key_frame(
    source: &Picture,
    grid: &mut [BlockInfo],
    layout: &Layout,
    quantization: &Quantization,
) -> Result<KeyFrame, NonConformant> {
    let lossless = quantization.lossless();
    let quantizers = [0, 1, 2].map(|plane| quant::quantizer(quantization, plane));
    let mut recon = Picture::new(source.width, source.height, 0);
    let mut levels = [0, 1, 2].map(|p| std::vec![0i32; source.planes[p].len()]);
    for at in blocks_in_order(grid, layout) {
        let block = grid[at.mi_row * layout.mi_cols + at.mi_col];
        let Prediction::Intra { y, uv } = block.prediction else {
            continue;
        };
        let mut nonzero = false;
        for tx in tx_blocks(layout, at.mi_row, at.mi_col, at.tile_start, &block) {
            let mode = if tx.plane == 0 { y } else { uv };
            let stride = source.strides[tx.plane];
            let n = tx.size.width();
            predict(
                &mut plane_mut(&mut recon, layout, tx.plane),
                tx.x,
                tx.y,
                tx.edges,
                tx.size,
                mode,
            );
            let mut residual = [0i32; 32 * 32];
            for r in 0..n {
                for c in 0..n {
                    let at = (tx.y + r) * stride + tx.x + c;
                    residual[r * n + c] = i32::from(source.planes[tx.plane][at])
                        - i32::from(recon.planes[tx.plane][at]);
                }
            }
            let tx_type = vp9e_core::modes::tx_type(tx.plane, tx.size, lossless, block.prediction);
            let mut coefficients = [0i32; 32 * 32];
            forward_transform(&residual, n, tx.size, tx_type, lossless, &mut coefficients);
            let mut block_levels = [0i32; 32 * 32];
            quant::quantize(
                &coefficients[..n * n],
                tx.size,
                &quantizers[tx.plane],
                &mut block_levels[..n * n],
            );
            if block_levels[..n * n].iter().all(|&l| l == 0) {
                continue;
            }
            nonzero = true;
            for r in 0..n {
                let at = (tx.y + r) * stride + tx.x;
                levels[tx.plane][at..at + n].copy_from_slice(&block_levels[r * n..(r + 1) * n]);
            }
            let start = tx.y * stride + tx.x;
            reconstruct(
                &block_levels[..n * n],
                tx.size,
                tx_type,
                lossless,
                quantizers[tx.plane].dequant[0],
                quantizers[tx.plane].dequant[1],
                &mut recon.planes[tx.plane][start..],
                stride,
            )?;
        }
        let (w, h) = block.size.mi_dimensions();
        for r in at.mi_row..(at.mi_row + h as usize).min(layout.mi_rows) {
            for c in at.mi_col..(at.mi_col + w as usize).min(layout.mi_cols) {
                grid[r * layout.mi_cols + c].skip = !nonzero;
            }
        }
    }
    Ok(KeyFrame { recon, levels })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_rng::Rng;
    use vp9e_core::frame::Frame;
    use vp9e_core::header::{
        ColorConfig, ColorSpace, FrameHeader, FrameType, LoopFilter, Profile, Quantization,
        Segmentation, TileLayout, tile_cols_log2_range,
    };
    use vp9e_core::modes::IntraMode;
    use vp9e_core::probs::FrameContext;

    pub(crate) const MODES: [IntraMode; 10] = [
        IntraMode::Dc,
        IntraMode::V,
        IntraMode::H,
        IntraMode::D45,
        IntraMode::D135,
        IntraMode::D117,
        IntraMode::D153,
        IntraMode::D207,
        IntraMode::D63,
        IntraMode::Tm,
    ];

    /// A grid partitioned at random into blocks of 8x8 and up, with random modes.
    pub(crate) fn random_grid(layout: &Layout, rng: &mut Rng, skip: bool) -> Vec<BlockInfo> {
        let unset = BlockInfo {
            size: BlockSize::B4x4,
            skip,
            segment_id: 0,
            prediction: Prediction::Intra {
                y: IntraMode::Dc,
                uv: IntraMode::Dc,
            },
        };
        let mut grid = std::vec![unset; layout.mi_rows * layout.mi_cols];
        for row in (0..layout.mi_rows).step_by(8) {
            for col in (0..layout.mi_cols).step_by(8) {
                split(&mut grid, layout, rng, row, col, 3, skip);
            }
        }
        grid
    }

    fn split(
        grid: &mut [BlockInfo],
        layout: &Layout,
        rng: &mut Rng,
        row: usize,
        col: usize,
        level: u8,
        skip: bool,
    ) {
        use Partition::*;
        if row >= layout.mi_rows || col >= layout.mi_cols {
            return;
        }
        let half = (1usize << level) >> 1;
        let allowed: &[Partition] = match (
            level,
            row + half < layout.mi_rows,
            col + half < layout.mi_cols,
        ) {
            (0, ..) => &[None],
            (_, true, true) => &[None, Horz, Vert, Split],
            (_, false, true) => &[Horz, Split],
            (_, true, false) => &[Vert, Split],
            (_, false, false) => &[Split],
        };
        let partition = allowed[rng.below(allowed.len() as u64) as usize];
        let origins = match partition {
            None => std::vec![(row, col)],
            Horz => std::vec![(row, col), (row + half, col)],
            Vert => std::vec![(row, col), (row, col + half)],
            Split => {
                for (r, c) in [
                    (row, col),
                    (row, col + half),
                    (row + half, col),
                    (row + half, col + half),
                ] {
                    split(grid, layout, rng, r, c, level - 1, skip);
                }
                return;
            }
        };
        let size = BlockSize::part(level, partition);
        let (w, h) = size.mi_dimensions();
        for (row, col) in origins {
            let info = BlockInfo {
                size,
                skip,
                segment_id: 0,
                prediction: Prediction::Intra {
                    y: MODES[rng.below(10) as usize],
                    uv: MODES[rng.below(10) as usize],
                },
            };
            for r in row..(row + h as usize).min(layout.mi_rows) {
                for c in col..(col + w as usize).min(layout.mi_cols) {
                    grid[r * layout.mi_cols + c] = info;
                }
            }
        }
    }

    pub(crate) fn key_header(
        width: usize,
        height: usize,
        tiles: TileLayout,
        base_q_idx: u8,
    ) -> FrameHeader {
        FrameHeader {
            profile: Profile::Zero,
            frame_type: FrameType::Key,
            show_frame: true,
            error_resilient: false,
            color: ColorConfig {
                space: ColorSpace::Bt709,
                full_range: false,
            },
            width: width as u32,
            height: height as u32,
            render_size: None,
            reset_frame_context: 0,
            refresh_frame_context: false,
            frame_parallel_decoding: true,
            frame_context_idx: 0,
            loop_filter: LoopFilter {
                level: 0,
                sharpness: 0,
                deltas: None,
            },
            quantization: Quantization {
                base_q_idx,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            },
            segmentation: Segmentation::default(),
            tiles,
        }
    }

    pub(crate) fn random_tiles(width: usize, rng: &mut Rng) -> TileLayout {
        let (min, max) = tile_cols_log2_range(width as u32);
        TileLayout {
            log2_cols: min + rng.below(u64::from(max - min) + 1) as u8,
            log2_rows: rng.below(3) as u8,
        }
    }

    /// Decodes one key frame with rusty_vp9 and returns its visible planes.
    pub(crate) fn decode(data: &[u8]) -> [Vec<u8>; 3] {
        let mut decoder = rusty_vp9::Vp9Decoder::new();
        decoder.push(data, None).unwrap();
        let frame = decoder.next_frame().unwrap();
        let (w, h) = (frame.width as usize, frame.height as usize);
        let sizes = [
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ];
        std::array::from_fn(|p| {
            let (pw, ph) = sizes[p];
            (0..ph)
                .flat_map(|row| {
                    let start = row * frame.strides[p];
                    frame.planes[p][start..start + pw].iter().copied()
                })
                .collect()
        })
    }

    pub(crate) const SIZES: [(usize, usize); 10] = [
        (1, 1),
        (8, 8),
        (17, 9),
        (64, 64),
        (65, 33),
        (130, 70),
        (64, 200),
        (352, 288),
        (520, 72),
        (1100, 40),
    ];

    #[test]
    fn skipped_key_frames_predict_what_the_decoder_outputs() {
        let mut rng = Rng::new(0x7072_6564);
        for (width, height) in SIZES {
            for tx_mode in [
                TxMode::Only4x4,
                TxMode::Allow8x8,
                TxMode::Allow16x16,
                TxMode::Allow32x32,
            ] {
                let tiles = random_tiles(width, &mut rng);
                let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
                let grid = random_grid(&layout, &mut rng, true);
                let mut out = std::vec![0; 1 << 16];
                let len = Frame {
                    header: key_header(width, height, tiles, 60),
                    tx_mode,
                    probs: &FrameContext::DEFAULT,
                    blocks: &grid,
                    levels: None,
                }
                .write(&mut out)
                .unwrap();
                let decoded = decode(&out[..len]);
                let recon = predict_skipped_key_frame(&grid, &layout, width, height);
                for (p, plane) in decoded.iter().enumerate() {
                    assert!(
                        recon.visible(p) == *plane,
                        "{width}x{height} {tx_mode:?} {tiles:?}: plane {p} differs"
                    );
                }
            }
        }
    }

    /// A picture with what a codec finds hard and easy side by side: gradients, a sharp
    /// two-level pattern like text, and noise, in 16x16 patches.
    pub(crate) fn source(width: usize, height: usize, rng: &mut Rng) -> Picture {
        let mut picture = Picture::new(width, height, 0);
        for p in 0..3 {
            let (w, h) = picture.plane_size(p);
            let stride = picture.strides[p];
            for y in 0..h {
                for x in 0..w {
                    picture.planes[p][y * stride + x] = match (x / 16 + y / 16 + p) % 3 {
                        0 => (x * 255 / w) as u8,
                        1 => {
                            if (x / 2 + y / 3) % 2 == 0 {
                                30
                            } else {
                                220
                            }
                        }
                        _ => rng.below(256) as u8,
                    };
                }
            }
        }
        picture.extend_edges();
        picture
    }

    #[test]
    fn key_frames_with_residual_decode_to_the_reconstruction() {
        let mut rng = Rng::new(0x7265_7369);
        for (width, height) in SIZES {
            for (i, base_q_idx) in [0u8, 1, 40, 120, 255].into_iter().enumerate() {
                let tx_mode = if base_q_idx == 0 {
                    TxMode::Only4x4
                } else {
                    [
                        TxMode::Only4x4,
                        TxMode::Allow8x8,
                        TxMode::Allow16x16,
                        TxMode::Allow32x32,
                    ][rng.below(4) as usize]
                };
                // Every tile-column count the width allows, in turn; tile rows at random.
                let (min, max) = tile_cols_log2_range(width as u32);
                let tiles = TileLayout {
                    log2_cols: min + (i as u8) % (max - min + 1),
                    log2_rows: rng.below(3) as u8,
                };
                let layout = Layout::new(width, height, tiles.log2_cols, tx_mode);
                let mut grid = random_grid(&layout, &mut rng, false);
                let header = key_header(width, height, tiles, base_q_idx);
                let src = source(width, height, &mut rng);
                let coded =
                    encode_key_frame(&src, &mut grid, &layout, &header.quantization).unwrap();
                let levels = [0, 1, 2].map(|p| vp9e_core::frame::Levels {
                    levels: &coded.levels[p],
                    stride: src.strides[p],
                });
                let mut out = std::vec![0; (1 << 16) + 16 * width * height];
                let len = Frame {
                    header,
                    tx_mode,
                    probs: &FrameContext::DEFAULT,
                    blocks: &grid,
                    levels: Some(levels),
                }
                .write(&mut out)
                .unwrap();
                let decoded = decode(&out[..len]);
                let what = std::format!("{width}x{height} q {base_q_idx} {tx_mode:?} {tiles:?}");
                for (p, plane) in decoded.iter().enumerate() {
                    assert!(
                        coded.recon.visible(p) == *plane,
                        "{what}: plane {p} differs"
                    );
                    if base_q_idx == 0 {
                        assert!(
                            src.visible(p) == *plane,
                            "{what}: lossless plane {p} differs"
                        );
                    }
                }
            }
        }
    }
}
