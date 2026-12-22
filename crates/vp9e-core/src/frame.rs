//! Frame assembly: the uncompressed header, the compressed header, then the tiles in raster
//! order, each but the last preceded by its size as a 4-byte big-endian integer (libvpx's
//! `vp9_pack_bitstream` and `encode_tiles`).

use core::ops::Range;

use crate::bits::BitWriter;
use crate::bool_coder::BoolWriter;
use crate::compressed::{CompressedHeader, InterCompressed, ReferenceMode, TxMode};
use crate::header::{FrameHeader, FrameType, InterpFilter};
use crate::modes::BlockInfo;
use crate::probs::{FrameContext, Table};
use crate::sink::{Coder, Counter};
use crate::tile::{SegmentMap, TileContext, write_tile};
use crate::updates::{Counts, choose};
use crate::{WriteError, check};

/// One plane's quantized coefficient levels: each transform block's levels in raster order at
/// its position in the plane, `stride` levels per row.
#[derive(Debug, Clone, Copy)]
pub struct Levels<'a> {
    pub levels: &'a [i32],
    pub stride: usize,
}

/// A frame to code: its header and every block's decisions.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    pub header: FrameHeader,
    pub tx_mode: TxMode,
    /// The probabilities the frame starts from: the defaults after a reset (key frames, error
    /// resilience, `reset_frame_context`), otherwise those stored in slot `frame_context_idx`.
    pub probs: &'a FrameContext,
    /// Whether the frame updates them where its own symbols say it pays ([`crate::updates`]),
    /// rather than coding with them as they are.
    pub updates: bool,
    /// The mode-info grid: `height / 8` rows of `width / 8` cells, rounded up, each holding the
    /// decisions of the block that covers it.
    pub blocks: &'a [BlockInfo],
    /// The coefficient levels of the Y, U and V planes. `None` when every block is skipped.
    pub levels: Option<[Levels<'a>; 3]>,
    /// The previous frame's mode-info grid, which motion vector prediction reads when the
    /// specification's `UsePrevFrameMvs` holds: the previous frame had this frame's size and was
    /// shown, and this is an inter frame without error resilience. `None` otherwise.
    pub prev_blocks: Option<&'a [BlockInfo]>,
    /// The decoder's segment map from before this frame (the specification's
    /// `PrevSegmentIds`), one id per mode-info cell, which inter frames with segmentation
    /// predict their blocks' ids from. Key frames clear it; a frame replaces it only when it has
    /// segmentation on and updates the map. `None` for frames that do not read it.
    pub prev_segment_ids: Option<&'a [u8]>,
}

/// The 8x8 mode-info units covering `pixels`.
fn mi_count(pixels: u32) -> usize {
    pixels.div_ceil(8) as usize
}

/// The first mi row or column of tile `index` of `1 << log2` (libvpx's `get_tile_offset`):
/// tiles split the superblocks as evenly as the integer division allows.
pub fn tile_offset(index: usize, mi_count: usize, log2: u8) -> usize {
    (((index * mi_count.div_ceil(8)) >> log2) << 3).min(mi_count)
}

fn write_uncompressed(
    header: &FrameHeader,
    out: &mut [u8],
    compressed_size: u16,
) -> Result<usize, WriteError> {
    let mut w = BitWriter::new(out);
    header.write(&mut w, compressed_size)?;
    Ok(w.finish()?)
}

/// Writes the uncompressed header of a frame whose compressed header takes `compressed_size`
/// bytes, and returns its length, which does not depend on that size: what a GPU coder, which
/// writes the compressed header itself, needs from the host.
pub fn write_uncompressed_header(
    header: &FrameHeader,
    compressed_size: u16,
    out: &mut [u8],
) -> Result<usize, WriteError> {
    write_uncompressed(header, out, compressed_size)
}

/// Writes the uncompressed and compressed headers of a frame whose blocks take transform sizes
/// under `tx_mode`, and returns their length: the frame starts from probabilities `start` and
/// codes its tiles with `coded`, its compressed header updating each in which they differ. The
/// tiles follow the headers.
pub fn write_headers(
    header: &FrameHeader,
    tx_mode: TxMode,
    start: &FrameContext,
    coded: &FrameContext,
    out: &mut [u8],
) -> Result<usize, WriteError> {
    let compressed = compressed_header(header, tx_mode)?;
    // The uncompressed header ends with the compressed header's size, and its own length does
    // not depend on that size: write it once to find where the compressed header starts, then
    // again with the size.
    let header_len = write_uncompressed(header, out, 0)?;
    let compressed_len = compressed.write(
        start,
        coded,
        out.get_mut(header_len..).ok_or(WriteError::Overflow)?,
    )?;
    let size = u16::try_from(compressed_len)
        .map_err(|_| WriteError::OutOfRange("compressed header size"))?;
    write_uncompressed(header, out, size)?;
    Ok(header_len + compressed_len)
}

/// What the compressed header of a frame whose blocks take transform sizes under `tx_mode`
/// carries, refusing what the encoder does not write.
fn compressed_header(
    header: &FrameHeader,
    tx_mode: TxMode,
) -> Result<CompressedHeader, WriteError> {
    let h = header;
    check(
        tx_mode != TxMode::Select || h.frame_type != FrameType::Key,
        WriteError::Unsupported("per-block transform sizes in key frames"),
    )?;
    check(
        !h.refresh_frame_context || h.frame_parallel_decoding,
        WriteError::Unsupported("backward adaptation"),
    )?;
    let seg = &h.segmentation;
    check(
        !seg.enabled || seg.data.is_some(),
        WriteError::Unsupported("segment features from an earlier frame"),
    )?;
    let inter = match h.frame_type {
        FrameType::Key => None,
        FrameType::Inter(p) => {
            check(
                p.interp_filter != InterpFilter::Switchable,
                WriteError::Unsupported("per-block interpolation filters"),
            )?;
            Some(InterCompressed {
                switchable_interp: false,
                compound_allowed: p.refs.iter().any(|r| r.sign_bias != p.refs[0].sign_bias),
                reference_mode: ReferenceMode::Single,
                allow_high_precision_mv: p.allow_high_precision_mv,
            })
        }
    };
    Ok(CompressedHeader {
        tx_mode,
        lossless: h.quantization.lossless(),
        inter,
    })
}

/// The mi rows and columns of each tile of a frame of `mi_rows` by `mi_cols` cells, raster
/// order, and whether it is the last.
fn tiles(
    header: &FrameHeader,
    mi_rows: usize,
    mi_cols: usize,
) -> impl Iterator<Item = (Range<usize>, Range<usize>, bool)> {
    let (rows_log2, cols_log2) = (header.tiles.log2_rows, header.tiles.log2_cols);
    let (tile_rows, tile_cols) = (1usize << rows_log2, 1usize << cols_log2);
    (0..tile_rows).flat_map(move |tile_row| {
        let rows = tile_offset(tile_row, mi_rows, rows_log2)
            ..tile_offset(tile_row + 1, mi_rows, rows_log2);
        (0..tile_cols).map(move |tile_col| {
            let cols = tile_offset(tile_col, mi_cols, cols_log2)
                ..tile_offset(tile_col + 1, mi_cols, cols_log2);
            let last = tile_row + 1 == tile_rows && tile_col + 1 == tile_cols;
            (rows.clone(), cols, last)
        })
    })
}

impl Frame<'_> {
    /// Writes the frame into `out` and returns its size.
    pub fn write(&self, out: &mut [u8]) -> Result<usize, WriteError> {
        self.write_counting(out, &mut [])
    }

    /// [`Self::write`], and each superblock's bits, raster order over the frame, into `bits`
    /// where it has room: the bool coder's bits from the superblock's first symbol to its last
    /// ([`BoolWriter::position`]).
    pub fn write_counting(&self, out: &mut [u8], bits: &mut [u32]) -> Result<usize, WriteError> {
        let h = &self.header;
        let (mi_rows, mi_cols) = (mi_count(h.height), mi_count(h.width));
        check(
            self.blocks.len() == mi_rows * mi_cols,
            WriteError::Inconsistent("the mode-info grid does not match the frame size"),
        )?;
        check(
            self.prev_blocks
                .is_none_or(|prev| prev.len() == self.blocks.len()),
            WriteError::Inconsistent("the previous frame's grid does not match the frame size"),
        )?;
        check(
            self.prev_blocks.is_none() || !h.error_resilient,
            WriteError::Inconsistent("previous-frame motion vectors with error resilience"),
        )?;
        let inter = matches!(h.frame_type, FrameType::Inter(_));
        check(
            !(inter && h.segmentation.enabled)
                || self
                    .prev_segment_ids
                    .is_some_and(|ids| ids.len() == self.blocks.len()),
            WriteError::Inconsistent("inter segment ids without the previous map"),
        )?;
        let compressed = compressed_header(h, self.tx_mode)?;
        let (sign_bias, allow_high_precision_mv) = match h.frame_type {
            FrameType::Key => ([false; 4], false),
            FrameType::Inter(p) => (
                [
                    false,
                    p.refs[0].sign_bias,
                    p.refs[1].sign_bias,
                    p.refs[2].sign_bias,
                ],
                p.allow_high_precision_mv,
            ),
        };
        let seg = &h.segmentation;
        let cx = TileContext {
            profile: h.profile,
            grid: self.blocks,
            mi_rows,
            mi_cols,
            key_frame: matches!(h.frame_type, FrameType::Key),
            probs: self.probs,
            // `compressed_header` refused segmentation without features.
            segments: seg
                .data
                .as_ref()
                .filter(|_| seg.enabled)
                .map(|d| &d.features),
            segment_map: seg.enabled.then(|| SegmentMap {
                update: seg.map,
                prev: self.prev_segment_ids.unwrap_or(&[]),
            }),
            tx_mode: self.tx_mode,
            lossless: h.quantization.lossless(),
            levels: self.levels.as_ref(),
            prev: self.prev_blocks,
            sign_bias,
            allow_high_precision_mv,
        };
        // The frame's own counts choose its updates; then the headers, and the tiles coded with
        // the probabilities chosen.
        let coded = if self.updates {
            let mut counts = Counts::ZERO;
            for (rows, cols, _) in tiles(h, mi_rows, mi_cols) {
                let mut counter = Counter {
                    counts: &mut counts,
                };
                write_tile(&mut counter, &cx, rows, cols, &mut [])?;
            }
            choose(self.probs, &counts, &compressed)
        } else {
            *self.probs
        };
        let cx = TileContext {
            probs: &coded,
            ..cx
        };
        let table = Table::new(&coded);
        let mut len = write_headers(h, self.tx_mode, self.probs, &coded, out)?;
        for (rows, cols, last) in tiles(h, mi_rows, mi_cols) {
            let size_len = if last { 0 } else { 4 };
            let mut w = BoolWriter::new(out.get_mut(len + size_len..).ok_or(WriteError::Overflow)?);
            let mut coder = Coder {
                w: &mut w,
                table: &table,
            };
            write_tile(&mut coder, &cx, rows, cols, bits)?;
            let tile_len = w.finish()?;
            if !last {
                let size =
                    u32::try_from(tile_len).map_err(|_| WriteError::OutOfRange("tile size"))?;
                out.get_mut(len..len + 4)
                    .ok_or(WriteError::Overflow)?
                    .copy_from_slice(&size.to_be_bytes());
            }
            len += size_len + tile_len;
        }
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{BlockSize, Partition, TxSize};
    use crate::header::{
        ColorConfig, ColorSpace, InterParams, LoopFilter, Profile, Quantization, RefSlot,
        SegmentData, SegmentFeatures, Segmentation, TileLayout, tile_cols_log2_range,
    };
    use crate::modes::{InterMode, IntraMode, Mv, Prediction, RefFrame};
    use crate::test_rng::Rng;
    use rusty_vp9::{DecodedFrame, Vp9Decoder};
    use std::vec;
    use std::vec::Vec;

    /// Odd sizes, single blocks, partial superblocks, several tile columns, and tile rows with
    /// no superblock row in them.
    const SIZES: [(u32, u32); 11] = [
        (1, 1),
        (8, 8),
        (17, 9),
        (16, 16),
        (64, 64),
        (65, 33),
        (130, 70),
        (64, 200),
        (352, 288),
        (520, 72),
        (1100, 40),
    ];

    fn header(width: u32, height: u32, frame_type: FrameType, rng: &mut Rng) -> FrameHeader {
        let (min, max) = tile_cols_log2_range(width);
        FrameHeader {
            profile: Profile::Zero,
            frame_type,
            show_frame: true,
            error_resilient: false,
            color: ColorConfig {
                space: ColorSpace::Bt709,
                full_range: false,
            },
            width,
            height,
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
                base_q_idx: 100,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
            },
            segmentation: Segmentation::default(),
            tiles: TileLayout {
                log2_cols: min + rng.below(u64::from(max - min) + 1) as u8,
                log2_rows: rng.below(3) as u8,
            },
        }
    }

    /// A P frame that predicts every block from LAST with a zero motion vector and no residual,
    /// all implied by segment 0's features, and stores itself into slot 0.
    fn copy_header(width: u32, height: u32, rng: &mut Rng) -> FrameHeader {
        let refs = [0, 1, 2].map(|slot| RefSlot {
            slot,
            sign_bias: false,
        });
        let mut h = header(
            width,
            height,
            FrameType::Inter(InterParams {
                refresh: 1,
                refs,
                size_from_ref: Some(0),
                allow_high_precision_mv: false,
                interp_filter: InterpFilter::Regular,
            }),
            rng,
        );
        let mut features = [SegmentFeatures::default(); 8];
        features[0] = SegmentFeatures {
            ref_frame: Some(1),
            skip: true,
            ..SegmentFeatures::default()
        };
        h.segmentation = Segmentation {
            enabled: true,
            map: None,
            data: Some(SegmentData {
                absolute: false,
                features,
            }),
        };
        h
    }

    type MakeBlock<'a> = &'a mut dyn FnMut(&mut Rng, BlockSize, usize, usize) -> BlockInfo;

    struct Grid {
        cells: Vec<BlockInfo>,
        mi_rows: usize,
        mi_cols: usize,
    }

    impl Grid {
        /// Partitions every superblock at random, as far as the frame edges allow, into blocks
        /// of 8x8 and larger whose decisions `block` makes from their size and position.
        fn random(width: u32, height: u32, rng: &mut Rng, block: MakeBlock<'_>) -> Self {
            let unset = BlockInfo {
                size: BlockSize::B4x4,
                skip: false,
                segment_id: 0,
                prediction: Prediction::Intra {
                    y: IntraMode::Dc,
                    uv: IntraMode::Dc,
                },
                tx_size: TxSize::Tx4x4,
            };
            let (mi_rows, mi_cols) = (mi_count(height), mi_count(width));
            let mut grid = Self {
                cells: vec![unset; mi_rows * mi_cols],
                mi_rows,
                mi_cols,
            };
            for row in (0..mi_rows).step_by(8) {
                for col in (0..mi_cols).step_by(8) {
                    grid.partition(rng, row, col, 3, block);
                }
            }
            assert!(grid.cells.iter().all(|b| b.size != BlockSize::B4x4));
            grid
        }

        fn partition(
            &mut self,
            rng: &mut Rng,
            row: usize,
            col: usize,
            level: u8,
            block: MakeBlock<'_>,
        ) {
            use Partition::*;
            if row >= self.mi_rows || col >= self.mi_cols {
                return;
            }
            let half = (1usize << level) >> 1;
            let has_rows = row + half < self.mi_rows;
            let has_cols = col + half < self.mi_cols;
            let allowed: &[Partition] = match (level, has_rows, has_cols) {
                (0, ..) => &[None],
                (_, true, true) => &[None, Horz, Vert, Split],
                (_, false, true) => &[Horz, Split],
                (_, true, false) => &[Vert, Split],
                (_, false, false) => &[Split],
            };
            let partition = pick(rng, allowed);
            let origins = match partition {
                None => vec![(row, col)],
                Horz => vec![(row, col), (row + half, col)],
                Vert => vec![(row, col), (row, col + half)],
                Split => {
                    for (r, c) in [
                        (row, col),
                        (row, col + half),
                        (row + half, col),
                        (row + half, col + half),
                    ] {
                        self.partition(rng, r, c, level - 1, block);
                    }
                    return;
                }
            };
            let size = BlockSize::part(level, partition);
            let (w, h) = size.mi_dimensions();
            for (row, col) in origins {
                if row >= self.mi_rows || col >= self.mi_cols {
                    continue;
                }
                let info = block(rng, size, row, col);
                for r in row..(row + h as usize).min(self.mi_rows) {
                    for c in col..(col + w as usize).min(self.mi_cols) {
                        self.cells[r * self.mi_cols + c] = info;
                    }
                }
            }
        }
    }

    fn pick<T: Copy>(rng: &mut Rng, from: &[T]) -> T {
        from[rng.below(from.len() as u64) as usize]
    }

    /// A key frame of skipped intra blocks, each with modes from `modes(above, left)` for the
    /// neighbors it has.
    fn key_frame(
        width: u32,
        height: u32,
        rng: &mut Rng,
        modes: fn(bool, bool) -> &'static [IntraMode],
    ) -> (FrameHeader, Grid) {
        let h = header(width, height, FrameType::Key, rng);
        let mi_cols = mi_count(width);
        let log2_cols = h.tiles.log2_cols;
        let grid = Grid::random(width, height, rng, &mut |rng, size, row, col| {
            let tile_start = (0..1usize << log2_cols)
                .map(|t| tile_offset(t, mi_cols, log2_cols))
                .filter(|&start| start <= col)
                .max()
                .unwrap();
            let allowed = modes(row > 0, col > tile_start);
            BlockInfo {
                size,
                skip: true,
                segment_id: 0,
                prediction: Prediction::Intra {
                    y: pick(rng, allowed),
                    uv: pick(rng, allowed),
                },
                tx_size: TxMode::Allow32x32.tx_size(size),
            }
        });
        (h, grid)
    }

    /// The modes that keep a flat picture flat for the neighbors a block has: VP9 predicts from
    /// 127 where there is no row above and from 129 where there is no column to the left.
    fn flat_modes(above: bool, left: bool) -> &'static [IntraMode] {
        use IntraMode::*;
        match (above, left) {
            (false, false) => &[Dc],
            (true, false) => &[Dc, V],
            (false, true) => &[Dc, H, D207],
            (true, true) => &[Dc, V, H, D135, D117, D153, D207, Tm],
        }
    }

    fn any_mode(_: bool, _: bool) -> &'static [IntraMode] {
        use IntraMode::*;
        &[Dc, V, H, D45, D135, D117, D153, D207, D63, Tm]
    }

    fn encode(header: FrameHeader, grid: &Grid) -> Vec<u8> {
        let mut out = vec![0; 4096 + grid.cells.len() * 4];
        // These streams code no segment map, so the decoder's stays a key frame's: all 0.
        let no_map = vec![0u8; grid.cells.len()];
        let frame = Frame {
            header,
            tx_mode: TxMode::Allow32x32,
            probs: &FrameContext::DEFAULT,
            updates: true,
            blocks: &grid.cells,
            levels: None,
            prev_blocks: None,
            prev_segment_ids: Some(&no_map),
        };
        let len = frame.write(&mut out).unwrap();
        out.truncate(len);
        out
    }

    fn decode(decoder: &mut Vp9Decoder, data: &[u8]) -> DecodedFrame {
        decoder.push(data, None).unwrap();
        decoder.next_frame().unwrap()
    }

    /// The visible samples of each plane.
    fn planes(frame: &DecodedFrame) -> Vec<Vec<u8>> {
        assert_eq!(frame.bit_depth, 8);
        let (w, h) = (frame.width as usize, frame.height as usize);
        let chroma = (w.div_ceil(2), h.div_ceil(2));
        [(w, h), chroma, chroma]
            .iter()
            .enumerate()
            .map(|(p, &(pw, ph))| {
                (0..ph)
                    .flat_map(|row| {
                        let start = row * frame.strides[p];
                        frame.planes[p][start..start + pw].iter().copied()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn superblock_bits_add_up_to_their_tiles() {
        let mut rng = Rng::new(0x7362_6269_7473);
        for (width, height) in SIZES {
            for _ in 0..3 {
                let (h, grid) = key_frame(width, height, &mut rng, any_mode);
                let sbs = mi_count(height).div_ceil(8) * mi_count(width).div_ceil(8);
                let mut bits = vec![u32::MAX; sbs];
                let mut out = vec![0; 4096 + grid.cells.len() * 4];
                let no_map = vec![0u8; grid.cells.len()];
                let len = Frame {
                    header: h,
                    tx_mode: TxMode::Allow32x32,
                    probs: &FrameContext::DEFAULT,
                    updates: false,
                    blocks: &grid.cells,
                    levels: None,
                    prev_blocks: None,
                    prev_segment_ids: Some(&no_map),
                }
                .write_counting(&mut out, &mut bits)
                .unwrap();
                let fc = &FrameContext::DEFAULT;
                let headers =
                    write_headers(&h, TxMode::Allow32x32, fc, fc, &mut [0; 4096]).unwrap();
                let tiles = 1i64 << (h.tiles.log2_rows + h.tiles.log2_cols);
                let tile_bits = (len - headers) as i64 * 8 - 32 * (tiles - 1);
                assert!(bits.iter().all(|&b| b != u32::MAX), "{width}x{height}");
                let sum: i64 = bits.iter().map(|&b| i64::from(b)).sum();
                // Each tile adds its marker bit, and the end's flush of up to 32 bits and a byte
                // of padding, to its superblocks' bits, less up to 23 bits left in the interval.
                assert!(
                    (tile_bits - 41 * tiles..=tile_bits + 22 * tiles).contains(&sum),
                    "{width}x{height}, {:?}: {sum} bits in superblocks, {tile_bits} in tiles",
                    h.tiles
                );
            }
        }
    }

    #[test]
    fn flat_key_frames_decode_flat() {
        let mut rng = Rng::new(0x666c_6174);
        for (width, height) in SIZES {
            for _ in 0..3 {
                let (h, grid) = key_frame(width, height, &mut rng, flat_modes);
                let frame = decode(&mut Vp9Decoder::new(), &encode(h, &grid));
                assert_eq!((frame.width, frame.height), (width, height));
                for plane in planes(&frame) {
                    assert!(
                        plane.iter().all(|&s| s == 128),
                        "{width}x{height}, {:?}",
                        h.tiles
                    );
                }
            }
        }
    }

    #[test]
    fn skip_segment_inter_frames_copy_their_reference() {
        let mut rng = Rng::new(0x636f_7079);
        for (width, height) in SIZES {
            let mut decoder = Vp9Decoder::new();
            let (h, grid) = key_frame(width, height, &mut rng, any_mode);
            let key = planes(&decode(&mut decoder, &encode(h, &grid)));
            for _ in 0..3 {
                let h = copy_header(width, height, &mut rng);
                let grid = Grid::random(width, height, &mut rng, &mut |_, size, _, _| BlockInfo {
                    size,
                    skip: true,
                    segment_id: 0,
                    prediction: Prediction::Inter {
                        reference: RefFrame::Last,
                        mode: InterMode::Zero,
                        mv: Mv::ZERO,
                    },
                    tx_size: TxMode::Allow32x32.tx_size(size),
                });
                let frame = decode(&mut decoder, &encode(h, &grid));
                assert_eq!((frame.width, frame.height), (width, height));
                assert!(planes(&frame) == key, "{width}x{height}, {:?}", h.tiles);
            }
        }
    }

    /// An inter frame predicting from slot 0, without segmentation.
    fn plain_inter_header(width: u32, height: u32, rng: &mut Rng) -> FrameHeader {
        let refs = [0, 1, 2].map(|slot| RefSlot {
            slot,
            sign_bias: false,
        });
        header(
            width,
            height,
            FrameType::Inter(InterParams {
                refresh: 1,
                refs,
                size_from_ref: Some(0),
                allow_high_precision_mv: false,
                interp_filter: InterpFilter::Regular,
            }),
            rng,
        )
    }

    /// Coefficient levels for each plane of a frame, in planes padded to whole superblocks:
    /// mostly zero, the rest small.
    fn random_levels(width: u32, height: u32, rng: &mut Rng) -> [(Vec<i32>, usize); 3] {
        let (w, h) = (
            mi_count(width).div_ceil(8) * 64,
            mi_count(height).div_ceil(8) * 64,
        );
        [(w, h), (w / 2, h / 2), (w / 2, h / 2)].map(|(pw, ph)| {
            let levels = (0..pw * ph)
                .map(|_| {
                    if rng.below(12) == 0 {
                        rng.below(5) as i32 - 2
                    } else {
                        0
                    }
                })
                .collect();
            (levels, pw)
        })
    }

    /// An inter frame's block at random, of `size`: intra, ZEROMV or NEWMV, a third of them
    /// skipped, its transform size what `tx_mode` sets, or under `Select` any that fits where
    /// it codes one.
    fn random_inter_block(rng: &mut Rng, size: BlockSize, tx_mode: TxMode) -> BlockInfo {
        let modes = any_mode(true, true);
        let prediction = match rng.below(4) {
            0 => Prediction::Intra {
                y: pick(rng, modes),
                uv: pick(rng, modes),
            },
            1 => Prediction::Inter {
                reference: RefFrame::Last,
                mode: InterMode::Zero,
                mv: Mv::ZERO,
            },
            _ => Prediction::Inter {
                reference: RefFrame::Last,
                mode: InterMode::New,
                mv: Mv {
                    row: 2 * (rng.below(33) as i16 - 16),
                    col: 2 * (rng.below(33) as i16 - 16),
                },
            },
        };
        let skip = rng.below(3) == 0;
        let inter = matches!(prediction, Prediction::Inter { .. });
        let sizes = [
            TxSize::Tx4x4,
            TxSize::Tx8x8,
            TxSize::Tx16x16,
            TxSize::Tx32x32,
        ];
        let tx_size = if tx_mode == TxMode::Select && !(skip && inter) {
            pick(rng, &sizes[..=size.max_tx_size() as usize])
        } else {
            tx_mode.tx_size(size)
        };
        BlockInfo {
            size,
            skip,
            segment_id: 0,
            prediction,
            tx_size,
        }
    }

    #[test]
    fn updates_change_the_bytes_not_the_pictures() {
        let mut rng = Rng::new(0x7570_6461_7465);
        let (mut with, mut without) = (0, 0);
        for (width, height) in SIZES {
            let mut decoders = [Vp9Decoder::new(), Vp9Decoder::new()];
            let modes = any_mode(true, true);
            let key = Grid::random(width, height, &mut rng, &mut |rng, size, _, _| BlockInfo {
                size,
                skip: rng.below(3) == 0,
                segment_id: 0,
                prediction: Prediction::Intra {
                    y: pick(rng, modes),
                    uv: pick(rng, modes),
                },
                tx_size: TxMode::Allow32x32.tx_size(size),
            });
            let [inter, select] = [TxMode::Allow32x32, TxMode::Select].map(|tx_mode| {
                Grid::random(width, height, &mut rng, &mut |rng, size, _, _| {
                    random_inter_block(rng, size, tx_mode)
                })
            });
            let frames = [
                (
                    header(width, height, FrameType::Key, &mut rng),
                    &key,
                    None,
                    TxMode::Allow32x32,
                ),
                (
                    plain_inter_header(width, height, &mut rng),
                    &inter,
                    Some(&key.cells[..]),
                    TxMode::Allow32x32,
                ),
                (
                    plain_inter_header(width, height, &mut rng),
                    &select,
                    Some(&inter.cells[..]),
                    TxMode::Select,
                ),
            ];
            for (h, grid, prev, tx_mode) in frames {
                let levels = random_levels(width, height, &mut rng);
                let [y, u, v] = &levels;
                let coded = [true, false].map(|updates| {
                    let frame = Frame {
                        header: h,
                        tx_mode,
                        probs: &FrameContext::DEFAULT,
                        updates,
                        blocks: &grid.cells,
                        levels: Some([y, u, v].map(|(levels, stride)| Levels {
                            levels,
                            stride: *stride,
                        })),
                        prev_blocks: prev,
                        prev_segment_ids: None,
                    };
                    let mut out = vec![0; 65536 + 1024 * grid.cells.len()];
                    let len = frame.write(&mut out).unwrap();
                    out.truncate(len);
                    out
                });
                with += coded[0].len();
                without += coded[1].len();
                let [a, b] = [0, 1].map(|i| planes(&decode(&mut decoders[i], &coded[i])));
                assert!(a == b, "{width}x{height} {:?}", h.frame_type);
            }
        }
        assert!(
            with < without,
            "{with} bytes with updates, {without} without"
        );
    }

    #[test]
    fn what_cannot_be_coded_is_refused() {
        let mut rng = Rng::new(7);
        let mut out = vec![0; 4096];
        let (h, grid) = key_frame(24, 24, &mut rng, flat_modes);
        let write = |blocks: &[BlockInfo], out: &mut [u8]| {
            Frame {
                header: h,
                tx_mode: TxMode::Allow32x32,
                probs: &FrameContext::DEFAULT,
                updates: true,
                blocks,
                levels: None,
                prev_blocks: None,
                prev_segment_ids: None,
            }
            .write(out)
        };
        assert!(write(&grid.cells, &mut out).is_ok());
        assert!(matches!(
            write(&grid.cells[1..], &mut out),
            Err(WriteError::Inconsistent(_))
        ));
        // A 24x24 frame lies inside the top-left quarter of its superblock, which must split.
        let mut whole = grid.cells.clone();
        whole.iter_mut().for_each(|b| b.size = BlockSize::B64x64);
        assert!(matches!(
            write(&whole, &mut out),
            Err(WriteError::Inconsistent(_))
        ));
        // Residual needs coefficient levels.
        let mut residual = grid.cells.clone();
        residual[0].skip = false;
        assert!(matches!(
            write(&residual, &mut out),
            Err(WriteError::Inconsistent(_))
        ));
        let mut inter = grid.cells.clone();
        inter[0].prediction = Prediction::Inter {
            reference: RefFrame::Last,
            mode: InterMode::Zero,
            mv: Mv::ZERO,
        };
        assert!(matches!(
            write(&inter, &mut out),
            Err(WriteError::Inconsistent(_))
        ));
        // Allow32x32 sets each block's transform size; key frames do not choose their own.
        let mut smaller = grid.cells.clone();
        smaller[0].tx_size = TxSize::Tx4x4;
        assert_ne!(grid.cells[0].tx_size, TxSize::Tx4x4);
        assert!(matches!(
            write(&smaller, &mut out),
            Err(WriteError::Inconsistent(_))
        ));
        let select = Frame {
            header: h,
            tx_mode: TxMode::Select,
            probs: &FrameContext::DEFAULT,
            updates: true,
            blocks: &grid.cells,
            levels: None,
            prev_blocks: None,
            prev_segment_ids: None,
        };
        assert!(matches!(
            select.write(&mut out),
            Err(WriteError::Unsupported(_))
        ));
        assert!(matches!(
            write(&grid.cells, &mut out[..8]),
            Err(WriteError::Overflow)
        ));
        // Error resilience turns the previous frame's motion vectors off.
        let resilient = Frame {
            header: FrameHeader {
                error_resilient: true,
                ..h
            },
            tx_mode: TxMode::Allow32x32,
            probs: &FrameContext::DEFAULT,
            updates: true,
            blocks: &grid.cells,
            levels: None,
            prev_blocks: Some(&grid.cells),
            prev_segment_ids: None,
        };
        assert!(matches!(
            resilient.write(&mut out),
            Err(WriteError::Inconsistent(_))
        ));
        assert!(
            Frame {
                prev_blocks: None,
                ..resilient
            }
            .write(&mut out)
            .is_ok()
        );
    }
}
