//! Entropy coding of frames on the GPU. Each superblock's bool symbols are counted and placed in
//! tile order; superblocks write their partition and mode info symbols, and transform blocks their
//! tokens, side by side; then each tile's symbols are bool-coded by a thread of its own into a slot
//! of device memory, and the tiles are gathered into host memory as the frame carries them. A frame
//! whose symbols do not fit in [`EntropyOutput`]'s room for them is coded by one thread per tile
//! generating and coding its symbols as they come. The host writes the frame's headers
//! ([`vp9e_core::frame::write_headers`]) and appends the tiles after them.

use vp9e_core::compressed::TxMode;
use vp9e_core::header::{FrameHeader, FrameType, SegmentFeatures, Segmentation};
use vp9e_core::probs::FrameContext;
use vp9e_core::tables::{mode, scan, token};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{
    entropy_code, entropy_modes, entropy_scan, entropy_tokens, gather_tiles, param_bytes,
    tile_entropy,
};

use crate::frame::FrameOutput;
use crate::inter::{mvref_tables, upload};
use crate::statics::StaticMap;

/// The tile kernel's parameters: the frame, then its segmentation.
const PARAMS: usize = size_of::<tile_entropy::Frame>() + size_of::<tile_entropy::Segments>();

/// Workgroups of the gather, 64 threads each. The host cannot size the dispatch to the coded
/// length, so this many threads share the words of any length.
const GATHER_GROUPS: u32 = 64;

/// The bool symbols a frame of [`EntropyOutput::new`] has room for, per sample of its luma plane:
/// every P frame of the desktop measured at 1080p, and key frames down to q 100. A frame with more
/// takes the serial path.
pub const SYMBOLS_PER_SAMPLE: usize = 3;

fn word(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::OutOfBounds)
}

fn widen<T: Copy + Into<u32>, const N: usize>(table: &[T; N]) -> [u32; N] {
    table.map(Into::into)
}

/// VP9's static tables, as the tile kernel reads them.
fn tables() -> Box<tile_entropy::Tables> {
    use scan::*;
    let cat_probs = [
        &token::CAT1_PROBS[..],
        &token::CAT2_PROBS,
        &token::CAT3_PROBS,
        &token::CAT4_PROBS,
        &token::CAT5_PROBS,
        &token::CAT6_PROBS,
    ]
    .concat();
    Box::new(tile_entropy::Tables {
        scan4: [
            widen(&DEFAULT_SCAN_4X4),
            widen(&COL_SCAN_4X4),
            widen(&ROW_SCAN_4X4),
        ],
        scan8: [
            widen(&DEFAULT_SCAN_8X8),
            widen(&COL_SCAN_8X8),
            widen(&ROW_SCAN_8X8),
        ],
        scan16: [
            widen(&DEFAULT_SCAN_16X16),
            widen(&COL_SCAN_16X16),
            widen(&ROW_SCAN_16X16),
        ],
        scan32: widen(&DEFAULT_SCAN_32X32),
        neighbors4: [
            widen(&DEFAULT_SCAN_4X4_NEIGHBORS),
            widen(&COL_SCAN_4X4_NEIGHBORS),
            widen(&ROW_SCAN_4X4_NEIGHBORS),
        ],
        neighbors8: [
            widen(&DEFAULT_SCAN_8X8_NEIGHBORS),
            widen(&COL_SCAN_8X8_NEIGHBORS),
            widen(&ROW_SCAN_8X8_NEIGHBORS),
        ],
        neighbors16: [
            widen(&DEFAULT_SCAN_16X16_NEIGHBORS),
            widen(&COL_SCAN_16X16_NEIGHBORS),
            widen(&ROW_SCAN_16X16_NEIGHBORS),
        ],
        neighbors32: widen(&DEFAULT_SCAN_32X32_NEIGHBORS),
        band4: widen(&token::COEFBAND_4X4),
        band8plus: widen(&token::COEFBAND_8X8PLUS),
        pareto: token::PARETO8_FULL.map(|row| widen(&row)),
        cat_probs: core::array::from_fn(|i| cat_probs[i].into()),
        energy_class: widen(&token::ENERGY_CLASS),
        kf_y_mode: mode::KF_Y_MODE_PROBS.map(|above| above.map(|left| widen(&left))),
        kf_uv_mode: mode::KF_UV_MODE_PROBS.map(|row| widen(&row)),
        kf_partition: mode::KF_PARTITION_PROBS.map(|row| widen(&row)),
    })
}

/// The probabilities of `context` that the tile kernel codes with.
fn probs(context: &FrameContext) -> tile_entropy::Probs {
    let [vertical, horizontal] = context.mv.comps;
    tile_entropy::Probs {
        coef: context.coef.map(|size| {
            size.map(|plane| plane.map(|inter| inter.map(|band| band.map(|c| widen(&c)))))
        }),
        skip: widen(&context.skip),
        pad: 0,
        partition: context.partition.map(|row| widen(&row)),
        y_mode: context.y_mode.map(|row| widen(&row)),
        uv_mode: context.uv_mode.map(|row| widen(&row)),
        is_inter: widen(&context.is_inter),
        single_ref: context.single_ref.map(|row| widen(&row)),
        inter_mode: context.inter_mode.map(|row| widen(&row)),
        mv_joints: widen(&context.mv.joints),
        mv_sign: [vertical.sign, horizontal.sign].map(u32::from),
        mv_classes: [widen(&vertical.classes), widen(&horizontal.classes)],
        mv_class0: [vertical.class0[0], horizontal.class0[0]].map(u32::from),
        mv_bits: [widen(&vertical.bits), widen(&horizontal.bits)],
        mv_class0_fp: [vertical.class0_fp, horizontal.class0_fp].map(|fp| fp.map(|r| widen(&r))),
        mv_fp: [widen(&vertical.fp), widen(&horizontal.fp)],
        mv_class0_hp: [vertical.class0_hp, horizontal.class0_hp].map(u32::from),
        mv_hp: [vertical.hp, horizontal.hp].map(u32::from),
    }
}

/// The frame's segmentation, as the tile kernel reads it.
fn segments(seg: &Segmentation) -> tile_entropy::Segments {
    let features = seg
        .data
        .filter(|_| seg.enabled)
        .map_or([SegmentFeatures::default(); 8], |d| d.features);
    let temporal = seg.map.and_then(|m| m.temporal);
    tile_entropy::Segments {
        enabled: u32::from(seg.enabled),
        update_map: u32::from(seg.map.is_some()),
        temporal: u32::from(temporal.is_some()),
        pad: 0,
        tree_probs: seg.map.map_or([255; 7], |m| m.tree_probs).map(u32::from),
        pred_probs: temporal.unwrap_or([255; 3]).map(u32::from),
        skip: features.map(|f| u32::from(f.skip)),
        ref_frame: features.map(|f| f.ref_frame.map_or(4, u32::from)),
    }
}

/// A frame for the entropy coder: the header the host writes and the transform mode, which the
/// tiles must agree with, the frame's coded blocks, the previous frame's blocks where motion
/// vector prediction reads them (see [`crate::inter::InterFrameParams::prev`]), and the static map
/// whose kinds an inter frame's superblocks' bits are counted by ([`EntropyOutput::parts`]) and
/// whose histories the coded superblocks set.
///
/// An inter frame with segmentation predicts its blocks' segment ids from `prev`'s cells, which
/// must hold the decoder's segment map: they do when every frame with segmentation updates the
/// map and, once one has, every later frame up to the next key frame has segmentation.
#[derive(Debug)]
pub struct EntropyFrame<'a, B> {
    pub header: &'a FrameHeader,
    pub tx_mode: TxMode,
    pub blocks: &'a FrameOutput<B>,
    pub prev: Option<&'a FrameOutput<B>>,
    /// The session's map, after an inter frame's quantizer choice; without one, every superblock
    /// counts as changed, and no history is kept.
    pub map: Option<&'a StaticMap<B>>,
}

/// Room for a frame's headers in [`EntropyOutput`]'s host memory, before its tiles.
pub const HEADER_ROOM: usize = 1024;

/// The words before the headers' room in [`EntropyOutput`]'s host memory: the gathered length,
/// then the bits of the frame's changed superblocks and of its refined ones, then the path that
/// coded it.
const HEAD: usize = 16;

/// Where one frame's tiles are coded, and gathered for the host.
#[derive(Debug)]
pub struct EntropyOutput<B> {
    /// The parallel path's bool symbols, two a word; per superblock, two words of counts and two
    /// of firsts; three words per transform block, its jobs; and three of layout (see
    /// [`tile_entropy::Frame`]).
    symbols: B,
    counts: B,
    firsts: B,
    jobs: B,
    layout: B,
    /// The frame's 8x8 cells, rows and columns.
    mi_rows: usize,
    mi_cols: usize,
    /// `capacity` bytes per tile, in device memory.
    slots: B,
    /// Each tile's coded size, one word each.
    sizes: B,
    /// Each tile's bits of changed superblocks and of refined ones, two words each.
    parts: B,
    /// In host memory: the gathered length in the first word, the parts' bits in the next two and
    /// the path in the fourth, then [`HEADER_ROOM`] bytes whose end the host fills with the
    /// frame's headers, then the tiles.
    gathered: B,
    /// The tile kernel's frame parameters, and where the host writes them first.
    frame: B,
    staging: B,
    tiles: usize,
    capacity: usize,
    symbol_capacity: u32,
}

impl<B: GpuBuffer> EntropyOutput<B> {
    /// Room for `width` by `height` frames of `tiles` tiles of at most `capacity` coded bytes each,
    /// and for [`SYMBOLS_PER_SAMPLE`] bool symbols per sample.
    pub fn new<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        tiles: usize,
        capacity: usize,
    ) -> Result<Self, Error> {
        let symbols = SYMBOLS_PER_SAMPLE * width * height;
        Self::with_symbols(gpu, width, height, tiles, capacity, symbols)
    }

    /// [`Self::new`] with room for `symbols` bool symbols: a frame with more takes the serial path.
    pub fn with_symbols<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        tiles: usize,
        capacity: usize,
        symbols: usize,
    ) -> Result<Self, Error> {
        let capacity = capacity.next_multiple_of(4);
        // Whole words of two symbols.
        let symbols = symbols.next_multiple_of(2);
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let superblocks = mi_rows.div_ceil(8) * mi_cols.div_ceil(8);
        // At most a transform block per 4x4 unit of every plane.
        let jobs = 6 * mi_rows * mi_cols;
        Ok(Self {
            // Room for one at least: an empty buffer has no address.
            symbols: gpu.alloc(2 * symbols.max(1), Memory::Device)?,
            counts: gpu.alloc(8 * superblocks, Memory::Device)?,
            firsts: gpu.alloc(8 * superblocks, Memory::Device)?,
            jobs: gpu.alloc(12 * jobs, Memory::Device)?,
            layout: gpu.alloc(12, Memory::Device)?,
            mi_rows,
            mi_cols,
            slots: gpu.alloc(tiles * capacity, Memory::Device)?,
            sizes: gpu.alloc(tiles * 4, Memory::Device)?,
            parts: gpu.alloc(tiles * 8, Memory::Device)?,
            gathered: gpu.alloc(HEAD + HEADER_ROOM + tiles * (capacity + 4), Memory::Host)?,
            frame: gpu.alloc(PARAMS, Memory::Device)?,
            staging: gpu.alloc(PARAMS, Memory::Host)?,
            tiles,
            capacity,
            symbol_capacity: u32::try_from(symbols).map_err(|_| Error::OutOfBounds)?,
        })
    }

    /// Once the work recorded into this output is done: appends the tiles to `out`, as the frame
    /// carries them after its headers, and returns their length. `None`, with nothing appended,
    /// if a tile did not fit in its slot.
    pub fn read(&self, out: &mut Vec<u8>) -> Result<Option<usize>, Error> {
        let Some(length) = self.tiles_length()? else {
            return Ok(None);
        };
        let start = out.len();
        out.resize(start + length, 0);
        self.gathered.read(HEAD + HEADER_ROOM, &mut out[start..])?;
        Ok(Some(length))
    }

    /// Writes a frame's headers where they end at its tiles, so that [`Self::frame`] needs no
    /// copy. No work recorded into this output may be in flight.
    pub fn write_headers(&self, headers: &[u8]) -> Result<(), Error> {
        let at = HEADER_ROOM
            .checked_sub(headers.len())
            .ok_or(Error::OutOfBounds)?;
        self.gathered.write(HEAD + at, headers)
    }

    /// The device address of the host memory the headers are written into, and the byte at which
    /// `headers` bytes of them start.
    pub fn headers_at(&self, headers: usize) -> Result<(u64, usize), Error> {
        let at = HEADER_ROOM.checked_sub(headers).ok_or(Error::OutOfBounds)?;
        Ok((self.gathered.address(), HEAD + at))
    }

    /// Once the work recorded into this output is done: the whole frame in place, its `headers`
    /// bytes of headers ([`Self::write_headers`]) and its tiles. `None` if a tile did not fit in
    /// its slot.
    ///
    /// # Safety
    ///
    /// No work recorded into this output may be in flight, or recorded, while the slice lives.
    pub unsafe fn frame(&self, headers: usize) -> Result<Option<&[u8]>, Error> {
        let Some(length) = self.tiles_length()? else {
            return Ok(None);
        };
        let at = HEADER_ROOM.checked_sub(headers).ok_or(Error::OutOfBounds)?;
        // SAFETY: nothing writes this output while the slice lives (the caller's contract).
        unsafe { self.gathered.host_bytes(HEAD + at, headers + length) }.map(Some)
    }

    /// Once the work recorded into this output is done: `None` if the frame's tiles were
    /// gathered, otherwise their length, at least, the frame being over its limit or a tile over
    /// its slot.
    pub fn over(&self) -> Result<Option<usize>, Error> {
        let length = self.length_word()?;
        if length >> 31 == 0 {
            return Ok(None);
        }
        usize::try_from(length & 0x7fff_ffff)
            .map(Some)
            .map_err(|_| Error::OutOfBounds)
    }

    /// Once the work recorded into this output is done: the bits of the frame's changed
    /// superblocks and of its refined ones, gathered or not (D47).
    pub fn parts(&self) -> Result<[u32; 2], Error> {
        let mut words = [0; 8];
        self.gathered.read(4, &mut words)?;
        let [a, b, c, d, e, f, g, h] = words;
        Ok([
            u32::from_le_bytes([a, b, c, d]),
            u32::from_le_bytes([e, f, g, h]),
        ])
    }

    /// Once the work recorded into this output is done: whether the frame's symbols were generated
    /// side by side and its tiles coded from them, rather than each tile's as they came, for a
    /// frame with more symbols than there is room for.
    pub fn parallel(&self) -> Result<bool, Error> {
        let mut word = [0; 4];
        self.gathered.read(12, &mut word)?;
        Ok(u32::from_le_bytes(word) != 0)
    }

    /// The device address of the gathered length word, in host memory, whose top bit marks a
    /// frame not gathered.
    pub fn length_address(&self) -> u64 {
        self.gathered.address()
    }

    fn length_word(&self) -> Result<u32, Error> {
        let mut length = [0; 4];
        self.gathered.read(0, &mut length)?;
        Ok(u32::from_le_bytes(length))
    }

    /// The gathered tiles' length, or `None` if they were not gathered.
    fn tiles_length(&self) -> Result<Option<usize>, Error> {
        let length = self.length_word()?;
        if length >> 31 != 0 {
            return Ok(None);
        }
        usize::try_from(length)
            .map(Some)
            .map_err(|_| Error::OutOfBounds)
    }
}

/// The entropy coding kernels, loaded, and the tables they read, in device memory.
#[derive(Debug)]
pub struct EntropyCoder<K, B> {
    modes: K,
    scan: K,
    tile: K,
    tokens: K,
    code: K,
    gather: K,
    tables: B,
    /// The default probabilities, which every frame codes with: key frames reset them, and no
    /// frame refreshes them.
    probs: B,
    mvref: B,
}

impl<K, B: GpuBuffer> EntropyCoder<K, B> {
    /// Loads the kernels and uploads their tables, waiting for the upload.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(gpu: &G) -> Result<Self, Error> {
        let tables = tables();
        let probs = probs(&FrameContext::DEFAULT);
        let (tables, probs) = (param_bytes(&*tables), param_bytes(&probs));
        let staging = gpu.alloc(tables.len() + probs.len(), Memory::Host)?;
        staging.write(0, tables)?;
        staging.write(tables.len(), probs)?;
        let coder = Self {
            modes: gpu.load(&entropy_modes::KERNEL)?,
            scan: gpu.load(&entropy_scan::KERNEL)?,
            tile: gpu.load(&tile_entropy::KERNEL)?,
            tokens: gpu.load(&entropy_tokens::KERNEL)?,
            code: gpu.load(&entropy_code::KERNEL)?,
            gather: gpu.load(&gather_tiles::KERNEL)?,
            tables: gpu.alloc(tables.len(), Memory::Device)?,
            probs: gpu.alloc(probs.len(), Memory::Device)?,
            mvref: upload(gpu, &mvref_tables())?,
        };
        let mut batch = gpu.batch()?;
        gpu.copy(&mut batch, &staging, 0, &coder.tables, 0, tables.len())?;
        gpu.copy(
            &mut batch,
            &staging,
            tables.len(),
            &coder.probs,
            0,
            probs.len(),
        )?;
        gpu.wait(&gpu.submit(batch)?)?;
        Ok(coder)
    }

    /// Records the coding of `frame`'s tiles, and their gathering into `out`.
    ///
    /// The host writes the tile kernel's parameters into `out`'s staging memory now, so no
    /// earlier recording into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        frame: &EntropyFrame<'_, B>,
        out: &EntropyOutput<B>,
    ) -> Result<(), Error> {
        self.record_within(gpu, batch, frame, out, u32::MAX)
    }

    /// [`Self::record`], the tiles gathered only if they take at most `limit` bytes; a frame
    /// whose tiles take more is marked instead ([`EntropyOutput::over`]).
    pub fn record_within<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        frame: &EntropyFrame<'_, B>,
        out: &EntropyOutput<B>,
        limit: u32,
    ) -> Result<(), Error> {
        let tiles = frame.header.tiles;
        let count = 1usize << (tiles.log2_cols + tiles.log2_rows);
        let blocks = frame.blocks;
        if count != out.tiles
            || blocks.recon.height.div_ceil(8) != out.mi_rows
            || blocks.recon.width.div_ceil(8) != out.mi_cols
        {
            return Err(Error::OutOfBounds);
        }
        let (count, capacity) = (word(count)?, word(out.capacity)?);
        let prev = frame.prev.unwrap_or(blocks);
        let allow_hp = match frame.header.frame_type {
            FrameType::Key => None,
            FrameType::Inter(p) => Some(p.allow_high_precision_mv),
        };
        let seg = &frame.header.segmentation;
        if allow_hp.is_some() && seg.enabled && frame.prev.is_none() {
            return Err(Error::OutOfBounds);
        }
        let frame_bytes = size_of::<tile_entropy::Frame>();
        let params = tile_entropy::Frame {
            grid: blocks.grid.address(),
            mvs: blocks.mvs.address(),
            prev_grid: prev.grid.address(),
            prev_mvs: prev.mvs.address(),
            levels_y: blocks.levels[0].address(),
            levels_u: blocks.levels[1].address(),
            levels_v: blocks.levels[2].address(),
            nonzero_y: blocks.nonzero[0].address(),
            nonzero_u: blocks.nonzero[1].address(),
            nonzero_v: blocks.nonzero[2].address(),
            tables: self.tables.address(),
            probs: self.probs.address(),
            mvref: self.mvref.address(),
            segments: out.frame.address()
                + u64::try_from(frame_bytes).map_err(|_| Error::OutOfBounds)?,
            output: out.slots.address(),
            sizes: out.sizes.address(),
            statics: frame.map.map_or(0, |m| m.statics.address()),
            parts: out.parts.address(),
            history: frame.map.map_or(0, |m| m.history.address()),
            saved_q: frame.map.map_or(0, |m| m.saved_q.address()),
            last_q: frame.map.map_or(0, |m| m.last_q.address()),
            symbols: out.symbols.address(),
            counts: out.counts.address(),
            firsts: out.firsts.address(),
            jobs: out.jobs.address(),
            layout: out.layout.address(),
            stride_y: word(blocks.recon.strides()[0])?,
            mi_rows: word(blocks.recon.height.div_ceil(8))?,
            mi_cols: word(blocks.recon.width.div_ceil(8))?,
            tile_cols_log2: u32::from(tiles.log2_cols),
            tile_rows_log2: u32::from(tiles.log2_rows),
            tx_mode: (frame.tx_mode.largest() as u32).min(3),
            capacity,
            inter: u32::from(allow_hp.is_some()),
            allow_hp: u32::from(allow_hp == Some(true)),
            use_prev: u32::from(frame.prev.is_some()),
            has_map: u32::from(frame.map.is_some()),
            symbol_capacity: out.symbol_capacity,
        };
        out.staging.write(0, param_bytes(&params))?;
        out.staging
            .write(frame_bytes, param_bytes(&segments(seg)))?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, PARAMS)?;
        // Count each superblock's symbols and lay them out; code the frame serially if they do not
        // fit, otherwise write them side by side and code each tile's in order.
        let frame_at = tile_entropy::Params {
            frame: out.frame.address(),
        };
        let superblocks = word(out.mi_rows.div_ceil(8) * out.mi_cols.div_ceil(8))?;
        let modes = |write| entropy_modes::Params {
            frame: out.frame.address(),
            write,
            pad: 0,
        };
        let groups = |threads: u32| threads.div_ceil(64);
        gpu.dispatch(batch, &self.modes, [groups(superblocks), 1, 1], &modes(0))?;
        gpu.dispatch(batch, &self.scan, [1, 1, 1], &frame_at)?;
        gpu.dispatch(batch, &self.tile, [count, 1, 1], &frame_at)?;
        gpu.dispatch(batch, &self.modes, [groups(superblocks), 1, 1], &modes(1))?;
        let jobs = word(6 * out.mi_rows * out.mi_cols)?;
        gpu.dispatch(batch, &self.tokens, [groups(jobs), 1, 1], &frame_at)?;
        gpu.dispatch(batch, &self.code, [count, 1, 1], &frame_at)?;
        let gather = gather_tiles::Params {
            slots: out.slots.address(),
            sizes: out.sizes.address(),
            out: out.gathered.address()
                + u64::try_from(HEAD + HEADER_ROOM).map_err(|_| Error::OutOfBounds)?,
            length: out.gathered.address(),
            parts: out.parts.address(),
            layout: out.layout.address(),
            tiles: count,
            capacity,
            threads: GATHER_GROUPS * gather_tiles::KERNEL.group[0],
            limit,
        };
        gpu.dispatch(batch, &self.gather, [GATHER_GROUPS, 1, 1], &gather)
    }
}
