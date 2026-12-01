//! Entropy coding of key frames on the GPU. Each tile is bool-coded by a thread of its own into a
//! slot of device memory, then the tiles are gathered into host memory as the frame carries them.
//! The host writes the frame's headers ([`vp9e_core::frame::write_headers`]) and appends the
//! tiles after them.

use vp9e_core::probs::FrameContext;
use vp9e_core::tables::{mode, scan, token};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{gather_tiles, param_bytes, tile_entropy};

use crate::intra::{IntraFrameParams, IntraOutput};

/// Workgroups of the gather, 64 threads each. The host cannot size the dispatch to the coded
/// length, so this many threads share the words of any length.
const GATHER_GROUPS: u32 = 64;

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
    tile_entropy::Probs {
        coef: context.coef.map(|size| {
            size.map(|plane| plane.map(|inter| inter.map(|band| band.map(|c| widen(&c)))))
        }),
        skip: widen(&context.skip),
        pad: 0,
    }
}

/// Where one frame's tiles are coded, and gathered for the host.
#[derive(Debug)]
pub struct EntropyOutput<B> {
    /// `capacity` bytes per tile, in device memory.
    slots: B,
    /// Each tile's coded size, one word each.
    sizes: B,
    /// In host memory: the gathered length in the first word, then the tiles.
    gathered: B,
    tiles: usize,
    capacity: usize,
}

impl<B: GpuBuffer> EntropyOutput<B> {
    /// Room for frames of `tiles` tiles of at most `capacity` coded bytes each.
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, tiles: usize, capacity: usize) -> Result<Self, Error> {
        let capacity = capacity.next_multiple_of(4);
        Ok(Self {
            slots: gpu.alloc(tiles * capacity, Memory::Device)?,
            sizes: gpu.alloc(tiles * 4, Memory::Device)?,
            gathered: gpu.alloc(4 + tiles * (capacity + 4), Memory::Host)?,
            tiles,
            capacity,
        })
    }

    /// Once the work recorded into this output is done: appends the tiles to `out`, as the frame
    /// carries them after its headers, and returns their length. `None`, with nothing appended,
    /// if a tile did not fit in its slot.
    pub fn read(&self, out: &mut Vec<u8>) -> Result<Option<usize>, Error> {
        let mut length = [0; 4];
        self.gathered.read(0, &mut length)?;
        let length = u32::from_le_bytes(length);
        if length == u32::MAX {
            return Ok(None);
        }
        let length = usize::try_from(length).map_err(|_| Error::OutOfBounds)?;
        let start = out.len();
        out.resize(start + length, 0);
        self.gathered.read(4, &mut out[start..])?;
        Ok(Some(length))
    }
}

/// The entropy coding kernels, loaded, and the tables they read, in device memory.
#[derive(Debug)]
pub struct EntropyCoder<K, B> {
    tile: K,
    gather: K,
    tables: B,
    /// The default probabilities, which every key frame codes with.
    probs: B,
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
            tile: gpu.load(&tile_entropy::KERNEL)?,
            gather: gpu.load(&gather_tiles::KERNEL)?,
            tables: gpu.alloc(tables.len(), Memory::Device)?,
            probs: gpu.alloc(probs.len(), Memory::Device)?,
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

    /// Records the coding of the tiles of the key frame in `intra`, which was coded under
    /// `params`, and their gathering into `out`.
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        intra: &IntraOutput<B>,
        params: &IntraFrameParams,
        out: &EntropyOutput<B>,
    ) -> Result<(), Error> {
        let tiles = params.tiles;
        let count = 1usize << (tiles.log2_cols + tiles.log2_rows);
        if count != out.tiles {
            return Err(Error::OutOfBounds);
        }
        let (count, capacity) = (word(count)?, word(out.capacity)?);
        let tile = tile_entropy::Params {
            grid: intra.grid.address(),
            levels_y: intra.levels[0].address(),
            levels_u: intra.levels[1].address(),
            levels_v: intra.levels[2].address(),
            nonzero_y: intra.nonzero[0].address(),
            nonzero_u: intra.nonzero[1].address(),
            nonzero_v: intra.nonzero[2].address(),
            tables: self.tables.address(),
            probs: self.probs.address(),
            output: out.slots.address(),
            sizes: out.sizes.address(),
            stride_y: word(intra.recon.strides()[0])?,
            mi_rows: word(intra.recon.height.div_ceil(8))?,
            mi_cols: word(intra.recon.width.div_ceil(8))?,
            tile_cols_log2: u32::from(tiles.log2_cols),
            tile_rows_log2: u32::from(tiles.log2_rows),
            tx_mode: (params.policy.tx_mode.largest() as u32).min(3),
            capacity,
            pad: 0,
        };
        gpu.dispatch(batch, &self.tile, [count, 1, 1], &tile)?;
        let gather = gather_tiles::Params {
            slots: out.slots.address(),
            sizes: out.sizes.address(),
            out: out.gathered.address() + 4,
            length: out.gathered.address(),
            tiles: count,
            capacity,
            threads: GATHER_GROUPS * gather_tiles::KERNEL.group[0],
            pad: 0,
        };
        gpu.dispatch(batch, &self.gather, [GATHER_GROUPS, 1, 1], &gather)
    }
}
