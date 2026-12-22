//! Entropy coding of frames on the GPU. Each superblock's bool symbols are counted and placed in
//! tile order; superblocks write their partition and mode info symbols, and transform blocks their
//! tokens, side by side. The tiles' symbols are then bool-coded side by side too: each chunk of a
//! tile's symbols is run from every range the coder can be in, the runs are followed from each
//! tile's start, and each chunk adds its symbols' contributions into the tile's bytes, which take
//! their carries last. The tiles are gathered into host memory as the frame carries them. A frame
//! whose symbols, or coded bytes, do not fit in [`EntropyOutput`]'s room for them is not coded, and
//! is marked as one over its limit is, its size estimated from its symbols
//! ([`EntropyOutput::over`]): one thread coding a tile that large holds the GPU for a tenth of a
//! second or more in a dispatch, which the desktop waits for and the system's watchdog can end.
//!
//! The symbols coded with a probability the compressed header can update carry its slot
//! ([`vp9e_core::probs::slot`]) rather than the probability. They are counted per slot, the
//! frame's probabilities chosen from the counts ([`vp9e_core::updates`]), and the bool coder looks
//! each slot up as it reads the symbols. The GPU writes the compressed header, where it ends at
//! the tiles; the host writes the uncompressed header before it once the frame is done
//! ([`EntropyOutput::frame`]).

use vp9e_core::compressed::TxMode;
use vp9e_core::cost::PROB_COST;
use vp9e_core::header::{FrameHeader, FrameType, Profile, SegmentFeatures, Segmentation};
use vp9e_core::probs::{FrameContext, Table, slot};
use vp9e_core::tables::{mode, scan, token};
use vp9e_core::updates::{MAP_TABLE, UPDATE_BITS};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory, Vendor};
use vp9e_kernels::{
    entropy, entropy_choose, entropy_contribute, entropy_count, entropy_group, entropy_header,
    entropy_modes, entropy_output, entropy_scan, entropy_spec, entropy_tokens, entropy_walk,
    gather_tiles, param_bytes,
};

use crate::frame::FrameOutput;
use crate::inter::{mvref_tables, upload};
use crate::statics::StaticMap;

/// What the kernels read of the frame: its parameters, then its segmentation.
const PARAMS: usize = size_of::<entropy::Frame>() + size_of::<entropy::Segments>();

/// Workgroups of the gather, 64 threads each. The host cannot size the dispatch to the coded
/// length, so this many threads share the words of any length.
const GATHER_GROUPS: u32 = 64;

/// The bool symbols a frame of [`EntropyOutput::new`] has room for: 4.5 per sample of its luma
/// plane, and 2^20 at least. At quantizer index 40, the finest a bitrate chooses by default, key
/// frames of eight 1080p desktops and games took up to 4.2 a sample; noise takes over 20 at the
/// finest indices.
pub fn symbol_room(width: usize, height: usize) -> usize {
    (width * height * 9 / 2).max(1 << 20)
}

/// The size of a frame that fills [`symbol_room`], in bytes, at the 0.8 bits a symbol that such
/// frames take (entropy_output's SYMBOL_FIFTHS).
pub fn byte_room(width: usize, height: usize) -> usize {
    symbol_room(width, height) / 10
}

/// Symbol words per chunk of the bool coder, which runs each chunk from every range the coder can
/// be in, a thread per range, the chunk's words a thread each: 128 at most.
pub const CHUNK_WORDS: usize = 128;

/// Chunks per group of the bool coder: a chunk's start takes up to this many runs from its
/// group's, and a tile's walk a run per group.
pub const GROUP_CHUNKS: usize = 32;

/// The most workgroups of the bool coder's kernels that take their work in turns, as only the
/// device knows how much there is.
const STRIDE_GROUPS: usize = 1024;

/// Words of the bool coder's layout per tile, and of the frame's layout (lib/coder's TILE_WORDS
/// and LAYOUT_ words).
const TILE_WORDS: usize = 10;
const LAYOUT_WORDS: usize = 7;

/// Symbol words entropy_count's workgroups take at a time (its CHUNK_WORDS), and the most of its
/// workgroups, which take the frame's in turns.
const COUNT_WORDS: usize = 4096;
const COUNT_GROUPS: usize = 64;

/// entropy_choose's workgroups: one per coefficient transform size, one for the rest.
const CHOOSE_GROUPS: u32 = 5;

const _: () = assert!(slot::COUNT == entropy_choose::SLOTS);

/// The room an [`EntropyOutput`] has: a frame with more bool symbols, or whose tiles code to more
/// bytes, is not coded.
#[derive(Debug, Clone, Copy)]
pub struct SymbolRoom {
    pub symbols: usize,
    pub bytes: usize,
    /// The bool coder's chunks, in symbol words, 1 to 128, and its groups, in chunks.
    pub chunk_words: usize,
    pub group_chunks: usize,
}

impl SymbolRoom {
    /// Room for `symbols` bool symbols and a coded byte per six of them, two thirds more than
    /// the 0.8 bits a symbol that large frames take, in chunks of [`CHUNK_WORDS`] and groups of
    /// [`GROUP_CHUNKS`].
    pub fn new(symbols: usize) -> Self {
        Self {
            symbols,
            bytes: symbols / 6,
            chunk_words: CHUNK_WORDS,
            group_chunks: GROUP_CHUNKS,
        }
    }
}

fn word(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::OutOfBounds)
}

fn widen<T: Copy + Into<u32>, const N: usize>(table: &[T; N]) -> [u32; N] {
    table.map(Into::into)
}

/// VP9's static tables, as the kernels read them.
fn tables() -> Box<entropy::Tables> {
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
    Box::new(entropy::Tables {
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
        uv_mode: FrameContext::DEFAULT.uv_mode.map(|row| widen(&row)),
    })
}

/// libvpx's tables the update choice and the compressed header read.
fn update_tables() -> entropy_choose::UpdateTables {
    entropy_choose::UpdateTables {
        prob_cost: PROB_COST.map(u32::from),
        update_bits: UPDATE_BITS.map(u32::from),
        map_table: MAP_TABLE.map(u32::from),
        pad: 0,
    }
}

/// The probabilities every frame starts from, a word per slot.
fn default_probs() -> Vec<u8> {
    Table::new(&FrameContext::DEFAULT)
        .0
        .iter()
        .flat_map(|&p| u32::from(p).to_le_bytes())
        .collect()
}

/// The frame's segmentation, as the kernels read it; with `map_prob`, the tree's probability 1
/// from the static map's refresh word rather than `seg`'s.
fn segments(seg: &Segmentation, map_prob: bool) -> entropy::Segments {
    let features = seg
        .data
        .filter(|_| seg.enabled)
        .map_or([SegmentFeatures::default(); 8], |d| d.features);
    let temporal = seg.map.and_then(|m| m.temporal);
    entropy::Segments {
        enabled: u32::from(seg.enabled),
        update_map: u32::from(seg.map.is_some()),
        temporal: u32::from(temporal.is_some()),
        map_prob: u32::from(map_prob),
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
/// An inter frame whose segmentation says so predicts its blocks' segment ids from `prev`'s cells,
/// which must hold the decoder's segment map: they do when every frame with segmentation updates
/// the map and, once one has, every later frame up to the next key frame has segmentation.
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

/// Room for a frame's headers in [`EntropyOutput`]'s host memory, before its tiles: a
/// compressed header that updates every probability of a key frame takes about 3.4 KB, and the
/// uncompressed header a few dozen bytes.
pub const HEADER_ROOM: usize = 4096;

/// The bytes before the headers' room in [`EntropyOutput`]'s host memory: the gathered length,
/// the bits of the frame's changed superblocks and of its refined ones, and the compressed
/// header's length, a word each; then padding.
const HEAD: usize = 32;
const COMPRESSED_LENGTH: usize = 12;

/// Where one frame's tiles are coded, and gathered for the host.
#[derive(Debug)]
pub struct EntropyOutput<B> {
    /// The frame's bool symbols, two a word; per superblock, two words of counts and two of
    /// firsts; three words per transform block, its jobs; and [`LAYOUT_WORDS`] of layout (see
    /// [`entropy::Frame`]).
    symbols: B,
    counts: B,
    firsts: B,
    jobs: B,
    layout: B,
    /// The bool coder's: per tile, [`TILE_WORDS`] of layout; per chunk and per group, 128 words of
    /// spec; per group, two of start; per superblock, the position of its first symbol; and the
    /// digits, a word per coded byte, 0 between frames.
    tile_layout: B,
    spec: B,
    group_spec: B,
    group_starts: B,
    sb_starts: B,
    digits: B,
    /// The frame's counts, per slot the symbols coded 0 and those coded 1, zero between frames;
    /// its probabilities, a word per slot; [`HEADER_ROOM`] bytes for its compressed header; and
    /// the header's symbols, as entropy_header stages them for entropy_contribute to code.
    slot_counts: B,
    probs: B,
    scratch: B,
    header_units: B,
    /// The frame's 8x8 cells, rows and columns.
    mi_rows: usize,
    mi_cols: usize,
    /// `capacity` bytes per tile, in device memory.
    slots: B,
    /// Each tile's coded size, one word each.
    sizes: B,
    /// Each tile's bits of changed superblocks and of refined ones, two words each.
    parts: B,
    /// In host memory: [`HEAD`] bytes, then [`HEADER_ROOM`] bytes that end with the frame's
    /// headers, the compressed header the GPU writes and the uncompressed header the host writes
    /// before it, then the tiles.
    gathered: B,
    /// The kernels' frame parameters, and where the host writes them first.
    frame: B,
    staging: B,
    tiles: usize,
    capacity: usize,
    symbol_capacity: u32,
    chunk_words: u32,
    group_chunks: u32,
    digit_capacity: u32,
    /// The most chunks and groups a frame whose symbols fit has.
    chunks: usize,
    groups: usize,
}

impl<B: GpuBuffer> EntropyOutput<B> {
    /// Room for `width` by `height` frames of `tiles` tiles of at most `capacity` coded bytes each,
    /// and for [`symbol_room`]'s bool symbols.
    pub fn new<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        tiles: usize,
        capacity: usize,
    ) -> Result<Self, Error> {
        let room = SymbolRoom::new(symbol_room(width, height));
        Self::with_room(gpu, width, height, tiles, capacity, room)
    }

    /// [`Self::new`] with room for `room`'s symbols and bytes.
    pub fn with_room<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        tiles: usize,
        capacity: usize,
        room: SymbolRoom,
    ) -> Result<Self, Error> {
        if !(1..=CHUNK_WORDS).contains(&room.chunk_words) || room.group_chunks == 0 {
            return Err(Error::OutOfBounds);
        }
        let capacity = capacity.next_multiple_of(4);
        // Whole words of two symbols.
        let symbols = room.symbols.next_multiple_of(2);
        let words = symbols / 2;
        let (mi_rows, mi_cols) = (height.div_ceil(8), width.div_ceil(8));
        let superblocks = mi_rows.div_ceil(8) * mi_cols.div_ceil(8);
        // At most a transform block per 4x4 unit of every plane.
        let jobs = 6 * mi_rows * mi_cols;
        // A tile's last chunk and group may be partial.
        let chunks = words.div_ceil(room.chunk_words) + tiles;
        let groups = chunks.div_ceil(room.group_chunks) + tiles;
        // A digit per coded byte, and two after each tile's last byte.
        let digits = room.bytes + 2 * tiles;
        let out = Self {
            // Room for one at least: an empty buffer has no address.
            symbols: gpu.alloc(2 * symbols.max(1), Memory::Device)?,
            counts: gpu.alloc(8 * superblocks, Memory::Device)?,
            firsts: gpu.alloc(8 * superblocks, Memory::Device)?,
            jobs: gpu.alloc(12 * jobs, Memory::Device)?,
            layout: gpu.alloc(4 * LAYOUT_WORDS, Memory::Device)?,
            tile_layout: gpu.alloc(4 * TILE_WORDS * tiles, Memory::Device)?,
            spec: gpu.alloc(4 * 128 * chunks, Memory::Device)?,
            group_spec: gpu.alloc(4 * 128 * groups, Memory::Device)?,
            group_starts: gpu.alloc(8 * groups, Memory::Device)?,
            sb_starts: gpu.alloc(4 * superblocks, Memory::Device)?,
            digits: gpu.alloc(4 * digits, Memory::Device)?,
            slot_counts: gpu.alloc(8 * slot::COUNT, Memory::Device)?,
            probs: gpu.alloc(4 * slot::COUNT, Memory::Device)?,
            scratch: gpu.alloc(HEADER_ROOM, Memory::Device)?,
            header_units: gpu.alloc(4 * entropy_header::UNIT_WORDS, Memory::Device)?,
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
            symbol_capacity: word(symbols)?,
            chunk_words: word(room.chunk_words)?,
            group_chunks: word(room.group_chunks)?,
            digit_capacity: word(digits)?,
            chunks,
            groups,
        };
        // The gather clears the digits each frame uses, entropy_choose the counts.
        let mut batch = gpu.batch()?;
        gpu.fill(&mut batch, &out.digits, 0, out.digits.size(), 0)?;
        gpu.fill(&mut batch, &out.slot_counts, 0, out.slot_counts.size(), 0)?;
        gpu.wait(&gpu.submit(batch)?)?;
        Ok(out)
    }

    /// Once the work recorded into this output is done: appends the compressed header and the
    /// tiles to `out`, as the frame carries them after its uncompressed header, and returns their
    /// length. `None`, with nothing appended, if the frame was not gathered ([`Self::over`]).
    pub fn read(&self, out: &mut Vec<u8>) -> Result<Option<usize>, Error> {
        let Some(length) = self.tiles_length()? else {
            return Ok(None);
        };
        let compressed = self.compressed_length()?;
        let at = HEADER_ROOM
            .checked_sub(compressed)
            .ok_or(Error::OutOfBounds)?;
        let start = out.len();
        out.resize(start + compressed + length, 0);
        self.gathered.read(HEAD + at, &mut out[start..])?;
        Ok(Some(compressed + length))
    }

    /// Once the work recorded into this output is done: the length of the frame's compressed
    /// header, which its uncompressed header carries.
    pub fn compressed_length(&self) -> Result<usize, Error> {
        let mut word = [0; 4];
        self.gathered.read(COMPRESSED_LENGTH, &mut word)?;
        usize::try_from(u32::from_le_bytes(word)).map_err(|_| Error::OutOfBounds)
    }

    /// Once the work recorded into this output is done: writes the frame's uncompressed header,
    /// `uncompressed`, where it ends at the compressed header, and returns the whole frame in
    /// place, its headers and its tiles. `None` if it was not gathered ([`Self::over`]).
    ///
    /// # Safety
    ///
    /// No work recorded into this output may be in flight, or recorded, while the slice lives.
    pub unsafe fn frame(&self, uncompressed: &[u8]) -> Result<Option<&[u8]>, Error> {
        let Some(length) = self.tiles_length()? else {
            return Ok(None);
        };
        let headers = uncompressed.len() + self.compressed_length()?;
        let at = HEADER_ROOM.checked_sub(headers).ok_or(Error::OutOfBounds)?;
        self.gathered.write(HEAD + at, uncompressed)?;
        // SAFETY: nothing writes this output while the slice lives (the caller's contract).
        unsafe { self.gathered.host_bytes(HEAD + at, headers + length) }.map(Some)
    }

    /// Once the work recorded into this output is done: `None` if the frame's tiles were
    /// gathered, otherwise their length: at least that, the frame being over its limit or a tile
    /// over its slot, or about that, estimated from its symbols, there being no room to code it.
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
    /// superblocks and of its refined ones, gathered or not (D47), estimated where there was no
    /// room to code it.
    pub fn parts(&self) -> Result<[u32; 2], Error> {
        let mut words = [0; 8];
        self.gathered.read(4, &mut words)?;
        let [a, b, c, d, e, f, g, h] = words;
        Ok([
            u32::from_le_bytes([a, b, c, d]),
            u32::from_le_bytes([e, f, g, h]),
        ])
    }

    /// The tiles' slots in device memory, `capacity` bytes each. Bytes past a tile's size are
    /// never read, so tests fill the slots to show a byte the coder should have written.
    pub fn slots(&self) -> &B {
        &self.slots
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

/// The entropy coding kernels, loaded, for frames of one bit depth, and the tables they read, in
/// device memory.
#[derive(Debug)]
pub struct EntropyCoder<K, B> {
    profile: Profile,
    modes: K,
    scan: K,
    tokens: K,
    count: K,
    choose: K,
    header: K,
    /// entropy_spec in the device's layout, and the chunks its workgroups take at a time.
    spec: K,
    spec_chunks: u32,
    group: K,
    walk: K,
    contribute: K,
    output: K,
    gather: K,
    tables: B,
    /// The probabilities every frame starts from, a word per slot: key frames reset them, and no
    /// frame refreshes them; and libvpx's tables for choosing their updates.
    defaults: B,
    updates: B,
    mvref: B,
}

impl<K, B: GpuBuffer> EntropyCoder<K, B> {
    /// Loads the kernels for frames of `profile` and uploads their tables, waiting for the upload.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(gpu: &G, profile: Profile) -> Result<Self, Error> {
        let tables = tables();
        let defaults = default_probs();
        let tables = param_bytes(&*tables);
        let staging = gpu.alloc(tables.len() + defaults.len(), Memory::Host)?;
        staging.write(0, tables)?;
        staging.write(tables.len(), &defaults)?;
        // AMD's GPUs keep more of the spec pass's runs stepping with four chunks a workgroup;
        // Intel's compiler runs that layout 8 lanes wide, and NVIDIA's Vulkan driver slower too.
        let (spec, spec_chunks) = match gpu.vendor() {
            Vendor::Amd => (&entropy_spec::KERNEL4, entropy_spec::KERNEL4_CHUNKS),
            _ => (&entropy_spec::KERNEL, entropy_spec::KERNEL_CHUNKS),
        };
        let tokens = match profile {
            Profile::Zero => &entropy_tokens::KERNEL,
            Profile::Two => &entropy_tokens::KERNEL_10,
        };
        let coder = Self {
            profile,
            modes: gpu.load(&entropy_modes::KERNEL)?,
            scan: gpu.load(&entropy_scan::KERNEL)?,
            tokens: gpu.load(tokens)?,
            count: gpu.load(&entropy_count::KERNEL)?,
            choose: gpu.load(&entropy_choose::KERNEL)?,
            header: gpu.load(&entropy_header::KERNEL)?,
            spec: gpu.load(spec)?,
            spec_chunks,
            group: gpu.load(&entropy_group::KERNEL)?,
            walk: gpu.load(&entropy_walk::KERNEL)?,
            contribute: gpu.load(&entropy_contribute::KERNEL)?,
            output: gpu.load(&entropy_output::KERNEL)?,
            gather: gpu.load(&gather_tiles::KERNEL)?,
            tables: gpu.alloc(tables.len(), Memory::Device)?,
            defaults: gpu.alloc(defaults.len(), Memory::Device)?,
            updates: upload(gpu, &update_tables())?,
            mvref: upload(gpu, &mvref_tables())?,
        };
        let mut batch = gpu.batch()?;
        gpu.copy(&mut batch, &staging, 0, &coder.tables, 0, tables.len())?;
        gpu.copy(
            &mut batch,
            &staging,
            tables.len(),
            &coder.defaults,
            0,
            defaults.len(),
        )?;
        gpu.wait(&gpu.submit(batch)?)?;
        Ok(coder)
    }

    /// Records the coding of `frame`'s tiles, and their gathering into `out`.
    ///
    /// The host writes the frame's parameters into `out`'s staging memory now, so no earlier
    /// recording into the same `out` may still be in flight.
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        frame: &EntropyFrame<'_, B>,
        out: &EntropyOutput<B>,
    ) -> Result<(), Error> {
        self.record_within(gpu, batch, frame, out, u32::MAX)
    }

    /// [`Self::record`], the tiles gathered only if they and the compressed header take at most
    /// `limit` bytes; a frame whose take more is marked instead ([`EntropyOutput::over`]).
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
        if frame.header.profile != self.profile
            || count != out.tiles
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
        let predicted = seg.map.is_some_and(|map| map.temporal.is_some());
        if allow_hp.is_some() && predicted && frame.prev.is_none() {
            return Err(Error::OutOfBounds);
        }
        // An inter frame with a static map codes its segment ids with the tree probability its
        // quantizer choice wrote into the map (D137), which the host writes into the header once
        // the frame is done.
        let map_prob = frame
            .map
            .filter(|_| allow_hp.is_some() && seg.enabled && seg.map.is_some());
        let frame_bytes = size_of::<entropy::Frame>();
        let params = entropy::Frame {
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
            probs: out.probs.address(),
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
            tile_layout: out.tile_layout.address(),
            spec: out.spec.address(),
            group_spec: out.group_spec.address(),
            group_starts: out.group_starts.address(),
            sb_starts: out.sb_starts.address(),
            digits: out.digits.address(),
            stride_y: word(blocks.recon.strides()[0])?,
            mi_rows: word(blocks.recon.height.div_ceil(8))?,
            mi_cols: word(blocks.recon.width.div_ceil(8))?,
            tile_cols_log2: u32::from(tiles.log2_cols),
            tile_rows_log2: u32::from(tiles.log2_rows),
            tx_mode: frame.tx_mode as u32,
            capacity,
            inter: u32::from(allow_hp.is_some()),
            allow_hp: u32::from(allow_hp == Some(true)),
            use_prev: u32::from(frame.prev.is_some()),
            has_map: u32::from(frame.map.is_some()),
            symbol_capacity: out.symbol_capacity,
            chunk_words: out.chunk_words,
            group_chunks: out.group_chunks,
            digit_capacity: out.digit_capacity,
            chunk_capacity: word(out.chunks)?,
            group_capacity: word(out.groups)?,
            pad: 0,
            refresh: map_prob.map_or(0, |m| m.refresh.address()),
        };
        out.staging.write(0, param_bytes(&params))?;
        out.staging
            .write(frame_bytes, param_bytes(&segments(seg, map_prob.is_some())))?;
        gpu.copy(batch, &out.staging, 0, &out.frame, 0, PARAMS)?;
        // Count each superblock's symbols and lay them out, write them side by side, and bool-code
        // them side by side. Past the layout, the passes leave a frame whose symbols, or coded
        // bytes, do not fit, but for its superblocks' bits.
        let frame_at = entropy::Params {
            frame: out.frame.address(),
        };
        let superblocks = word(out.mi_rows.div_ceil(8) * out.mi_cols.div_ceil(8))?;
        let modes = |write| entropy_modes::Params {
            frame: out.frame.address(),
            write,
            pad: 0,
        };
        let groups = |threads: u32| threads.div_ceil(64);
        gpu.dispatch(batch, &self.modes, [superblocks, 1, 1], &modes(0))?;
        gpu.dispatch(batch, &self.scan, [1, 1, 1], &frame_at)?;
        gpu.dispatch(batch, &self.modes, [superblocks, 1, 1], &modes(1))?;
        let jobs = word(6 * out.mi_rows * out.mi_cols)?;
        gpu.dispatch(batch, &self.tokens, [groups(jobs), 1, 1], &frame_at)?;
        // Count the symbols per slot, choose the frame's probabilities from the counts, and stage
        // its compressed header's symbols, which CONTRIBUTE's last workgroup codes.
        let count_groups = word(
            (out.symbol_capacity as usize / 2)
                .div_ceil(COUNT_WORDS)
                .clamp(1, COUNT_GROUPS),
        )?;
        let counts = entropy_count::Params {
            frame: out.frame.address(),
            counts: out.slot_counts.address(),
            groups: count_groups,
            pad: 0,
        };
        gpu.dispatch(batch, &self.count, [count_groups, 1, 1], &counts)?;
        let choose = entropy_choose::Params {
            frame: out.frame.address(),
            counts: out.slot_counts.address(),
            defaults: self.defaults.address(),
            tables: self.updates.address(),
        };
        gpu.dispatch(batch, &self.choose, [CHOOSE_GROUPS, 1, 1], &choose)?;
        let compound_allowed = match frame.header.frame_type {
            FrameType::Key => false,
            FrameType::Inter(p) => p.refs.iter().any(|r| r.sign_bias != p.refs[0].sign_bias),
        };
        let at = |offset: usize| {
            u64::try_from(offset)
                .map(|offset| out.gathered.address() + offset)
                .map_err(|_| Error::OutOfBounds)
        };
        let header = entropy_header::Params {
            frame: out.frame.address(),
            defaults: self.defaults.address(),
            tables: self.updates.address(),
            units: out.header_units.address(),
        };
        gpu.dispatch(batch, &self.header, [1, 1, 1], &header)?;
        // Workgroups that take `work` items in turns, `per` items to a group at once.
        let turns = |work: usize, per: u32| word(work.div_ceil(per as usize).min(STRIDE_GROUPS));
        let stride = |stride| entropy_spec::Params {
            frame: out.frame.address(),
            stride,
            pad: 0,
        };
        let spec = turns(out.chunks, self.spec_chunks)?;
        gpu.dispatch(batch, &self.spec, [spec, 1, 1], &stride(spec))?;
        let group = turns(out.groups, 1)?;
        gpu.dispatch(batch, &self.group, [group, 1, 1], &stride(group))?;
        gpu.dispatch(batch, &self.walk, [1, 1, 1], &frame_at)?;
        // One more workgroup, the last, codes the compressed header beside the contributions: its
        // coding is one thread's, and the tiles' need not wait on it.
        let threads = entropy_contribute::KERNEL.group[0];
        let contribute = turns(out.chunks, threads)?;
        let contribute_params = entropy_contribute::Params {
            frame: out.frame.address(),
            threads: contribute * threads,
            header_group: contribute,
            scratch: out.scratch.address(),
            out: at(HEAD)?,
            length: at(COMPRESSED_LENGTH)?,
            units: out.header_units.address(),
            scratch_bytes: word(HEADER_ROOM)?,
            room: word(HEADER_ROOM)?,
            lossless: u32::from(frame.header.quantization.lossless()),
            compound_allowed: u32::from(compound_allowed),
        };
        gpu.dispatch(
            batch,
            &self.contribute,
            [contribute + 1, 1, 1],
            &contribute_params,
        )?;
        // A word of output per four digits, and one more per tile; and a thread per superblock.
        let threads = entropy_output::KERNEL.group[0];
        let words = (out.digit_capacity as usize / 4 + out.tiles).max(superblocks as usize);
        let output = turns(words, threads)?;
        gpu.dispatch(
            batch,
            &self.output,
            [output, 1, 1],
            &stride(output * threads),
        )?;
        let gather = gather_tiles::Params {
            slots: out.slots.address(),
            sizes: out.sizes.address(),
            out: out.gathered.address()
                + u64::try_from(HEAD + HEADER_ROOM).map_err(|_| Error::OutOfBounds)?,
            length: out.gathered.address(),
            parts: out.parts.address(),
            layout: out.layout.address(),
            digits: out.digits.address(),
            tiles: count,
            capacity,
            threads: GATHER_GROUPS * gather_tiles::KERNEL.group[0],
            limit,
        };
        gpu.dispatch(batch, &self.gather, [GATHER_GROUPS, 1, 1], &gather)
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use vp9e_core::compressed::{CompressedHeader, InterCompressed, ReferenceMode};
    use vp9e_core::updates::{Counts, choose};
    use vp9e_gpu::cuda::CudaDevice;
    use vp9e_gpu::vulkan::VulkanInstance;
    use vp9e_ref::streams::Rng;

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn cuda_choices_from_large_counts_are_the_cpu_choices() {
        choices_from_large_counts_are_the_cpu_choices(&CudaDevice::open(0).unwrap());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn vulkan_choices_from_large_counts_are_the_cpu_choices() {
        let instance = VulkanInstance::new().unwrap();
        for device in instance.physical_devices().unwrap() {
            choices_from_large_counts_are_the_cpu_choices(&instance.open(device).unwrap());
        }
    }

    /// entropy_choose alone, from counts the frames the other tests code do not reach: up to 2^24
    /// symbols a side per slot, so that a decision's counts are shifted down before they are
    /// costed, as a dense frame's are. The frame's table is the CPU's choice, on a key frame and on
    /// inter frames with and without high-precision vectors, and the counts are cleared.
    fn choices_from_large_counts_are_the_cpu_choices<G: Gpu>(gpu: &G) {
        let coder = EntropyCoder::new(gpu, Profile::Zero).unwrap();
        let mut rng = Rng::new(0x0063_686f_6f73_6531);
        let words = 4 * slot::COUNT;
        let frame_bytes = size_of::<entropy::Frame>();
        let probs = gpu.alloc(words, Memory::Device).unwrap();
        let counts = gpu.alloc(2 * words, Memory::Device).unwrap();
        let frame = gpu.alloc(frame_bytes, Memory::Device).unwrap();
        let staging = gpu.alloc(3 * words + frame_bytes, Memory::Host).unwrap();
        for (tx_mode, inter) in [
            (TxMode::Allow32x32, None),
            (TxMode::Allow8x8, Some(true)),
            (TxMode::Allow16x16, Some(false)),
        ] {
            let mut sampled = Counts::ZERO;
            for n in &mut sampled.0 {
                let bits = rng.below(25);
                *n = [0; 2].map(|_| u32::try_from(rng.below(1 << bits)).unwrap());
            }
            let header = CompressedHeader {
                tx_mode,
                lossless: false,
                inter: inter.map(|allow_high_precision_mv| InterCompressed {
                    switchable_interp: false,
                    compound_allowed: false,
                    reference_mode: ReferenceMode::Single,
                    allow_high_precision_mv,
                }),
            };
            let params = entropy::Frame {
                tables: coder.tables.address(),
                probs: probs.address(),
                tx_mode: tx_mode.largest() as u32,
                inter: u32::from(inter.is_some()),
                allow_hp: u32::from(inter == Some(true)),
                ..Default::default()
            };
            // Staged: the counts, then the frame's parameters after room for the table read back.
            let bytes: Vec<u8> = sampled
                .0
                .iter()
                .flatten()
                .flat_map(|n| n.to_le_bytes())
                .collect();
            staging.write(0, &bytes).unwrap();
            staging.write(3 * words, param_bytes(&params)).unwrap();
            let mut batch = gpu.batch().unwrap();
            gpu.copy(&mut batch, &staging, 0, &counts, 0, bytes.len())
                .unwrap();
            gpu.copy(&mut batch, &staging, 3 * words, &frame, 0, frame_bytes)
                .unwrap();
            let choice = entropy_choose::Params {
                frame: frame.address(),
                counts: counts.address(),
                defaults: coder.defaults.address(),
                tables: coder.updates.address(),
            };
            gpu.dispatch(&mut batch, &coder.choose, [CHOOSE_GROUPS, 1, 1], &choice)
                .unwrap();
            gpu.copy(&mut batch, &probs, 0, &staging, 0, words).unwrap();
            gpu.copy(&mut batch, &counts, 0, &staging, words, 2 * words)
                .unwrap();
            gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
            let mut out = vec![0; 3 * words];
            staging.read(0, &mut out).unwrap();
            let expected = Table::new(&choose(&FrameContext::DEFAULT, &sampled, &header));
            let table = out[..words]
                .chunks(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()));
            for (s, (want, got)) in expected.0.iter().zip(table).enumerate() {
                assert_eq!(
                    u32::from(*want),
                    got,
                    "{} {tx_mode:?}: slot {s}",
                    gpu.name()
                );
            }
            assert!(
                out[words..].iter().all(|&b| b == 0),
                "the counts are cleared"
            );
        }
    }
}
