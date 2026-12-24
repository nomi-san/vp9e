//! The source picture on the GPU, and its conversion from the input formats.

use vp9e_core::header::Profile;
use vp9e_core::tables::pq::{PQ_LIGHTS, PQ_SIGNALS};
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{
    Kernel, convert_bgra, convert_hdr, convert_nv12, convert_p010, hdr, scale_down, scale_hdr,
};

use crate::inter::upload;

/// The encoder's source picture on the GPU: planar 4:2:0, each plane padded to 64 luma samples by
/// repeating its last visible column and row. Plane `p` holds `strides()[p]` samples per row, a
/// byte each at 8 bits, a 16-bit word at 10.
#[derive(Debug)]
pub struct GpuPicture<B> {
    pub planes: [B; 3],
    /// The visible size in luma samples.
    pub width: usize,
    pub height: usize,
    /// The bitstream profile of its samples' bit depth.
    pub profile: Profile,
}

/// The bytes of a sample in a picture of `profile`.
pub(crate) fn sample_bytes(profile: Profile) -> usize {
    match profile {
        Profile::Zero => 1,
        Profile::Two => 2,
    }
}

impl<B: GpuBuffer> GpuPicture<B> {
    /// Allocates the planes of a `width` by `height` picture of `profile` in device memory.
    pub fn new<G: Gpu<Buffer = B>>(
        gpu: &G,
        width: usize,
        height: usize,
        profile: Profile,
    ) -> Result<Self, Error> {
        let (w, h) = (width.next_multiple_of(64), height.next_multiple_of(64));
        let luma = w * h * sample_bytes(profile);
        Ok(Self {
            planes: [
                gpu.alloc(luma, Memory::Device)?,
                gpu.alloc(luma / 4, Memory::Device)?,
                gpu.alloc(luma / 4, Memory::Device)?,
            ],
            width,
            height,
            profile,
        })
    }

    /// The samples of plane `p`, padding included.
    pub(crate) fn samples(&self, p: usize) -> usize {
        self.planes[p].size() / sample_bytes(self.profile)
    }

    /// 32-bit words per row of each plane.
    fn word_strides(&self) -> [usize; 3] {
        self.strides().map(|s| s * sample_bytes(self.profile) / 4)
    }

    /// Samples per row of each plane.
    pub fn strides(&self) -> [usize; 3] {
        let w = self.width.next_multiple_of(64);
        [w, w / 2, w / 2]
    }

    /// Luma rows of the padded picture.
    fn rows(&self) -> usize {
        self.height.next_multiple_of(64)
    }

    /// The workgroups of a conversion kernel, each of 64x16 luma samples.
    fn groups(&self) -> [u32; 3] {
        let threads = [self.strides()[0] / 8, self.rows() / 2];
        let [x, y] = threads.map(|t| u32::try_from(t.div_ceil(8)).unwrap_or(u32::MAX));
        [x, y, 1]
    }
}

/// Where an NV12 or P010 picture's planes lie in its buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nv12Layout {
    pub luma_offset: usize,
    /// Bytes per luma row, a multiple of 4.
    pub luma_pitch: usize,
    pub uv_offset: usize,
    /// Bytes per row of interleaved U and V, a multiple of 4.
    pub uv_pitch: usize,
}

/// The NV12 layout of a picture packed: rows padded to whole words, chroma after luma.
pub fn nv12_layout(width: usize, height: usize) -> Nv12Layout {
    let luma_pitch = width.next_multiple_of(4);
    Nv12Layout {
        luma_offset: 0,
        luma_pitch,
        uv_offset: luma_pitch * height,
        uv_pitch: (2 * width.div_ceil(2)).next_multiple_of(4),
    }
}

/// The P010 layout of a picture packed likewise: that of NV12 rows of twice as many samples.
pub fn p010_layout(width: usize, height: usize) -> Nv12Layout {
    nv12_layout(2 * width, height)
}

/// The bytes of a picture packed in any format frames of `profile` are converted from: BGRA8 rows
/// of 4 bytes a pixel, or NV12 as [`nv12_layout`] lays it out; at 10 bits P010, as [`p010_layout`]
/// does.
pub fn packed_bytes(width: usize, height: usize, profile: Profile) -> usize {
    let bytes = |layout: Nv12Layout| layout.uv_offset + layout.uv_pitch * height.div_ceil(2);
    match profile {
        Profile::Zero => (4 * width * height).max(bytes(nv12_layout(width, height))),
        Profile::Two => bytes(p010_layout(width, height)),
    }
}

/// The conversion kernels, loaded, for pictures of one size.
#[derive(Debug)]
pub struct Converter<K, B> {
    bgra: K,
    nv12: K,
    scale: K,
    /// The pictures' size.
    input: (usize, usize),
    /// Where a picture larger than the frame is scaled down to the frame size before it is
    /// converted, packed. Frames convert one after another, so one serves every frame in flight.
    scaled: Option<B>,
    /// Where a picture in host memory is copied before it is scaled down, if that is faster.
    copied: Option<B>,
}

/// A plane in a buffer: `size` samples, rows `pitch` bytes apart from `offset`.
struct Plane<'a, B> {
    buffer: &'a B,
    offset: usize,
    pitch: usize,
    size: (usize, usize),
}

impl<'a, B> Plane<'a, B> {
    fn new(buffer: &'a B, offset: usize, pitch: usize, size: (usize, usize)) -> Self {
        Self {
            buffer,
            offset,
            pitch,
            size,
        }
    }
}

fn word(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::OutOfBounds)
}

/// The kernel for pictures of `profile`, of its 8-bit build and its 10-bit one.
pub(crate) fn kernel_of(profile: Profile, eight: Kernel, ten: Kernel) -> Kernel {
    match profile {
        Profile::Zero => eight,
        Profile::Two => ten,
    }
}

/// Checks that `picture` is one of `profile`, whose kernels would write past a picture of another.
pub(crate) fn check_profile<B>(picture: &GpuPicture<B>, profile: Profile) -> Result<(), Error> {
    if picture.profile == profile {
        Ok(())
    } else {
        Err(Error::OutOfBounds)
    }
}

/// Checks that rows of `pitch` bytes, `bytes_per_row` used, fit `rows` times in `buffer` from
/// `offset`, and gives where the last of them ends.
fn check_plane<B: GpuBuffer>(
    buffer: &B,
    offset: usize,
    pitch: usize,
    rows: usize,
    bytes_per_row: usize,
) -> Result<usize, Error> {
    if !offset.is_multiple_of(4) || !pitch.is_multiple_of(4) {
        return Err(Error::Unaligned);
    }
    pitch
        .checked_mul(rows - 1)
        .and_then(|v| v.checked_add(bytes_per_row))
        .and_then(|v| v.checked_add(offset))
        .filter(|&end| pitch >= bytes_per_row && end <= buffer.size())
        .ok_or(Error::OutOfBounds)
}

/// Where to scale a picture down from: `input`, whose first `bytes` hold it, or their copy in
/// `copied`, for a picture in host memory that fits there.
fn copied_from<'a, G: Gpu>(
    gpu: &G,
    batch: &mut G::Batch,
    input: &'a G::Buffer,
    bytes: usize,
    copied: Option<&'a G::Buffer>,
) -> Result<&'a G::Buffer, Error> {
    match copied {
        Some(copied) if input.memory() == Memory::Host && bytes <= copied.size() => {
            gpu.copy(batch, input, 0, copied, 0, bytes)?;
            Ok(copied)
        }
        _ => Ok(input),
    }
}

impl<K, B: GpuBuffer> Converter<K, B> {
    /// Loads the kernels, for pictures of `input` size converted into frames of `frame` size, no
    /// larger either way.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(
        gpu: &G,
        frame: (usize, usize),
        input: (usize, usize),
    ) -> Result<Self, Error> {
        if input.0 < frame.0 || input.1 < frame.1 {
            return Err(Error::OutOfBounds);
        }
        let scaled = if input == frame {
            None
        } else {
            let bytes = packed_bytes(frame.0, frame.1, Profile::Zero);
            Some(gpu.alloc(bytes, Memory::Device)?)
        };
        // Where twice the input's width is a multiple of the frame's, as from 4K to 1440p or
        // 1080p, `scale_down`'s subgroups each read whole blocks of 64 bytes of a row: they share
        // none, and read a picture in host memory as fast as a copy takes.
        let shared = !(2 * input.0).is_multiple_of(frame.0);
        let copied = if input != frame && shared && !gpu.caches_host_memory() {
            let bytes = packed_bytes(input.0, input.1, Profile::Zero);
            Some(gpu.alloc(bytes, Memory::Device)?)
        } else {
            None
        };
        Ok(Self {
            bgra: gpu.load(&convert_bgra::KERNEL)?,
            nv12: gpu.load(&convert_nv12::KERNEL)?,
            scale: gpu.load(&scale_down::KERNEL)?,
            input,
            scaled,
            copied,
        })
    }

    /// Records the conversion of a BGRA8 picture, rows `pitch` bytes apart in `input`, into
    /// `picture`, of 8 bits and the frame size: a larger picture is first scaled down to it.
    pub fn bgra<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        input: &B,
        pitch: usize,
        picture: &GpuPicture<B>,
    ) -> Result<(), Error> {
        let (width, height) = self.input;
        check_profile(picture, Profile::Zero)?;
        let end = check_plane(input, 0, pitch, height, width * 4)?;
        let (input, pitch) = match &self.scaled {
            Some(scaled) => {
                let input = copied_from(gpu, batch, input, end, self.copied.as_ref())?;
                let size = (picture.width, picture.height);
                let to = Plane::new(scaled, 0, 4 * size.0, size);
                self.scale(gpu, batch, 4, &Plane::new(input, 0, pitch, self.input), &to)?;
                (scaled, to.pitch)
            }
            None => (input, pitch),
        };
        let strides = picture.word_strides();
        let params = convert_bgra::Params {
            bgra: input.address(),
            y: picture.planes[0].address(),
            u: picture.planes[1].address(),
            v: picture.planes[2].address(),
            width: word(picture.width)?,
            height: word(picture.height)?,
            pitch: word(pitch / 4)?,
            y_stride: word(strides[0])?,
            uv_stride: word(strides[1])?,
            rows: word(picture.rows())?,
        };
        gpu.dispatch(batch, &self.bgra, picture.groups(), &params)
    }

    /// Records the conversion of an NV12 picture, laid out in `input` as `layout` says, into
    /// `picture`, of 8 bits and the frame size: a larger picture is first scaled down to it, luma
    /// and chroma planes apart.
    pub fn nv12<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        input: &B,
        layout: Nv12Layout,
        picture: &GpuPicture<B>,
    ) -> Result<(), Error> {
        let (width, height) = self.input;
        let chroma = (width.div_ceil(2), height.div_ceil(2));
        check_profile(picture, Profile::Zero)?;
        let luma_end = check_plane(input, layout.luma_offset, layout.luma_pitch, height, width)?;
        let uv_end = check_plane(
            input,
            layout.uv_offset,
            layout.uv_pitch,
            chroma.1,
            chroma.0 * 2,
        )?;
        let (input, layout) = match &self.scaled {
            Some(scaled) => {
                let end = luma_end.max(uv_end);
                let input = copied_from(gpu, batch, input, end, self.copied.as_ref())?;
                let size = (picture.width, picture.height);
                let to = nv12_layout(size.0, size.1);
                let luma = Plane::new(input, layout.luma_offset, layout.luma_pitch, self.input);
                let to_luma = Plane::new(scaled, to.luma_offset, to.luma_pitch, size);
                self.scale(gpu, batch, 1, &luma, &to_luma)?;
                let uv = Plane::new(input, layout.uv_offset, layout.uv_pitch, chroma);
                let half = (size.0.div_ceil(2), size.1.div_ceil(2));
                let to_uv = Plane::new(scaled, to.uv_offset, to.uv_pitch, half);
                self.scale(gpu, batch, 2, &uv, &to_uv)?;
                (scaled, to)
            }
            None => (input, layout),
        };
        let strides = picture.word_strides();
        let base = input.address();
        let params = convert_nv12::Params {
            luma: base + layout.luma_offset as u64,
            uv: base + layout.uv_offset as u64,
            y: picture.planes[0].address(),
            u: picture.planes[1].address(),
            v: picture.planes[2].address(),
            width: word(picture.width)?,
            height: word(picture.height)?,
            luma_pitch: word(layout.luma_pitch / 4)?,
            uv_pitch: word(layout.uv_pitch / 4)?,
            y_stride: word(strides[0])?,
            uv_stride: word(strides[1])?,
            rows: word(picture.rows())?,
            pad: 0,
        };
        gpu.dispatch(batch, &self.nv12, picture.groups(), &params)
    }

    /// Records the scaling of `from`, a plane of `channels` bytes a sample that the caller has
    /// checked, down to `to`'s size in `to`, by area averaging (vp9e-ref's `color::scale_down`).
    fn scale<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        channels: usize,
        from: &Plane<'_, B>,
        to: &Plane<'_, B>,
    ) -> Result<(), Error> {
        let words = (to.size.0 * channels).div_ceil(4);
        check_plane(to.buffer, to.offset, to.pitch, to.size.1, words * 4)?;
        let params = scale_down::Params {
            input: from.buffer.address() + from.offset as u64,
            output: to.buffer.address() + to.offset as u64,
            in_width: word(from.size.0)?,
            in_height: word(from.size.1)?,
            in_pitch: word(from.pitch / 4)?,
            width: word(to.size.0)?,
            height: word(to.size.1)?,
            out_pitch: word(to.pitch / 4)?,
            channels: word(channels)?,
            pad: 0,
        };
        let groups = [word(words.div_ceil(32))?, word(to.size.1.div_ceil(2))?, 1];
        gpu.dispatch(batch, &self.scale, groups, &params)
    }
}

/// The kernel that converts P010 pictures into 10-bit ones, loaded.
#[derive(Debug)]
pub struct P010Converter<K> {
    kernel: K,
}

impl<K> P010Converter<K> {
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            kernel: gpu.load(&convert_p010::KERNEL)?,
        })
    }

    /// Records the conversion of a P010 picture, laid out in `input` as `layout` says, into
    /// `picture`, of 10 bits and the same size.
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        input: &G::Buffer,
        layout: Nv12Layout,
        picture: &GpuPicture<G::Buffer>,
    ) -> Result<(), Error> {
        let (width, height) = (picture.width, picture.height);
        check_profile(picture, Profile::Two)?;
        check_plane(
            input,
            layout.luma_offset,
            layout.luma_pitch,
            height,
            2 * width,
        )?;
        check_plane(
            input,
            layout.uv_offset,
            layout.uv_pitch,
            height.div_ceil(2),
            4 * width.div_ceil(2),
        )?;
        let strides = picture.word_strides();
        let base = input.address();
        let params = convert_p010::Params {
            luma: base + layout.luma_offset as u64,
            uv: base + layout.uv_offset as u64,
            y: picture.planes[0].address(),
            u: picture.planes[1].address(),
            v: picture.planes[2].address(),
            width: word(width)?,
            height: word(height)?,
            luma_pitch: word(layout.luma_pitch / 4)?,
            uv_pitch: word(layout.uv_pitch / 4)?,
            y_stride: word(strides[0])?,
            uv_stride: word(strides[1])?,
            rows: word(picture.rows())?,
            pad: 0,
        };
        gpu.dispatch(batch, &self.kernel, picture.groups(), &params)
    }
}

/// The pixels of an HDR picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrFormat {
    /// scRGB in half floats, R, G, B and A: linear light in BT.709's primaries, 1.0 at 80 nits.
    Rgba16f,
    /// R10G10B10A2, red in the lowest bits: PQ in BT.2020's primaries, full range.
    Rgb10a2,
}

impl HdrFormat {
    /// The bytes of a pixel.
    pub const fn pixel_bytes(self) -> usize {
        match self {
            Self::Rgba16f => 8,
            Self::Rgb10a2 => 4,
        }
    }
}

/// The kernels that convert HDR pictures of one size into 10-bit ones in BT.2020 with PQ, loaded,
/// and their tables.
#[derive(Debug)]
pub struct HdrConverter<K, B> {
    rgba16f: K,
    rgb10a2: K,
    scale_rgba16f: K,
    scale_rgb10a2: K,
    /// A [`hdr::Tables`].
    tables: B,
    /// The pictures' size.
    input: (usize, usize),
    /// Where a picture larger than the frame is scaled down to the frame size before it is
    /// converted, in R10G10B10A2, packed. Frames convert one after another, so one serves every
    /// frame in flight.
    scaled: Option<B>,
    /// Where a picture in host memory is copied before it is scaled down, if that is faster.
    copied: Option<B>,
}

impl<K, B: GpuBuffer> HdrConverter<K, B> {
    /// Loads the kernels and uploads their tables, for pictures of `input` size converted into
    /// frames of `frame` size, no larger either way.
    pub fn new<G: Gpu<Kernel = K, Buffer = B>>(
        gpu: &G,
        frame: (usize, usize),
        input: (usize, usize),
    ) -> Result<Self, Error> {
        if input.0 < frame.0 || input.1 < frame.1 {
            return Err(Error::OutOfBounds);
        }
        let scaled = if input == frame {
            None
        } else {
            let bytes = HdrFormat::Rgb10a2.pixel_bytes() * frame.0 * frame.1;
            Some(gpu.alloc(bytes, Memory::Device)?)
        };
        // Half floats take the most room.
        let copied = if input != frame && !gpu.caches_host_memory() {
            let bytes = HdrFormat::Rgba16f.pixel_bytes() * input.0 * input.1;
            Some(gpu.alloc(bytes, Memory::Device)?)
        } else {
            None
        };
        let tables = hdr::Tables {
            signals: PQ_SIGNALS,
            lights: PQ_LIGHTS,
        };
        Ok(Self {
            rgba16f: gpu.load(&convert_hdr::RGBA16F)?,
            rgb10a2: gpu.load(&convert_hdr::RGB10A2)?,
            scale_rgba16f: gpu.load(&scale_hdr::RGBA16F)?,
            scale_rgb10a2: gpu.load(&scale_hdr::RGB10A2)?,
            tables: upload(gpu, &tables)?,
            input,
            scaled,
            copied,
        })
    }

    /// Records the conversion of a picture in `format`, rows `pitch` bytes apart in `input`, into
    /// `picture`, of 10 bits and the frame size: a larger picture is first scaled down to it, by
    /// area averaging of its light (vp9e-ref's `hdr::scale_hdr`).
    pub fn record<G: Gpu<Kernel = K, Buffer = B>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        format: HdrFormat,
        input: &B,
        pitch: usize,
        picture: &GpuPicture<B>,
    ) -> Result<(), Error> {
        let bytes = format.pixel_bytes();
        check_profile(picture, Profile::Two)?;
        let end = check_plane(input, 0, pitch, self.input.1, self.input.0 * bytes)?;
        if !pitch.is_multiple_of(bytes) {
            return Err(Error::Unaligned);
        }
        let signals = self.tables.address();
        let (width, height) = (word(picture.width)?, word(picture.height)?);
        let (format, input, pitch) = match &self.scaled {
            Some(scaled) => {
                let input = copied_from(gpu, batch, input, end, self.copied.as_ref())?;
                let params = scale_hdr::Params {
                    input: input.address(),
                    output: scaled.address(),
                    signals,
                    lights: signals + core::mem::offset_of!(hdr::Tables, lights) as u64,
                    in_width: word(self.input.0)?,
                    in_height: word(self.input.1)?,
                    in_pitch: word(pitch / 4)?,
                    width,
                    height,
                    out_pitch: width,
                };
                let kernel = match format {
                    HdrFormat::Rgba16f => &self.scale_rgba16f,
                    HdrFormat::Rgb10a2 => &self.scale_rgb10a2,
                };
                let groups = [width.div_ceil(8), height.div_ceil(8), 1];
                gpu.dispatch(batch, kernel, groups, &params)?;
                (HdrFormat::Rgb10a2, scaled, 4 * picture.width)
            }
            None => (format, input, pitch),
        };
        let strides = picture.word_strides();
        let params = convert_hdr::Params {
            input: input.address(),
            signals,
            y: picture.planes[0].address(),
            u: picture.planes[1].address(),
            v: picture.planes[2].address(),
            width,
            height,
            pitch: word(pitch / 4)?,
            y_stride: word(strides[0])?,
            uv_stride: word(strides[1])?,
            rows: word(picture.rows())?,
        };
        let kernel = match format {
            HdrFormat::Rgba16f => &self.rgba16f,
            HdrFormat::Rgb10a2 => &self.rgb10a2,
        };
        gpu.dispatch(batch, kernel, picture.groups(), &params)
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use vp9e_gpu::cuda::CudaDevice;
    use vp9e_gpu::vulkan::VulkanInstance;
    use vp9e_ref::color::{bgra_to_picture, nv12_to_picture, p010_to_picture, scale_down};
    use vp9e_ref::encoder::Picture;
    use vp9e_ref::hdr::{Format, hdr_to_picture, scale_hdr};
    use vp9e_ref::sample::Sample;
    use vp9e_ref::streams::Rng;

    const SIZES: [(usize, usize); 8] = [
        (1, 1),
        (3, 1),
        (17, 9),
        (64, 64),
        (65, 33),
        (130, 70),
        (1366, 768),
        (1920, 1080),
    ];

    /// Inputs scaled down: from, to. By halves and thirds, by uneven ratios, along one axis, by
    /// a sample, to a single pixel, and between odd sizes.
    const SCALED: [((usize, usize), (usize, usize)); 8] = [
        ((1920, 1080), (1280, 720)),
        ((640, 360), (320, 180)),
        ((1366, 768), (1280, 720)),
        ((130, 70), (64, 64)),
        ((17, 9), (17, 8)),
        ((1000, 600), (999, 599)),
        ((3, 1), (1, 1)),
        ((65, 33), (17, 9)),
    ];

    /// Random pixels in mostly flat runs, so that chroma blocks mix both alike and unlike pixels.
    fn random_bytes(len: usize, rng: &mut Rng) -> Vec<u8> {
        let mut value = 0u8;
        (0..len)
            .map(|_| {
                if rng.below(4) == 0 {
                    value = rng.next_u64().to_le_bytes()[0];
                }
                value
            })
            .collect()
    }

    /// Uploads `input`, records `convert`, and reads the planes back as a picture.
    fn convert<S: Sample, G: Gpu>(
        gpu: &G,
        input: &[u8],
        width: usize,
        height: usize,
        convert: impl FnOnce(&G, &mut G::Batch, &G::Buffer, &GpuPicture<G::Buffer>) -> Result<(), Error>,
    ) -> Picture<S> {
        let host = gpu.alloc(input.len(), Memory::Host).unwrap();
        host.write(0, input).unwrap();
        let picture = GpuPicture::new(gpu, width, height, S::PROFILE).unwrap();
        let mut batch = gpu.batch().unwrap();
        convert(gpu, &mut batch, &host, &picture).unwrap();
        let readback: Vec<_> = picture
            .planes
            .iter()
            .map(|plane| {
                let out = gpu.alloc(plane.size(), Memory::Host).unwrap();
                gpu.copy(&mut batch, plane, 0, &out, 0, plane.size())
                    .unwrap();
                out
            })
            .collect();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        let mut result = Picture::new(width, height, S::default());
        for (plane, out) in result.planes.iter_mut().zip(&readback) {
            let mut bytes = vec![0; out.size()];
            out.read(0, &mut bytes).unwrap();
            *plane = S::read(&bytes);
        }
        result
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn cuda_conversions_match_the_reference() {
        conversions_match_the_reference(&CudaDevice::open(0).unwrap());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn vulkan_conversions_match_the_reference() {
        let instance = VulkanInstance::new().unwrap();
        for device in instance.physical_devices().unwrap() {
            conversions_match_the_reference(&instance.open(device).unwrap());
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn cuda_hdr_conversions_match_the_reference() {
        hdr_conversions_match_the_reference(&CudaDevice::open(0).unwrap());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn vulkan_hdr_conversions_match_the_reference() {
        let instance = VulkanInstance::new().unwrap();
        for device in instance.physical_devices().unwrap() {
            hdr_conversions_match_the_reference(&instance.open(device).unwrap());
        }
    }

    /// `len` bytes of half floats, a random one each: of any bits, so also NaN, infinite, negative
    /// and tiny; or of light a screen shows, a little of it outside BT.709.
    fn random_halves(len: usize, any: bool, rng: &mut Rng) -> Vec<u8> {
        let mut half = || {
            if any {
                return rng.below(1 << 16);
            }
            let sign = if rng.below(16) == 0 { 0x8000 } else { 0 };
            sign | (0x3000 + rng.below(0x2400))
        };
        (0..len / 2)
            .flat_map(|_| half().to_le_bytes().into_iter().take(2))
            .collect()
    }

    /// Pictures of random bits with rows padded at random, and others packed, as sessions have
    /// them: those a converter may copy before it scales them down.
    fn hdr_conversions_match_the_reference<G: Gpu>(gpu: &G) {
        let mut rng = Rng::new(0x6864_7221);
        let cases = SIZES.iter().map(|&size| (size, size)).chain(SCALED);
        for (input, (width, height)) in cases {
            let converter = HdrConverter::new(gpu, (width, height), input).unwrap();
            for (format, reference, any) in [
                (HdrFormat::Rgba16f, Format::Rgba16f, true),
                (HdrFormat::Rgba16f, Format::Rgba16f, false),
                (HdrFormat::Rgb10a2, Format::Rgb10a2, true),
            ] {
                let pad = if any { rng.below(4) as usize } else { 0 };
                let pitch = format.pixel_bytes() * (input.0 + pad);
                let pixels = random_halves(pitch * input.1, any, &mut rng);
                let got = convert(
                    gpu,
                    &pixels,
                    width,
                    height,
                    |gpu, batch, buffer, picture| {
                        converter.record(gpu, batch, format, buffer, pitch, picture)
                    },
                );
                let expected = if input == (width, height) {
                    hdr_to_picture(reference, &pixels, pitch, width, height)
                } else {
                    let scaled = scale_hdr(reference, &pixels, pitch, input, (width, height));
                    hdr_to_picture(Format::Rgb10a2, &scaled, 4 * width, width, height)
                };
                assert!(
                    got == expected,
                    "{format:?} {}x{} to {width}x{height}, any bits {any}, on {}",
                    input.0,
                    input.1,
                    gpu.name()
                );
            }
        }
    }

    fn conversions_match_the_reference<G: Gpu>(gpu: &G) {
        let mut rng = Rng::new(0x636f_6c6f);
        let cases = SIZES.iter().map(|&size| (size, size)).chain(SCALED);
        for (input, (width, height)) in cases {
            let converter = Converter::new(gpu, (width, height), input).unwrap();
            let (in_width, in_height) = input;
            // Rows packed, as sessions have them, and padded.
            for pad in [0, 1 + rng.below(3) as usize] {
                let pitch = 4 * (in_width + pad);
                let bgra = random_bytes(pitch * in_height, &mut rng);
                let got = convert(gpu, &bgra, width, height, |gpu, batch, buffer, picture| {
                    converter.bgra(gpu, batch, buffer, pitch, picture)
                });
                let scaled = scale_down(&bgra, pitch, 4, input, (width, height));
                assert!(
                    got == bgra_to_picture(&scaled, width, height, 4 * width),
                    "BGRA {in_width}x{in_height} to {width}x{height}, {pad} pixels between rows, \
                     on {}",
                    gpu.name()
                );
            }

            let luma_pitch = in_width.next_multiple_of(4) + 4 * rng.below(3) as usize;
            let uv_pitch =
                (2 * in_width.div_ceil(2)).next_multiple_of(4) + 4 * rng.below(3) as usize;
            let uv_offset = (luma_pitch * in_height).next_multiple_of(4);
            let nv12 = random_bytes(uv_offset + uv_pitch * in_height.div_ceil(2), &mut rng);
            let layout = Nv12Layout {
                luma_offset: 0,
                luma_pitch,
                uv_offset,
                uv_pitch,
            };
            let got = convert(gpu, &nv12, width, height, |gpu, batch, buffer, picture| {
                converter.nv12(gpu, batch, buffer, layout, picture)
            });
            let chroma = (width.div_ceil(2), height.div_ceil(2));
            let in_chroma = (in_width.div_ceil(2), in_height.div_ceil(2));
            let luma = scale_down(&nv12, luma_pitch, 1, input, (width, height));
            let uv = scale_down(&nv12[uv_offset..], uv_pitch, 2, in_chroma, chroma);
            let expected = nv12_to_picture(&luma, width, &uv, 2 * chroma.0, width, height);
            assert!(
                got == expected,
                "NV12 {in_width}x{in_height} to {width}x{height} on {}",
                gpu.name()
            );
        }
        let p010 = P010Converter::new(gpu).unwrap();
        for (width, height) in SIZES {
            let luma_pitch = (2 * width).next_multiple_of(4) + 4 * rng.below(3) as usize;
            let uv_pitch = 4 * width.div_ceil(2) + 4 * rng.below(3) as usize;
            let uv_offset = luma_pitch * height;
            let input = random_bytes(uv_offset + uv_pitch * height.div_ceil(2), &mut rng);
            let layout = Nv12Layout {
                luma_offset: 0,
                luma_pitch,
                uv_offset,
                uv_pitch,
            };
            let got = convert(gpu, &input, width, height, |gpu, batch, buffer, picture| {
                p010.record(gpu, batch, buffer, layout, picture)
            });
            let uv = &input[uv_offset..];
            assert!(
                got == p010_to_picture(&input, luma_pitch, uv, uv_pitch, width, height),
                "P010 {width}x{height} on {}",
                gpu.name()
            );
        }
    }
}
