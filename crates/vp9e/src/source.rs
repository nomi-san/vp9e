//! The source picture on the GPU, and its conversion from the input formats.

use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::{convert_bgra, convert_nv12};

/// The encoder's source picture on the GPU: planar 4:2:0, 8 bits per sample, each plane padded
/// to 64 luma samples by repeating its last visible column and row. Plane `p` holds
/// `strides()[p]` samples per row.
#[derive(Debug)]
pub struct GpuPicture<B> {
    pub planes: [B; 3],
    /// The visible size in luma samples.
    pub width: usize,
    pub height: usize,
}

impl<B: GpuBuffer> GpuPicture<B> {
    /// Allocates the planes of a `width` by `height` picture in device memory.
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, width: usize, height: usize) -> Result<Self, Error> {
        let (w, h) = (width.next_multiple_of(64), height.next_multiple_of(64));
        Ok(Self {
            planes: [
                gpu.alloc(w * h, Memory::Device)?,
                gpu.alloc(w * h / 4, Memory::Device)?,
                gpu.alloc(w * h / 4, Memory::Device)?,
            ],
            width,
            height,
        })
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

    /// The workgroups of a conversion kernel: one thread per 8x2 luma samples.
    fn groups(&self) -> [u32; 3] {
        let threads = [self.strides()[0] / 8, self.rows() / 2];
        let [x, y] = threads.map(|t| u32::try_from(t.div_ceil(8)).unwrap_or(u32::MAX));
        [x, y, 1]
    }
}

/// Where an NV12 picture's planes lie in its buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nv12Layout {
    pub luma_offset: usize,
    /// Bytes per luma row, a multiple of 4.
    pub luma_pitch: usize,
    pub uv_offset: usize,
    /// Bytes per row of interleaved U and V, a multiple of 4.
    pub uv_pitch: usize,
}

/// The conversion kernels, loaded.
#[derive(Debug)]
pub struct Converter<K> {
    bgra: K,
    nv12: K,
}

fn word(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::OutOfBounds)
}

/// Checks that rows of `pitch` bytes, `bytes_per_row` used, fit `rows` times in `buffer` from
/// `offset`.
fn check_plane<B: GpuBuffer>(
    buffer: &B,
    offset: usize,
    pitch: usize,
    rows: usize,
    bytes_per_row: usize,
) -> Result<(), Error> {
    if !offset.is_multiple_of(4) || !pitch.is_multiple_of(4) {
        return Err(Error::Unaligned);
    }
    let end = pitch
        .checked_mul(rows - 1)
        .and_then(|v| v.checked_add(bytes_per_row))
        .and_then(|v| v.checked_add(offset));
    if pitch < bytes_per_row || end.is_none_or(|end| end > buffer.size()) {
        return Err(Error::OutOfBounds);
    }
    Ok(())
}

impl<K> Converter<K> {
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            bgra: gpu.load(&convert_bgra::KERNEL)?,
            nv12: gpu.load(&convert_nv12::KERNEL)?,
        })
    }

    /// Records the conversion of a BGRA8 picture of `picture`'s size, rows `pitch` bytes apart
    /// in `input`, into `picture`.
    pub fn bgra<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        input: &G::Buffer,
        pitch: usize,
        picture: &GpuPicture<G::Buffer>,
    ) -> Result<(), Error> {
        check_plane(input, 0, pitch, picture.height, picture.width * 4)?;
        let strides = picture.strides();
        let params = convert_bgra::Params {
            bgra: input.address(),
            y: picture.planes[0].address(),
            u: picture.planes[1].address(),
            v: picture.planes[2].address(),
            width: word(picture.width)?,
            height: word(picture.height)?,
            pitch: word(pitch / 4)?,
            y_stride: word(strides[0] / 4)?,
            uv_stride: word(strides[1] / 4)?,
            rows: word(picture.rows())?,
        };
        gpu.dispatch(batch, &self.bgra, picture.groups(), &params)
    }

    /// Records the conversion of an NV12 picture of `picture`'s size, laid out in `input` as
    /// `layout` says, into `picture`.
    pub fn nv12<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        input: &G::Buffer,
        layout: Nv12Layout,
        picture: &GpuPicture<G::Buffer>,
    ) -> Result<(), Error> {
        let chroma = (picture.width.div_ceil(2), picture.height.div_ceil(2));
        check_plane(
            input,
            layout.luma_offset,
            layout.luma_pitch,
            picture.height,
            picture.width,
        )?;
        check_plane(
            input,
            layout.uv_offset,
            layout.uv_pitch,
            chroma.1,
            chroma.0 * 2,
        )?;
        let strides = picture.strides();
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
            y_stride: word(strides[0] / 4)?,
            uv_stride: word(strides[1] / 4)?,
            rows: word(picture.rows())?,
            pad: 0,
        };
        gpu.dispatch(batch, &self.nv12, picture.groups(), &params)
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use vp9e_gpu::cuda::CudaDevice;
    use vp9e_gpu::vulkan::VulkanInstance;
    use vp9e_ref::color::{bgra_to_picture, nv12_to_picture};
    use vp9e_ref::encoder::Picture;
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
    fn convert<G: Gpu>(
        gpu: &G,
        input: &[u8],
        width: usize,
        height: usize,
        convert: impl FnOnce(&G, &mut G::Batch, &G::Buffer, &GpuPicture<G::Buffer>) -> Result<(), Error>,
    ) -> Picture {
        let host = gpu.alloc(input.len(), Memory::Host).unwrap();
        host.write(0, input).unwrap();
        let picture = GpuPicture::new(gpu, width, height).unwrap();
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
        let mut result = Picture::new(width, height, 0);
        for (plane, out) in result.planes.iter_mut().zip(&readback) {
            out.read(0, plane).unwrap();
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

    fn conversions_match_the_reference<G: Gpu>(gpu: &G) {
        let converter = Converter::new(gpu).unwrap();
        let mut rng = Rng::new(0x636f_6c6f);
        for (width, height) in SIZES {
            let pitch = width * 4 + 4 * rng.below(4) as usize;
            let bgra = random_bytes(pitch * height, &mut rng);
            let got = convert(gpu, &bgra, width, height, |gpu, batch, input, picture| {
                converter.bgra(gpu, batch, input, pitch, picture)
            });
            assert!(
                got == bgra_to_picture(&bgra, width, height, pitch),
                "BGRA {width}x{height} on {}",
                gpu.name()
            );

            let luma_pitch = width.next_multiple_of(4) + 4 * rng.below(3) as usize;
            let uv_pitch = (2 * width.div_ceil(2)).next_multiple_of(4) + 4 * rng.below(3) as usize;
            let uv_offset = (luma_pitch * height).next_multiple_of(4);
            let nv12 = random_bytes(uv_offset + uv_pitch * height.div_ceil(2), &mut rng);
            let layout = Nv12Layout {
                luma_offset: 0,
                luma_pitch,
                uv_offset,
                uv_pitch,
            };
            let got = convert(gpu, &nv12, width, height, |gpu, batch, input, picture| {
                converter.nv12(gpu, batch, input, layout, picture)
            });
            let expected = nv12_to_picture(
                &nv12,
                luma_pitch,
                &nv12[uv_offset..],
                uv_pitch,
                width,
                height,
            );
            assert!(got == expected, "NV12 {width}x{height} on {}", gpu.name());
        }
    }
}
