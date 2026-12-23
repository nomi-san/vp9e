//! A frame over the size cap, replaced (D39). The gather leaves such a frame ungathered and marks
//! it; the host then hands out, in its place, a frame that shows LAST again for a P frame, or a
//! flat grey key frame for a key frame. Later frames, recorded already perhaps, read this frame's
//! state on the GPU: `kernels/replace_frame.slang` puts it back as the decoder has it, from the
//! frame before for a P frame, from the grey frame's for a key frame. A frame not marked costs a
//! dispatch that reads one word.

use vp9e_core::header::Profile;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_kernels::param_bytes;
use vp9e_kernels::replace_frame::{self, Range};

/// A word of samples of `profile` at mid grey.
pub fn grey(profile: Profile) -> u32 {
    match profile {
        Profile::Zero => 0x8080_8080,
        Profile::Two => 0x0200_0200,
    }
}

/// Ranges to restore, in device memory.
#[derive(Debug)]
pub struct Restore<B> {
    ranges: B,
    count: u32,
}

impl<B: GpuBuffer> Restore<B> {
    /// `ranges` in device memory, waiting for the upload.
    pub fn new<G: Gpu<Buffer = B>>(gpu: &G, ranges: &[Range]) -> Result<Self, Error> {
        let bytes: Vec<u8> = ranges
            .iter()
            .flat_map(|r| param_bytes(r).iter().copied())
            .collect();
        let staging = gpu.alloc(bytes.len(), Memory::Host)?;
        staging.write(0, &bytes)?;
        let buffer = gpu.alloc(bytes.len(), Memory::Device)?;
        let mut batch = gpu.batch()?;
        gpu.copy(&mut batch, &staging, 0, &buffer, 0, bytes.len())?;
        gpu.wait(&gpu.submit(batch)?)?;
        Ok(Self {
            ranges: buffer,
            count: u32::try_from(ranges.len()).map_err(|_| Error::OutOfBounds)?,
        })
    }
}

/// A buffer's words copied over another's of the same size.
pub fn copy<B: GpuBuffer>(from: &B, to: &B) -> Result<Range, Error> {
    if from.size() != to.size() {
        return Err(Error::OutOfBounds);
    }
    Ok(Range {
        from: from.address(),
        to: to.address(),
        words: u32::try_from(to.size() / 4).map_err(|_| Error::OutOfBounds)?,
        fill: 0,
    })
}

/// A buffer's words filled with `value`, not 0.
pub fn fill<B: GpuBuffer>(to: &B, value: u32) -> Result<Range, Error> {
    Ok(Range {
        from: 0,
        to: to.address(),
        words: u32::try_from(to.size() / 4).map_err(|_| Error::OutOfBounds)?,
        fill: value,
    })
}

/// The kernel, loaded.
#[derive(Debug)]
pub struct FrameReplace<K> {
    kernel: K,
}

impl<K> FrameReplace<K> {
    pub fn new<G: Gpu<Kernel = K>>(gpu: &G) -> Result<Self, Error> {
        Ok(Self {
            kernel: gpu.load(&replace_frame::KERNEL)?,
        })
    }

    /// Records the restore of `restore`'s ranges if the frame whose gathered length word is at
    /// `length` came out marked, or, for an inter frame, if its coder's status word at `status`
    /// is set ([`crate::frame::FrameOutput::intra_status`]), which the restore then marks.
    pub fn record<G: Gpu<Kernel = K>>(
        &self,
        gpu: &G,
        batch: &mut G::Batch,
        length: u64,
        status: Option<u64>,
        restore: &Restore<G::Buffer>,
    ) -> Result<(), Error> {
        let params = replace_frame::Params {
            length,
            ranges: restore.ranges.address(),
            status: status.unwrap_or(0),
            count: restore.count,
            check_status: u32::from(status.is_some()),
        };
        gpu.dispatch(batch, &self.kernel, [1, 1, 1], &params)
    }
}
