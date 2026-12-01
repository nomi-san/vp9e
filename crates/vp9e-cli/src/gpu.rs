//! Key frames coded on the GPU, on CUDA or Vulkan, each checked against the CPU reference encoder
//! given the GPU's decisions: the same skip flags, levels and reconstruction, and the same bytes.
//! The CPU reference encoder codes the P frames after them.

use vp9e::entropy::{EntropyCoder, EntropyOutput};
use vp9e::intra::{IntraCoder, IntraFrameParams, IntraOutput, IntraPolicy, block_info};
use vp9e::source::GpuPicture;
use vp9e_core::block::BlockSize;
use vp9e_core::frame::{Frame, Levels, write_headers};
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Layout, Picture, encode_key_frame};
use vp9e_ref::streams::{
    Rng, StreamConfig, TestStream, append_inter_frames, key_header, synthetic_picture,
};

/// What the GPU made of a key frame, read back.
struct Coded {
    recon: Picture,
    levels: [Vec<i32>; 3],
    grid: Vec<BlockInfo>,
    /// The headers the host wrote, then the tiles the GPU coded.
    frame: Vec<u8>,
}

/// Codes a test stream's key frame in squares of the block size given.
pub(crate) type Coder = Box<dyn Fn(&StreamConfig, BlockSize) -> Result<TestStream, String>>;

/// The key-frame coder on `runtime`, `cuda` or `vulkan:N` for the loader's Nth Vulkan device,
/// and the device's name.
pub(crate) fn coder(runtime: &str) -> Result<(Coder, String), String> {
    fn boxed<G: Gpu + 'static>(gpu: G) -> Result<(Coder, String), String> {
        let name = gpu.name().to_owned();
        let frames = KeyFrames::new(gpu)?;
        Ok((
            Box::new(move |config, block| frames.stream(config, block)),
            name,
        ))
    }
    match runtime.split_once(':') {
        None if runtime == "cuda" => boxed(CudaDevice::open(0).map_err(gpu_error)?),
        Some(("vulkan", index)) => {
            let index: usize = index
                .parse()
                .map_err(|_| format!("no Vulkan device {index}"))?;
            let instance = VulkanInstance::new().map_err(gpu_error)?;
            let physical = instance.physical_devices().map_err(gpu_error)?;
            let device = *physical
                .get(index)
                .ok_or(format!("no Vulkan device {index}"))?;
            boxed(instance.open(device).map_err(gpu_error)?)
        }
        _ => Err(format!("unknown GPU runtime {runtime}")),
    }
}

struct KeyFrames<G: Gpu> {
    gpu: G,
    intra: IntraCoder<G::Kernel>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

fn gpu_error(e: Error) -> String {
    format!("GPU: {e:?}")
}

impl<G: Gpu> KeyFrames<G> {
    fn new(gpu: G) -> Result<Self, String> {
        Ok(Self {
            intra: IntraCoder::new(&gpu).map_err(gpu_error)?,
            entropy: EntropyCoder::new(&gpu).map_err(gpu_error)?,
            gpu,
        })
    }

    /// The test stream of `config`, its key frame coded by the GPU in squares of `block`, then
    /// the P frames of [`append_inter_frames`].
    fn stream(&self, config: &StreamConfig, block: BlockSize) -> Result<TestStream, String> {
        let (width, height) = (config.width, config.height);
        let mut rng = Rng::new(config.seed);
        let source = synthetic_picture(width, height, &mut rng);
        let header = key_header(width, height, config.tiles, config.base_q_idx);
        let params = IntraFrameParams {
            policy: IntraPolicy {
                block,
                tx_mode: config.tx_mode,
            },
            tiles: config.tiles,
            quantization: header.quantization,
        };
        let coded = self.code(&source, &params)?;

        let layout = Layout::new(width, height, config.tiles.log2_cols, config.tx_mode);
        let mut grid = coded.grid.clone();
        let cpu = encode_key_frame(&source, &mut grid, &layout, &header.quantization);
        if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
            return Err("the GPU's key frame differs from the CPU reference encoder's".into());
        }
        let levels = [0, 1, 2].map(|p| Levels {
            levels: &coded.levels[p],
            stride: source.strides[p],
        });
        let mut bytes = vec![0; (1 << 16) + 16 * width * height];
        let len = Frame {
            header,
            tx_mode: config.tx_mode,
            probs: &FrameContext::DEFAULT,
            blocks: &coded.grid,
            levels: Some(levels),
            prev_blocks: None,
        }
        .write(&mut bytes)
        .map_err(|e| format!("{e:?}"))?;
        if bytes[..len] != coded.frame[..] {
            return Err("the GPU's bytes differ from the CPU writer's".into());
        }

        let mut stream = TestStream {
            frames: vec![coded.frame],
            pictures: vec![coded.recon],
        };
        append_inter_frames(config, &mut rng, coded.grid, &mut stream)
            .map_err(|e| format!("{e:?}"))?;
        Ok(stream)
    }

    /// Uploads `source`, codes it as a key frame, and reads everything back.
    fn code(&self, source: &Picture, params: &IntraFrameParams) -> Result<Coded, String> {
        let gpu = &self.gpu;
        let (width, height) = (source.width, source.height);
        let gpu_source = GpuPicture::new(gpu, width, height).map_err(gpu_error)?;
        let out = IntraOutput::new(gpu, width, height).map_err(gpu_error)?;
        let tiles = 1 << (params.tiles.log2_cols + params.tiles.log2_rows);
        // Twice a tile's share of the frame at 16 bytes a pixel, which no tile comes near.
        let capacity = (1 << 16) + 32 * width * height / tiles;
        let tile_out = EntropyOutput::new(gpu, tiles, capacity).map_err(gpu_error)?;
        let mut batch = gpu.batch().map_err(gpu_error)?;
        let mut keep = Vec::new();
        for (plane, dst) in source.planes.iter().zip(&gpu_source.planes) {
            let host = gpu.alloc(plane.len(), Memory::Host).map_err(gpu_error)?;
            host.write(0, plane).map_err(gpu_error)?;
            gpu.copy(&mut batch, &host, 0, dst, 0, plane.len())
                .map_err(gpu_error)?;
            keep.push(host);
        }
        self.intra
            .record(gpu, &mut batch, &gpu_source, &out, params)
            .map_err(gpu_error)?;
        self.entropy
            .record(gpu, &mut batch, &out, params, &tile_out)
            .map_err(gpu_error)?;
        let mut read = |buffer: &G::Buffer| -> Result<G::Buffer, String> {
            let host = gpu.alloc(buffer.size(), Memory::Host).map_err(gpu_error)?;
            gpu.copy(&mut batch, buffer, 0, &host, 0, buffer.size())
                .map_err(gpu_error)?;
            Ok(host)
        };
        let recon = out
            .recon
            .planes
            .iter()
            .map(&mut read)
            .collect::<Result<Vec<_>, _>>()?;
        let levels = out
            .levels
            .iter()
            .map(&mut read)
            .collect::<Result<Vec<_>, _>>()?;
        let grid = read(&out.grid)?;
        gpu.wait(&gpu.submit(batch).map_err(gpu_error)?)
            .map_err(gpu_error)?;

        let bytes = |buffer: &G::Buffer| -> Result<Vec<u8>, String> {
            let mut bytes = vec![0u8; buffer.size()];
            buffer.read(0, &mut bytes).map_err(gpu_error)?;
            Ok(bytes)
        };
        let mut picture = Picture::new(width, height, 0);
        for (plane, host) in picture.planes.iter_mut().zip(&recon) {
            host.read(0, plane).map_err(gpu_error)?;
        }
        let mut levels_read = Vec::with_capacity(3);
        for host in &levels {
            let words = bytes(host)?;
            levels_read.push(
                words
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| i32::from_le_bytes(*w))
                    .collect::<Vec<_>>(),
            );
        }
        let cells = bytes(&grid)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| block_info(u32::from_le_bytes(*w)).ok_or("a malformed mode-info cell"))
            .collect::<Result<Vec<_>, _>>()?;

        let header = key_header(width, height, params.tiles, params.quantization.base_q_idx);
        let mut frame = vec![0; 1024];
        let len = write_headers(&header, params.policy.tx_mode, &mut frame)
            .map_err(|e| format!("{e:?}"))?;
        frame.truncate(len);
        tile_out
            .read(&mut frame)
            .map_err(gpu_error)?
            .ok_or("a tile overflowed its slot")?;
        Ok(Coded {
            recon: picture,
            levels: levels_read
                .try_into()
                .map_err(|_| "three level planes".to_owned())?,
            grid: cells,
            frame,
        })
    }
}
