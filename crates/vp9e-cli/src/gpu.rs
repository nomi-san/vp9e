//! Test streams coded on the GPU, on CUDA or Vulkan: the key frame on decisions of the GPU's own,
//! the P frames on random decisions of the host's, each checked against the CPU reference encoder
//! given the same decisions: the same motion vectors, skip flags, levels and reconstruction, and
//! the same bytes. Each P frame predicts from the frame before it, which stays on the GPU. The last
//! P frame, which repeats its reference, is the CPU's.

use vp9e::entropy::{EntropyCoder, EntropyFrame, EntropyOutput};
use vp9e::frame::{FrameOutput, block_info};
use vp9e::inter::{InterCoder, InterFrameParams};
use vp9e::intra::{IntraCoder, IntraFrameParams, IntraPolicy};
use vp9e::source::GpuPicture;
use vp9e_core::block::BlockSize;
use vp9e_core::compressed::TxMode;
use vp9e_core::frame::{Frame, Levels, write_headers};
use vp9e_core::header::FrameHeader;
use vp9e_core::modes::BlockInfo;
use vp9e_core::probs::FrameContext;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory};
use vp9e_ref::encoder::{Layout, Picture, encode_inter_frame, encode_key_frame};
use vp9e_ref::streams::{
    Rng, StreamConfig, TestStream, copy_frame, inter_header, key_header, random_gpu_inter_grid,
    random_inter_params, synthetic_picture,
};

/// What the GPU made of a frame, read back.
struct Coded {
    recon: Picture,
    levels: [Vec<i32>; 3],
    grid: Vec<BlockInfo>,
    /// The headers the host wrote, then the tiles the GPU coded.
    frame: Vec<u8>,
}

/// Codes a test stream, the key frame in squares of the block size given.
pub(crate) type Coder = Box<dyn Fn(&StreamConfig, BlockSize) -> Result<TestStream, String>>;

/// The stream coder on `runtime`, `cuda` or `vulkan:N` for the loader's Nth Vulkan device, and the
/// device's name.
pub(crate) fn coder(runtime: &str) -> Result<(Coder, String), String> {
    fn boxed<G: Gpu + 'static>(gpu: G) -> Result<(Coder, String), String> {
        let name = gpu.name().to_owned();
        let coders = Coders::new(gpu)?;
        Ok((
            Box::new(move |config, block| coders.stream(config, block)),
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

struct Coders<G: Gpu> {
    gpu: G,
    intra: IntraCoder<G::Kernel>,
    inter: InterCoder<G::Kernel, G::Buffer>,
    entropy: EntropyCoder<G::Kernel, G::Buffer>,
}

/// A key frame and its partition policy, or an inter frame and its decisions.
enum Kind<'a, B> {
    Key(IntraFrameParams),
    Inter(InterFrameParams<'a, B>),
}

fn gpu_error(e: Error) -> String {
    format!("GPU: {e:?}")
}

/// The bytes the CPU writer makes of a coded frame.
fn cpu_bytes(
    header: FrameHeader,
    tx_mode: TxMode,
    coded: &Coded,
    prev: Option<&[BlockInfo]>,
) -> Result<Vec<u8>, String> {
    let levels = [0, 1, 2].map(|p| Levels {
        levels: &coded.levels[p],
        stride: coded.recon.strides[p],
    });
    let (width, height) = (coded.recon.width, coded.recon.height);
    let mut bytes = vec![0; (1 << 16) + 16 * width * height];
    let len = Frame {
        header,
        tx_mode,
        probs: &FrameContext::DEFAULT,
        blocks: &coded.grid,
        levels: Some(levels),
        prev_blocks: prev,
    }
    .write(&mut bytes)
    .map_err(|e| format!("{e:?}"))?;
    bytes.truncate(len);
    Ok(bytes)
}

impl<G: Gpu> Coders<G> {
    fn new(gpu: G) -> Result<Self, String> {
        Ok(Self {
            intra: IntraCoder::new(&gpu).map_err(gpu_error)?,
            inter: InterCoder::new(&gpu).map_err(gpu_error)?,
            entropy: EntropyCoder::new(&gpu).map_err(gpu_error)?,
            gpu,
        })
    }

    /// The test stream of `config`: its key frame coded by the GPU in squares of `block`, its P
    /// frames on the GPU for decisions of [`random_gpu_inter_grid`], each checked against the CPU
    /// reference, then the CPU's repeat P frame.
    fn stream(&self, config: &StreamConfig, block: BlockSize) -> Result<TestStream, String> {
        let (width, height, tx_mode) = (config.width, config.height, config.tx_mode);
        let mut rng = Rng::new(config.seed);
        let layout = Layout::new(width, height, config.tiles.log2_cols, tx_mode);
        let outputs = [
            FrameOutput::new(&self.gpu, width, height).map_err(gpu_error)?,
            FrameOutput::new(&self.gpu, width, height).map_err(gpu_error)?,
        ];

        let source = synthetic_picture(width, height, &mut rng);
        let header = key_header(width, height, config.tiles, config.base_q_idx);
        let quantization = header.quantization;
        let params = IntraFrameParams {
            policy: IntraPolicy { block, tx_mode },
            tiles: config.tiles,
            quantization,
        };
        let coded = self.code(&source, &header, tx_mode, &Kind::Key(params), &outputs[0])?;
        let mut grid = coded.grid.clone();
        let cpu = encode_key_frame(&source, &mut grid, &layout, &quantization);
        if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
            return Err("the GPU's key frame differs from the CPU reference encoder's".into());
        }
        if coded.frame != cpu_bytes(header, tx_mode, &coded, None)? {
            return Err("the GPU's key frame bytes differ from the CPU writer's".into());
        }
        let mut prev = coded;
        let mut stream = TestStream {
            frames: vec![prev.frame.clone()],
            pictures: vec![prev.recon.clone()],
        };

        for i in 0..config.inter_frames {
            if i + 1 == config.inter_frames {
                let (frame, _) =
                    copy_frame(config, &mut rng, &prev.grid).map_err(|e| format!("{e:?}"))?;
                stream.frames.push(frame);
                stream.pictures.push(prev.recon.clone());
                break;
            }
            // A new picture, or LAST's again: then every block predicting with a zero vector is
            // left without residual.
            let source = if rng.below(2) == 0 {
                synthetic_picture(width, height, &mut rng)
            } else {
                prev.recon.clone()
            };
            let decisions = random_gpu_inter_grid(&layout, &mut rng);
            let inter = random_inter_params(&mut rng);
            let header = inter_header(width, height, config.tiles, config.base_q_idx, inter);
            let (last, out) = (&outputs[i % 2], &outputs[(i + 1) % 2]);
            let params = InterFrameParams {
                decisions: &decisions,
                last: &last.recon,
                prev: Some(last),
                tiles: config.tiles,
                tx_mode,
                quantization,
                filter: inter.interp_filter,
                allow_high_precision_mv: inter.allow_high_precision_mv,
            };
            let coded = self.code(&source, &header, tx_mode, &Kind::Inter(params), out)?;
            let mut grid = decisions;
            let cpu = encode_inter_frame(
                &source,
                &mut grid,
                &layout,
                &quantization,
                &inter,
                &prev.recon,
                Some(&prev.grid),
            );
            if grid != coded.grid || cpu.levels != coded.levels || cpu.recon != coded.recon {
                return Err(
                    "the GPU's inter frame differs from the CPU reference encoder's".into(),
                );
            }
            if coded.frame != cpu_bytes(header, tx_mode, &coded, Some(&prev.grid))? {
                return Err("the GPU's inter frame bytes differ from the CPU writer's".into());
            }
            stream.frames.push(coded.frame.clone());
            stream.pictures.push(coded.recon.clone());
            prev = coded;
        }
        Ok(stream)
    }

    /// Uploads `source`, codes it into `out`, and reads everything back.
    fn code(
        &self,
        source: &Picture,
        header: &FrameHeader,
        tx_mode: TxMode,
        kind: &Kind<'_, G::Buffer>,
        out: &FrameOutput<G::Buffer>,
    ) -> Result<Coded, String> {
        let gpu = &self.gpu;
        let (width, height) = (source.width, source.height);
        let gpu_source = GpuPicture::new(gpu, width, height).map_err(gpu_error)?;
        let tiles = 1 << (header.tiles.log2_cols + header.tiles.log2_rows);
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
        let prev = match kind {
            Kind::Key(params) => {
                self.intra
                    .record(gpu, &mut batch, &gpu_source, out, params)
                    .map_err(gpu_error)?;
                None
            }
            Kind::Inter(params) => {
                self.inter
                    .record(gpu, &mut batch, &gpu_source, params, out)
                    .map_err(gpu_error)?;
                params.prev
            }
        };
        let entropy = EntropyFrame {
            header,
            tx_mode,
            blocks: out,
            prev,
        };
        self.entropy
            .record(gpu, &mut batch, &entropy, &tile_out)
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
        let mvs = read(&out.mvs)?;
        gpu.wait(&gpu.submit(batch).map_err(gpu_error)?)
            .map_err(gpu_error)?;

        let words = |buffer: &G::Buffer| -> Result<Vec<u32>, String> {
            let mut bytes = vec![0u8; buffer.size()];
            buffer.read(0, &mut bytes).map_err(gpu_error)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect())
        };
        let mut picture = Picture::new(width, height, 0);
        for (plane, host) in picture.planes.iter_mut().zip(&recon) {
            host.read(0, plane).map_err(gpu_error)?;
        }
        let mut levels_read = Vec::with_capacity(3);
        for host in &levels {
            levels_read.push(words(host)?.into_iter().map(u32::cast_signed).collect());
        }
        let cells = words(&grid)?
            .into_iter()
            .zip(words(&mvs)?)
            .map(|(cell, mv)| block_info(cell, mv).ok_or("a malformed mode-info cell"))
            .collect::<Result<Vec<_>, _>>()?;

        let mut frame = vec![0; 1024];
        let len = write_headers(header, tx_mode, &mut frame).map_err(|e| format!("{e:?}"))?;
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
