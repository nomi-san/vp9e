//! Direct3D 11 shares textures and fences with every runtime. On each device, a D3D11 device on
//! the same adapter makes textures of each format, at odd sizes and at 1080p. A batch that copies one
//! into a buffer, at an offset and pitch of its own, is submitted waiting for a value of a fence
//! D3D11 signals, which it has not reached; only then does D3D11 write a new picture into the
//! texture and signal. The batch signals a second fence once its work is done, which a D3D11
//! waiter sees, and its copy is the new picture, byte for byte: had it not waited, it would hold
//! the texture's first picture. Each fence has one signaller: a shared fence refuses a value below
//! one another device has queued. Copies a buffer cannot take are refused, and so is a second
//! fence for a batch to signal. Textures imported one after another, each in the last one's place,
//! are each copied themselves.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_gpu::{Error, Gpu, GpuBuffer, Memory, TextureFormat};
use vp9e_sys::d3d11::{Com, D3d11, Handle, luid_bytes};
use vp9e_sys::ffi::windows::d3d11::*;
use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// A D3D11 device and its immediate context on the adapter whose LUID is `luid`.
fn d3d11_on(d3d11: &D3d11, luid: [u8; 8]) -> (Com<ID3D11Device>, Com<ID3D11DeviceContext>) {
    let (adapter, _) = d3d11
        .adapters()
        .unwrap()
        .into_iter()
        .find(|(_, info)| luid_bytes(info.luid) == luid)
        .expect("the device's adapter");
    d3d11.create_device(&adapter).unwrap()
}

/// A texture that other devices can open.
fn shared_desc(width: u32, height: u32, format: TextureFormat) -> D3D11_TEXTURE2D_DESC {
    D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: match format {
            TextureFormat::Bgra8 => DXGI_FORMAT_B8G8R8A8_UNORM,
            TextureFormat::Rgb10a2 => DXGI_FORMAT_R10G10B10A2_UNORM,
            TextureFormat::Rgba16f => DXGI_FORMAT_R16G16B16A16_FLOAT,
        },
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED) as u32,
    }
}

/// Bytes that differ, at every position, between two seeds.
fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 7 + i / 1031 + seed * 13) % 251) as u8)
        .collect()
}

/// Waits up to ten seconds for `fence` to reach `value` on the host, through a Win32 event.
fn reaches(fence: &Com<ID3D11Fence>, value: u64) -> bool {
    // SAFETY: a manual-reset event, not set, without a name or security attributes, which the
    // handle owns.
    let event =
        unsafe { Handle::from_raw(CreateEventW(core::ptr::null(), 1, 0, core::ptr::null())) };
    // SAFETY: the event stays open until the wait below is over.
    unsafe { fence.set_event_on_completion(value, event.as_raw()) }.unwrap();
    // SAFETY: the event is live.
    unsafe { WaitForSingleObject(event.as_raw(), 10_000) == WAIT_OBJECT_0 }
}

fn shares_textures_and_fences<G: Gpu>(gpu: &G, luid: [u8; 8]) {
    let name = gpu.name().to_owned();
    let d3d11 = D3d11::load().unwrap();
    let (device, context) = d3d11_on(&d3d11, luid);
    // D3D11 signals `ready` when a texture holds its picture; the batch signals `done` once it
    // has copied it.
    let (ready, done) = (
        device.create_shared_fence(0).unwrap(),
        device.create_shared_fence(0).unwrap(),
    );
    // SAFETY: the handles are D3D11 fences', on this device's adapter.
    let (ready_in, done_in) = unsafe {
        (
            gpu.import_fence(ready.shared_handle().unwrap().as_raw())
                .unwrap(),
            gpu.import_fence(done.shared_handle().unwrap().as_raw())
                .unwrap(),
        )
    };
    let mut value = 0;
    let formats = [
        TextureFormat::Bgra8,
        TextureFormat::Rgb10a2,
        TextureFormat::Rgba16f,
    ];
    let sizes = [(333u32, 199u32), (1, 1), (1920, 1080)];
    for (format, (width, height)) in formats.into_iter().flat_map(|f| sizes.map(|s| (f, s))) {
        let what = format!("{name}: {format:?} {width}x{height}");
        let texel = format.texel_bytes();
        let (row_bytes, rows) = (width as usize * texel, height as usize);
        // D3D11's pictures, rows `pitch` bytes apart.
        let pitch = row_bytes.next_multiple_of(256);
        let (first, second) = (pattern(pitch * rows, 1), pattern(pitch * rows, 2));
        let texture = device
            .create_texture(
                &shared_desc(width, height, format),
                Some((&first, pitch as u32)),
            )
            .unwrap();
        let handle = texture.shared_handle().unwrap();
        // SAFETY: the handle is a D3D11 texture's of that size and format, on this adapter.
        let imported = unsafe { gpu.import_texture(handle.as_raw(), width, height, format) }
            .unwrap_or_else(|e| panic!("{what}: {e:?}"));
        // The import holds the texture: the handle may close at once.
        drop(handle);
        // The copy's own offset and pitch, each row a little longer than the texture's.
        let (offset, copy_pitch) = (16, row_bytes + 5 * texel);
        let bytes = offset + copy_pitch * rows + 36;
        let buffer = gpu.alloc(bytes, Memory::Host).unwrap();

        value += 1;
        let mut batch = gpu.batch().unwrap();
        gpu.wait_fence(&mut batch, &ready_in, value).unwrap();
        gpu.copy_texture(&mut batch, &imported, &buffer, offset, copy_pitch)
            .unwrap_or_else(|e| panic!("{what}: {e:?}"));
        gpu.signal_fence(&mut batch, &done_in, value).unwrap();
        assert_eq!(
            gpu.signal_fence(&mut batch, &done_in, value + 1).err(),
            Some(Error::Unsupported),
            "{what}"
        );
        let pending = gpu.submit(batch).unwrap();
        // Only now does D3D11 write the picture the batch must copy.
        context
            .update_texture(&texture, &second, pitch as u32)
            .unwrap();
        context.signal(&ready, value).unwrap();
        context.flush().unwrap();
        assert!(
            reaches(&done, value),
            "{what}: the batch's signal never came"
        );
        gpu.wait(&pending).unwrap();
        drop(pending);

        let mut copied = vec![0u8; bytes];
        buffer.read(0, &mut copied).unwrap();
        for row in 0..rows {
            let want = &second[row * pitch..][..row_bytes];
            let got = &copied[offset + row * copy_pitch..][..row_bytes];
            assert!(got == want, "{what}: row {row} differs");
        }

        if width == 1920 {
            // The copy's GPU time into device memory, where a session puts it: p50 of 20.
            let device_buffer = gpu.alloc(bytes, Memory::Device).unwrap();
            let mut spans: Vec<u64> = (0..20)
                .map(|_| {
                    let mut batch = gpu.batch().unwrap();
                    gpu.timestamp(&mut batch).unwrap();
                    gpu.copy_texture(&mut batch, &imported, &device_buffer, offset, copy_pitch)
                        .unwrap();
                    gpu.timestamp(&mut batch).unwrap();
                    let pending = gpu.submit(batch).unwrap();
                    gpu.wait(&pending).unwrap();
                    let mut times = [0u64; 2];
                    gpu.timestamps(&pending, &mut times).unwrap();
                    times[1] - times[0]
                })
                .collect();
            spans.sort_unstable();
            println!(
                "{what}: copied to device memory in {:.1} us (p50 of 20)",
                spans[10] as f64 / 1000.0
            );
        }

        // Copies the buffer cannot take, or not at whole texels.
        let refuse = |offset: usize, pitch: usize| {
            let mut batch = gpu.batch().unwrap();
            gpu.copy_texture(&mut batch, &imported, &buffer, offset, pitch)
                .err()
        };
        assert_eq!(
            refuse(offset, row_bytes - texel),
            Some(Error::OutOfBounds),
            "{what}"
        );
        assert_eq!(
            refuse(bytes.next_multiple_of(texel), copy_pitch),
            Some(Error::OutOfBounds),
            "{what}"
        );
        assert_eq!(
            refuse(offset + texel / 2, copy_pitch),
            Some(Error::Unaligned),
            "{what}"
        );
        assert_eq!(
            refuse(offset, copy_pitch + texel / 2),
            Some(Error::Unaligned),
            "{what}"
        );
    }
    // Each texture may get the handle of the one before it, dropped by then, and is copied to the
    // same place: the copy must be its own picture.
    let buffer = gpu.alloc(64 * 256, Memory::Host).unwrap();
    for seed in 3..11 {
        let picture = pattern(64 * 256, seed);
        let texture = device
            .create_texture(
                &shared_desc(64, 64, TextureFormat::Bgra8),
                Some((&picture, 256)),
            )
            .unwrap();
        let handle = texture.shared_handle().unwrap();
        // SAFETY: as above.
        let imported =
            unsafe { gpu.import_texture(handle.as_raw(), 64, 64, TextureFormat::Bgra8) }.unwrap();
        value += 1;
        context.signal(&ready, value).unwrap();
        context.flush().unwrap();
        let mut batch = gpu.batch().unwrap();
        gpu.wait_fence(&mut batch, &ready_in, value).unwrap();
        gpu.copy_texture(&mut batch, &imported, &buffer, 0, 256)
            .unwrap();
        gpu.wait(&gpu.submit(batch).unwrap()).unwrap();
        let mut copied = vec![0u8; picture.len()];
        buffer.read(0, &mut copied).unwrap();
        assert!(copied == picture, "{name}: texture {seed} differs");
    }
    // A batch that waits for one fence takes no second.
    let mut batch = gpu.batch().unwrap();
    gpu.wait_fence(&mut batch, &ready_in, 0).unwrap();
    let second = gpu.wait_fence(&mut batch, &ready_in, 0).err();
    // The CUDA stream waits where a wait is recorded, so it takes any number.
    assert!(matches!(second, None | Some(Error::Unsupported)), "{name}");
    drop(gpu.submit(batch).unwrap());
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_shares_textures_and_fences_with_d3d11() {
    let luid = CudaDevice::devices().unwrap()[0].luid.unwrap();
    shares_textures_and_fences(&CudaDevice::open(0).unwrap(), luid);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_shares_textures_and_fences_with_d3d11() {
    let instance = VulkanInstance::new().unwrap();
    for physical in instance.physical_devices().unwrap() {
        let luid = instance.device_info(physical).luid.unwrap();
        shares_textures_and_fences(&instance.open(physical).unwrap(), luid);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn every_device_names_the_luid_of_a_d3d11_adapter() {
    let d3d11 = D3d11::load().unwrap();
    let adapters: Vec<[u8; 8]> = d3d11
        .adapters()
        .unwrap()
        .iter()
        .map(|(_, info)| luid_bytes(info.luid))
        .collect();
    let instance = VulkanInstance::new().unwrap();
    let vulkan = instance.physical_devices().unwrap();
    let devices = CudaDevice::devices()
        .unwrap()
        .into_iter()
        .chain(vulkan.into_iter().map(|p| instance.device_info(p)));
    for device in devices {
        let luid = device
            .luid
            .unwrap_or_else(|| panic!("{}: no LUID", device.name));
        assert!(adapters.contains(&luid), "{}: no adapter", device.name);
    }
}
