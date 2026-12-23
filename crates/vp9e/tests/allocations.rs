//! The session's per-frame path takes nothing from the heap. Once a session has coded a few
//! frames, so that the runtime keeps a batch's resources for each frame in flight, encoding and
//! locking more frames allocates nothing on the calling thread: P frames, a key frame asked for,
//! NV12 and BGRA pictures, or P010 ones at 10 bits, two frames in flight, on every runtime; and so
//! do frames from Direct3D 11 textures, with their fence waits and completion events.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use vp9e::rate::Rate;
use vp9e::session::{Color, Input, InputId, Picture, Session, SessionParams};
use vp9e_core::header::Profile;
use vp9e_gpu::Gpu;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;
use vp9e_sys::d3d11::{D3d11, Handle, luid_bytes};
use vp9e_sys::ffi::windows::d3d11::*;
use windows_sys::Win32::System::Threading::CreateEventW;

/// The system allocator, counting the allocations of threads that set [`COUNTING`].
struct Counting;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

fn count() {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: every call goes to the system allocator unchanged; counting touches no memory it
// hands out.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: the caller's contract, passed on.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_frames_allocate_nothing() {
    frames_allocate_nothing(CudaDevice::open(0).unwrap(), Profile::Zero);
    frames_allocate_nothing(CudaDevice::open(0).unwrap(), Profile::Two);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_frames_allocate_nothing() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        frames_allocate_nothing(instance.open(device).unwrap(), Profile::Zero);
        frames_allocate_nothing(instance.open(device).unwrap(), Profile::Two);
    }
}

fn frames_allocate_nothing<G: Gpu>(gpu: G, profile: Profile) {
    let (width, height) = (352, 288);
    let params = SessionParams {
        profile,
        color: match profile {
            Profile::Zero => Color::Bt709,
            Profile::Two => Color::Bt2020Pq,
        },
        ..SessionParams::new(width, height, Rate::cbr(5_000_000, (60, 1)))
    };
    let session = Session::new(gpu, params).unwrap();
    let name = session.gpu().name().to_owned();
    // Rows of NV12, or of P010.
    let pitch = if profile == Profile::Two { 2 } else { 1 } * width;
    let luma: Vec<u8> = (0..pitch * height).map(|i| (i * 7 % 251) as u8).collect();
    let uv: Vec<u8> = (0..pitch * height / 2)
        .map(|i| (i * 3 % 241) as u8)
        .collect();
    let pixels: Vec<u8> = (0..8 * width * height)
        .map(|i| (i * 5 % 239) as u8)
        .collect();
    // Two frames in flight, each locked after the next is encoded; a key frame at 9, BGRA or half
    // floats at 6 and 10, HDR10 at 7 and 11.
    let frames = |first: u64, count: u64| {
        let mut held = None;
        for n in first..first + count {
            let picture = match (profile, n % 4) {
                (Profile::Zero, 2) => Picture::Bgra {
                    pixels: &pixels,
                    pitch: 4 * width,
                },
                (Profile::Zero, _) => Picture::Nv12 {
                    luma: &luma,
                    luma_pitch: pitch,
                    uv: &uv,
                    uv_pitch: pitch,
                },
                (Profile::Two, 2) => Picture::Rgba16f {
                    pixels: &pixels,
                    pitch: 8 * width,
                },
                (Profile::Two, 3) => Picture::Rgb10a2 {
                    pixels: &pixels,
                    pitch: 4 * width,
                },
                (Profile::Two, _) => Picture::P010 {
                    luma: &luma,
                    luma_pitch: pitch,
                    uv: &uv,
                    uv_pitch: pitch,
                },
            };
            let input = Input {
                picture,
                timestamp: n,
                force_key: n == 9,
            };
            let ticket = session.encode(&input).unwrap();
            if let Some(previous) = held.replace(ticket) {
                drop(session.lock(previous, Duration::from_secs(10)).unwrap());
            }
        }
        if let Some(last) = held {
            drop(session.lock(last, Duration::from_secs(10)).unwrap());
        }
    };
    frames(0, 6);
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.set(true);
    frames(6, 8);
    COUNTING.set(false);
    let allocations = ALLOCATIONS.load(Ordering::Relaxed);
    assert_eq!(
        allocations, 0,
        "{name}: 8 frames in {profile:?} allocated {allocations} times"
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cuda_texture_frames_allocate_nothing() {
    let luid = CudaDevice::devices().unwrap()[0].luid.unwrap();
    texture_frames_allocate_nothing(CudaDevice::open(0).unwrap(), luid, Color::Bt709);
    texture_frames_allocate_nothing(CudaDevice::open(0).unwrap(), luid, Color::Bt2020Pq);
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_texture_frames_allocate_nothing() {
    let instance = VulkanInstance::new().unwrap();
    for physical in instance.physical_devices().unwrap() {
        let luid = instance.device_info(physical).luid.unwrap();
        for color in [Color::Bt709, Color::Bt2020Pq] {
            texture_frames_allocate_nothing(instance.open(physical).unwrap(), luid, color);
        }
    }
}

/// Frames from Direct3D 11 textures: three registered, two frames in flight, each frame submitted
/// waiting for the application's fence, then drawn and signalled, with a completion event. BGRA8
/// ones in SDR, half-float ones in HDR.
fn texture_frames_allocate_nothing<G: Gpu>(gpu: G, luid: [u8; 8], color: Color) {
    let (width, height) = (352, 288);
    let d3d11 = D3d11::load().unwrap();
    let (adapter, _) = d3d11
        .adapters()
        .unwrap()
        .into_iter()
        .find(|(_, info)| luid_bytes(info.luid) == luid)
        .expect("the device's adapter");
    let (device, context) = d3d11.create_device(&adapter).unwrap();
    let fence = device.create_shared_fence(0).unwrap();
    let (profile, format, bytes) = match color {
        Color::Bt2020Pq => (Profile::Two, DXGI_FORMAT_R16G16B16A16_FLOAT, 8),
        _ => (Profile::Zero, DXGI_FORMAT_B8G8R8A8_UNORM, 4),
    };
    let params = SessionParams {
        profile,
        color,
        ..SessionParams::new(width, height, Rate::constant_q(100))
    };
    // SAFETY: the device and the fence are on the GPU's adapter, the fence created shared.
    let session =
        unsafe { Session::with_d3d11(gpu, params, device.as_ptr().cast(), fence.as_ptr().cast()) }
            .unwrap();
    let name = session.gpu().name().to_owned();
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width as u32,
        Height: height as u32,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED) as u32,
    };
    let textures: Vec<_> = (0..3)
        .map(|_| device.create_texture(&desc, None).unwrap())
        .collect();
    // SAFETY: the textures are on the session's adapter.
    let ids: Vec<InputId> = textures
        .iter()
        .map(|t| unsafe { session.register_input(t.as_ptr().cast()) }.unwrap())
        .collect();
    let pixels: Vec<u8> = (0..bytes * width * height)
        .map(|i| (i * 5 % 239) as u8)
        .collect();
    // SAFETY: a manual-reset event without a name or security attributes, which the handle owns.
    let done =
        unsafe { Handle::from_raw(CreateEventW(core::ptr::null(), 1, 0, core::ptr::null())) };
    let frames = |first: usize, count: usize| {
        let mut held = None;
        for n in first..first + count {
            let input = Input {
                picture: Picture::Texture {
                    input: ids[n % 3],
                    wait: n as u64 + 1,
                },
                timestamp: n as u64,
                force_key: n == 9,
            };
            let ticket = session.encode(&input).unwrap();
            // SAFETY: the event outlives the session.
            unsafe { session.completion_event(ticket, done.as_raw()) }.unwrap();
            context
                .update_texture(&textures[n % 3], &pixels, (bytes * width) as u32)
                .unwrap();
            context.signal(&fence, n as u64 + 1).unwrap();
            context.flush().unwrap();
            if let Some(previous) = held.replace(ticket) {
                drop(session.lock(previous, Duration::from_secs(10)).unwrap());
            }
        }
        if let Some(last) = held {
            drop(session.lock(last, Duration::from_secs(10)).unwrap());
        }
    };
    frames(0, 6);
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.set(true);
    frames(6, 8);
    COUNTING.set(false);
    let allocations = ALLOCATIONS.load(Ordering::Relaxed);
    assert_eq!(
        allocations, 0,
        "{name}: 8 texture frames in {color:?} allocated {allocations} times"
    );
}
