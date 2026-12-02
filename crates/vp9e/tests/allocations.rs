//! The session's per-frame path takes nothing from the heap. Once a session has coded a few
//! frames, so that the runtime keeps a batch's resources for each frame in flight, encoding and
//! locking more frames allocates nothing on the calling thread: P frames, a key frame asked for,
//! NV12 and BGRA pictures, two frames in flight, on every runtime.

#![cfg(windows)]
#![allow(clippy::cast_possible_truncation)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use vp9e::session::{Input, Picture, Session, SessionParams};
use vp9e_gpu::Gpu;
use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::VulkanInstance;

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
    frames_allocate_nothing(CudaDevice::open(0).unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn vulkan_frames_allocate_nothing() {
    let instance = VulkanInstance::new().unwrap();
    for device in instance.physical_devices().unwrap() {
        frames_allocate_nothing(instance.open(device).unwrap());
    }
}

fn frames_allocate_nothing<G: Gpu>(gpu: G) {
    let (width, height) = (352, 288);
    let session = Session::new(
        gpu,
        SessionParams {
            width,
            height,
            base_q_idx: 100,
            frames_in_flight: 2,
            readback: false,
        },
    )
    .unwrap();
    let name = session.gpu().name().to_owned();
    let luma: Vec<u8> = (0..width * height).map(|i| (i * 7 % 251) as u8).collect();
    let uv: Vec<u8> = (0..width * height / 2)
        .map(|i| (i * 3 % 241) as u8)
        .collect();
    let bgra: Vec<u8> = (0..4 * width * height)
        .map(|i| (i * 5 % 239) as u8)
        .collect();
    // Two frames in flight, each locked after the next is encoded; a key frame at 9, BGRA at 6
    // and 10.
    let frames = |first: u64, count: u64| {
        let mut held = None;
        for n in first..first + count {
            let picture = if n % 4 == 2 {
                Picture::Bgra {
                    pixels: &bgra,
                    pitch: 4 * width,
                }
            } else {
                Picture::Nv12 {
                    luma: &luma,
                    luma_pitch: width,
                    uv: &uv,
                    uv_pitch: width,
                }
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
        "{name}: 8 frames allocated {allocations} times"
    );
}
