//! `capture`: one display's desktop, duplicated on its adapter and coded live through a session
//! on that adapter's Direct3D 11 device. Each desktop frame is copied on the GPU into a texture
//! the session takes, since the duplication's own texture cannot be shared, and coded at once:
//! the next frame is acquired once the last one's bytes are out, so a slow encoder skips desktop
//! frames rather than queueing them. Each frame's timestamp is the performance counter when it was
//! acquired, which the rate control follows the frame rate by. The duplication hands over a frame
//! only when the desktop changes: while the last frame leaves refinement pending, the capture
//! codes that desktop frame again whenever a frame interval passes without a new one, so a still
//! desktop is refined within the bitrate (D11, D41). With `serve`, pages follow the stream live.
//! In HDR the desktop is taken in half floats, as Windows composes an HDR one.

use std::time::{Duration, Instant};

use crate::live::Live;

use vp9e::rate::Rate;
use vp9e::runtime::{AnySession, Runtime};
use vp9e::session::{Color, Content, Input, InputId, Picture, SessionParams};
use vp9e_core::header::Profile;
use vp9e_sys::d3d11::{Com, D3d11};
use vp9e_sys::ffi::windows::d3d11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_SHARED, D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, DXGI_FORMAT_B8G8R8A8_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC, ID3D11Texture2D,
};
use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
    ProcessPowerThrottling, SetProcessInformation,
};
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};

/// What to capture and how to code it.
pub(crate) struct CaptureSettings {
    /// The display's GDI name, such as `\\.\DISPLAY2`.
    pub output: String,
    pub runtime: Runtime,
    /// The rate control; its ticks are the performance counter's.
    pub rate: Rate,
    pub profile: Profile,
    pub color: Color,
    pub content: Content,
    pub frames: usize,
    /// The port of 127.0.0.1 to serve the stream on.
    pub serve: Option<u16>,
}

/// One coded frame, and what it cost.
pub(crate) struct CapturedFrame {
    pub bytes: Vec<u8>,
    pub q: u8,
    /// Over the cap, and replaced.
    pub replaced: bool,
    /// The frame's GPU time, every stage, in nanoseconds.
    pub gpu_ns: u64,
    /// From the duplication handing the frame over to its bytes being locked, in nanoseconds.
    pub acquired_ns: u64,
    /// From the desktop's present of the frame to its bytes being locked, in nanoseconds.
    pub presented_ns: u64,
    /// Desktop frames the duplication skipped before this one.
    pub skipped: u32,
    /// The last desktop frame coded again, refinement being pending: its present is when the
    /// capture chose to code it.
    pub resent: bool,
}

/// The capture: its frames, their size, the device that coded them, and the wall time from the
/// first frame to the last one's bytes. Fewer frames than asked if the desktop stopped changing.
pub(crate) struct Captured {
    pub frames: Vec<CapturedFrame>,
    pub width: usize,
    pub height: usize,
    pub device: String,
    pub seconds: f64,
    /// The pages that followed the stream, for their latencies.
    pub live: Option<Live>,
}

/// The performance counter, the clock the duplication stamps presents with.
pub(crate) fn now() -> i64 {
    let mut count = 0;
    // SAFETY: the counter is written; it cannot fail on Windows XP and later.
    unsafe { QueryPerformanceCounter(&mut count) };
    count
}

/// The system timer at a millisecond while the capture runs. While refinement is pending the
/// capture waits at most a frame interval for a new desktop frame, and a wait that times out ends
/// on the system's tick, about 15.6 ms unless the process asks for less: a 17 ms wait for a still
/// desktop lasted 31.5. The request is the process's own. From Windows 11 the system drops it for
/// a process it takes to be out of sight, such as a console without a window of its own, unless
/// the process says it controls that throttling and wants it off; that is merged into the
/// process's power-throttling state, which a set replaces whole, and it stays.
struct TimerResolution;

impl TimerResolution {
    fn raise() -> Self {
        let size = u32::try_from(size_of::<PROCESS_POWER_THROTTLING_STATE>()).unwrap_or(0);
        let mut state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: 0,
            StateMask: 0,
        };
        // SAFETY: this process's pseudo-handle, and a structure of the size given.
        let read = unsafe {
            GetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                (&raw mut state).cast(),
                size,
            )
        };
        if read != 0 {
            state.ControlMask |= PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
            state.StateMask &= !PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
            // SAFETY: as above; a refusal leaves the state as it was.
            unsafe {
                SetProcessInformation(
                    GetCurrentProcess(),
                    ProcessPowerThrottling,
                    (&raw const state).cast(),
                    size,
                )
            };
        }
        // SAFETY: a millisecond is within every system's range; a refusal leaves the resolution.
        unsafe { timeBeginPeriod(1) };
        Self
    }
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        // SAFETY: pairs the request made in `raise`.
        unsafe { timeEndPeriod(1) };
    }
}

/// Captures `settings.frames` frames of the display `settings.output`.
pub(crate) fn capture(settings: &CaptureSettings) -> Result<Captured, String> {
    let _timer = TimerResolution::raise();
    let d3d = |e: vp9e_sys::d3d11::HresultError| format!("Direct3D 11: HRESULT {:#010x}", e.0);
    let d3d11 = D3d11::load().map_err(|e| e.to_string())?;
    let mut found = None;
    let mut names = Vec::new();
    for (adapter, info) in d3d11.adapters().map_err(d3d)? {
        for (output, output_info) in adapter.outputs().map_err(d3d)? {
            if output_info.name == settings.output {
                found = Some((adapter.clone_ref(), output, info));
            }
            names.push(output_info.name);
        }
    }
    let Some((adapter, output, adapter_info)) = found else {
        return Err(format!(
            "no display {}: the displays are {}",
            settings.output,
            names.join(", ")
        ));
    };
    let (device, context) = d3d11.create_device(&adapter).map_err(d3d)?;
    let (format, duplication) = if settings.color == Color::Bt2020Pq {
        // Windows hands a desktop over in a format asked for only to a process that says it is
        // per-monitor DPI aware.
        // SAFETY: the process has no window whose scaling this could change.
        unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        let format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        (format, output.duplicate_in(&device, &[format]))
    } else {
        (DXGI_FORMAT_B8G8R8A8_UNORM, output.duplicate(&device))
    };
    let duplication = duplication.map_err(d3d)?;
    let fence = device.create_shared_fence(0).map_err(d3d)?;

    // The next desktop frame; none once the desktop has not changed for three seconds. A frame
    // the desktop did not present carries only the pointer, and its texture holds no new
    // picture, a black one before the first present: it is passed over.
    let next_frame = || {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Some((texture, info)) = duplication.acquire_frame(1000).map_err(d3d)? {
                // SAFETY: every bit pattern of the union is an integer.
                if unsafe { info.LastPresentTime.QuadPart } != 0 {
                    return Ok(Some((texture, info)));
                }
                drop(texture);
                duplication.release_frame().map_err(d3d)?;
            }
        }
        Ok::<_, String>(None)
    };
    // A new desktop frame within `ms` milliseconds, or none: what the capture waits for, while
    // refinement is pending, before it codes its last frame again.
    let fresh_frame = |ms: u32| {
        if let Some((texture, info)) = duplication.acquire_frame(ms).map_err(d3d)? {
            // SAFETY: every bit pattern of the union is an integer.
            if unsafe { info.LastPresentTime.QuadPart } != 0 {
                return Ok(Some((texture, info)));
            }
            drop(texture);
            duplication.release_frame().map_err(d3d)?;
        }
        Ok::<_, String>(None)
    };
    // The first frame tells the desktop's size.
    let first = next_frame()?.ok_or(format!(
        "the desktop of {} has not changed for three seconds",
        settings.output
    ))?;
    let desc = first.0.desc().map_err(d3d)?;
    let (width, height) = (desc.Width as usize, desc.Height as usize);
    let mut frequency = 0;
    // SAFETY: the frequency is written; it cannot fail on Windows XP and later.
    unsafe { QueryPerformanceFrequency(&mut frequency) };
    let rate = Rate {
        ticks_per_second: u64::try_from(frequency).unwrap_or(0),
        ..settings.rate
    };
    let params = SessionParams {
        profile: settings.profile,
        color: settings.color,
        content: settings.content,
        ..SessionParams::new(width, height, rate)
    };
    // SAFETY: the device and the fence are on the display's adapter, the fence created shared.
    let session = unsafe {
        AnySession::open_d3d11(
            settings.runtime,
            device.as_ptr().cast(),
            fence.as_ptr().cast(),
            params,
        )
    }
    .map_err(|e| format!("{}: {e}", adapter_info.name()))?;
    let mut live = settings
        .serve
        .map(|port| Live::start(port, frequency, width, height, session.codec()))
        .transpose()?;
    let shared = D3D11_TEXTURE2D_DESC {
        Width: desc.Width,
        Height: desc.Height,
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
    // Two textures in turn: one frame is coded at a time, the next copied meanwhile.
    let textures: Vec<Com<ID3D11Texture2D>> = (0..2)
        .map(|_| device.create_texture(&shared, None))
        .collect::<Result<_, _>>()
        .map_err(d3d)?;
    let inputs: Vec<InputId> = textures
        .iter()
        // SAFETY: the textures are on the session's adapter.
        .map(|t| unsafe { session.register_input(t.as_ptr().cast()) })
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;

    let ns = |ticks: i64| {
        u64::try_from(i128::from(ticks) * 1_000_000_000 / i128::from(frequency.max(1))).unwrap_or(0)
    };
    // A frame interval at the session's starting rate, rounded up to whole milliseconds.
    let (num, den) = settings.rate.frame_rate;
    let interval = u32::try_from((1000 * u64::from(den)).div_ceil(u64::from(num.max(1))))
        .unwrap_or(1000)
        .max(1);
    let mut frames = Vec::with_capacity(settings.frames);
    let mut next = Some(first);
    // The texture of the last desktop frame, the fence's last value, and whether the last frame
    // left refinement pending.
    let (mut k, mut value, mut pending) = (textures.len() - 1, 0u64, false);
    let start = now();
    for _ in 0..settings.frames {
        let desktop = match next.take() {
            Some(frame) => Some(frame),
            None if pending => fresh_frame(interval)?,
            None => match next_frame()? {
                Some(frame) => Some(frame),
                // The desktop stopped changing and nothing is left to refine: the capture ends.
                None => break,
            },
        };
        let acquired = now();
        let resent = desktop.is_none();
        let (presented, skipped, wait) = match desktop {
            Some((texture, info)) => {
                k = (k + 1) % textures.len();
                value += 1;
                context.copy_texture(&textures[k], &texture).map_err(d3d)?;
                drop(texture);
                duplication.release_frame().map_err(d3d)?;
                context.signal(&fence, value).map_err(d3d)?;
                context.flush().map_err(d3d)?;
                // SAFETY: every bit pattern of the union is an integer.
                let presented = unsafe { info.LastPresentTime.QuadPart };
                (presented, info.AccumulatedFrames.saturating_sub(1), value)
            }
            // The last desktop frame, its texture as it was and its fence passed already.
            None => (acquired, 0, 0),
        };
        let input = Input {
            picture: Picture::Texture {
                input: inputs[k],
                wait,
            },
            timestamp: u64::try_from(acquired).unwrap_or(0),
            // A page that joins starts at a key frame.
            force_key: live.as_mut().is_some_and(Live::wants_key),
        };
        let ticket = session.encode(&input).map_err(|e| e.to_string())?;
        let locked = session
            .lock_raw(ticket, Duration::MAX)
            .map_err(|e| e.to_string())?;
        let done = now();
        // SAFETY: the frame stays locked until it is unlocked below.
        let bytes = unsafe { &*locked.bytes }.to_vec();
        session.unlock(ticket).map_err(|e| e.to_string())?;
        let t = locked.info.times;
        pending = locked.info.refinement_pending;
        if let Some(live) = &mut live {
            live.send(&bytes, locked.info.key, presented, done);
        }
        frames.push(CapturedFrame {
            bytes,
            q: locked.info.base_q_idx,
            replaced: locked.info.replaced,
            gpu_ns: t.convert + t.detect + t.search + t.code + t.filter + t.entropy,
            acquired_ns: ns(done - acquired),
            presented_ns: ns(done - presented),
            skipped,
            resent,
        });
    }
    let seconds = ns(now() - start) as f64 / 1e9;
    for input in inputs {
        session.unregister_input(input).map_err(|e| e.to_string())?;
    }
    Ok(Captured {
        frames,
        width,
        height,
        device: session.device_name().to_owned(),
        seconds,
        live,
    })
}
