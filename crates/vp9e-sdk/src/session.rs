//! Sessions: what a device can do, create and destroy, encode, lock and unlock.
//!
//! Every structure the caller passes starts with its `size`, which must be this library's
//! `sizeof` exactly. Values the header names by `#define`s cross as plain integers, so that one
//! out of range is an argument to refuse rather than an invalid Rust enum. Each function's
//! documentation, which the header carries, states what its pointers must point to.

#![allow(non_camel_case_types)]
#![expect(
    clippy::missing_safety_doc,
    reason = "the header's readers get each pointer's contract in the function's own words"
)]

use std::ffi::{c_char, c_void};
use std::io::Write as _;
use std::ptr::null_mut;
use std::time::Duration;

use api::rate::{
    DEFAULT_MIN_Q, DEFAULT_MIN_Q_10, DEFAULT_MIN_Q_HDR, Rate, RateChange, RateMode, Vbv,
};
use api::runtime::{AnySession, Runtime, devices};
use api::session::{
    Color, Content, Error, FrameInfo, Input, InputId, MAX_DIMENSION, MAX_FRAMES_IN_FLIGHT, Picture,
    Preset, Profile, SessionParams, StageTimes, Ticket, Tuning,
};

use crate::{Failure, call, guard, vp9e_status};

/// A GPU runtime: a `VP9E_RUNTIME_` value.
pub type vp9e_runtime = u32;

/// CUDA, on NVIDIA's devices.
pub const VP9E_RUNTIME_CUDA: vp9e_runtime = 1;

/// Vulkan, on any device.
pub const VP9E_RUNTIME_VULKAN: vp9e_runtime = 2;

/// How a session's frames get their quantizer: a `VP9E_RATE_` value.
pub type vp9e_rate_mode = u32;

/// Every frame at `base_q_idx`, unless the size cap needs a coarser one.
pub const VP9E_RATE_CONSTANT_Q: vp9e_rate_mode = 1;

/// A constant bitrate, `bitrate` bits per second: libvpx's one-pass CBR.
pub const VP9E_RATE_CBR: vp9e_rate_mode = 2;

/// The unit of a VBV's size and fullness: a `VP9E_VBV_` value.
pub type vp9e_vbv_unit = u32;

/// Frames at the frame rate the session was last given.
pub const VP9E_VBV_FRAMES: vp9e_vbv_unit = 0;

/// Milliseconds.
pub const VP9E_VBV_MILLISECONDS: vp9e_vbv_unit = 1;

/// Speed against quality, NVENC's way: a `VP9E_PRESET_` value. P1 to P3 search motion less deeply
/// than P4, the default, for speed; P5 to P7 code as P4 does for now.
pub type vp9e_preset = u32;

/// The default preset, P4.
pub const VP9E_PRESET_DEFAULT: vp9e_preset = 0;

/// The fastest preset.
pub const VP9E_PRESET_P1: vp9e_preset = 1;
pub const VP9E_PRESET_P2: vp9e_preset = 2;
pub const VP9E_PRESET_P3: vp9e_preset = 3;
pub const VP9E_PRESET_P4: vp9e_preset = 4;
pub const VP9E_PRESET_P5: vp9e_preset = 5;
pub const VP9E_PRESET_P6: vp9e_preset = 6;

/// The best preset.
pub const VP9E_PRESET_P7: vp9e_preset = 7;

/// The latency a session is tuned for: a `VP9E_TUNING_` value. Tunings change nothing yet.
pub type vp9e_tuning = u32;

/// Ultra-low latency, the default.
pub const VP9E_TUNING_ULTRA_LOW_LATENCY: vp9e_tuning = 0;

/// Low latency.
pub const VP9E_TUNING_LOW_LATENCY: vp9e_tuning = 1;

/// What the frames show: a `VP9E_CONTENT_` value.
pub type vp9e_content = u32;

/// Games and video, the default.
pub const VP9E_CONTENT_DEFAULT: vp9e_content = 0;

/// Screen content, which takes libvpx's rate control for screen content, and codes new content in
/// the block sizes and transforms that cost least.
pub const VP9E_CONTENT_SCREEN: vp9e_content = 1;

/// The colour of a session's frames: a `VP9E_COLOR_` value.
pub type vp9e_color = u32;

/// SDR: BT.709, limited range. The default.
pub const VP9E_COLOR_BT709: vp9e_color = 0;

/// HDR, of 10-bit samples: BT.2020 with PQ (SMPTE ST 2084), limited range, as HDR10 has it. A
/// screen in SDR shows such a stream dim or washed out: send its viewer one in SDR.
pub const VP9E_COLOR_BT2020_PQ: vp9e_color = 1;

/// The room `vp9e_get_codec_string` asks for, the terminating NUL included.
pub const VP9E_CODEC_STRING_SIZE: usize = 29;

/// A picture format: a `VP9E_FORMAT_` value. A session takes those of its bit depth and colour.
pub type vp9e_format = u32;

/// NV12: `planes[0]` holds `height` rows of `width` luma samples; `planes[1]` holds
/// `(height + 1) / 2` rows of `(width + 1) / 2` interleaved U and V sample pairs. 8-bit sessions.
pub const VP9E_FORMAT_NV12: vp9e_format = 1;

/// BGRA8: `planes[0]` holds `height` rows of `width` pixels, 4 bytes each, coded in BT.709 studio
/// range. `planes[1]` is not read. 8-bit sessions.
pub const VP9E_FORMAT_BGRA: vp9e_format = 2;

/// A Direct3D 11 texture registered with the session (`vp9e_register_input`): `input` names it,
/// coded as the pictures of its format are. The planes and pitches are not read.
pub const VP9E_FORMAT_D3D11_TEXTURE: vp9e_format = 3;

/// P010: NV12's planes with samples of 16 bits, little-endian, whose upper ten bits count, in the
/// session's colour. 10-bit sessions, at the frame size: it is not scaled down.
pub const VP9E_FORMAT_P010: vp9e_format = 4;

/// Half floats, `DXGI_FORMAT_R16G16B16A16_FLOAT` in scRGB, what Windows gives an HDR desktop in:
/// `planes[0]` holds `height` rows of `width` pixels, 8 bytes each, of linear red, green, blue and
/// alpha in BT.709's primaries, 1.0 at 80 nits, negative where a colour lies outside them. Light
/// past 10,000 nits is held to them. `planes[1]` is not read. HDR sessions.
pub const VP9E_FORMAT_RGBA16F: vp9e_format = 5;

/// HDR10, `DXGI_FORMAT_R10G10B10A2_UNORM` in BT.2020 with PQ: `planes[0]` holds `height` rows of
/// `width` pixels, 4 bytes each, red in the lowest ten bits. `planes[1]` is not read. HDR sessions.
pub const VP9E_FORMAT_RGB10A2: vp9e_format = 6;

/// `vp9e_encode_params.flags`: code the frame as a key frame.
pub const VP9E_ENCODE_FORCE_KEY: u32 = 1;

/// `vp9e_output.flags`: the frame is a key frame.
pub const VP9E_FRAME_KEY: u32 = 1;

/// `vp9e_output.flags`: the frame came out over the session's cap on frame size
/// (`max_frame_percent`, `max_frame_bytes`) or past the encoder's room for one, and its bytes are
/// its replacement: a frame that shows the previous one again, or, for a key frame, a flat grey
/// key frame. The rest of the output describes the frame as coded.
pub const VP9E_FRAME_REPLACED: u32 = 2;

/// `vp9e_output.flags`: the frame left something to gain from the same picture: encoding it again
/// refines it within the bitrate. An application that encodes only pictures that changed encodes
/// its last one again, about a frame interval later, while this holds. Every key frame and
/// replaced frame sets it.
pub const VP9E_FRAME_REFINEMENT_PENDING: u32 = 4;

/// `vp9e_output.flags`: the frame came out over one and a half times the VBV and was coded again,
/// at a coarser quantizer, when it was locked (`vp9e_lock_output`). `times` holds its attempts'
/// together.
pub const VP9E_FRAME_CODED_AGAIN: u32 = 8;

/// A timeout that waits as long as it takes.
pub const VP9E_INFINITE: u32 = u32::MAX;

/// What a device can do.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct vp9e_caps {
    /// `sizeof(vp9e_caps)`, set by the caller.
    pub size: u32,
    /// The largest frame width and height a session takes.
    pub max_width: u32,
    pub max_height: u32,
    /// The most frames a session keeps in flight.
    pub max_frames_in_flight: u32,
    /// The device's name, NUL-terminated UTF-8, cut short at a whole character to fit.
    pub device_name: [c_char; 256],
}

/// A session's parameters. The bitrate, the frame rate and the VBV may change while it runs
/// (`vp9e_reconfigure`); the rest is fixed for its life.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct vp9e_session_params {
    /// `sizeof(vp9e_session_params)`.
    pub size: u32,
    pub runtime: vp9e_runtime,
    /// The device, numbered from 0 among the runtime's as `vp9e_query_caps` numbers them.
    pub device: u32,
    /// The frame size, from 1 to the device's `max_width` and `max_height`.
    pub width: u32,
    pub height: u32,
    /// The size of the pictures `vp9e_encode` takes, where larger than the frame size, up to the
    /// device's `max_width` and `max_height`: each is scaled down to the frame size on the GPU
    /// before it is converted, by area averaging (each pixel the mean of the input's over the
    /// area it covers; NV12's luma and chroma planes apart, an HDR picture by its light). Zero is
    /// the frame's width or height.
    pub input_width: u32,
    pub input_height: u32,
    /// How frames get their quantizer.
    pub rate_mode: vp9e_rate_mode,
    /// `VP9E_RATE_CONSTANT_Q`: every frame's quantizer index, 1 to 255.
    pub base_q_idx: u32,
    /// `VP9E_RATE_CBR`: the bitrate, in bits per second.
    pub bitrate: u32,
    /// The frame rate a bitrate is shared out by, to start with, in frames per second:
    /// `frame_rate_num / frame_rate_den`; 0 / 0 is 60.
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    /// Ticks per second of `vp9e_encode_params.timestamp`, by which the rate control follows the
    /// frame rate from there; zero when the timestamps carry no time, and the rate stays.
    pub timestamp_frequency: u64,
    /// The VBV: its size, and its fullness at the start, in `vbv_unit`. A zero size is one frame,
    /// and a zero fullness is full.
    pub vbv_unit: vp9e_vbv_unit,
    pub vbv_size: u32,
    pub vbv_initial: u32,
    /// The best and worst quantizer index a bitrate may choose, 1 to 255. A zero best is 40, for
    /// 10-bit samples 46 and in HDR 24, or the worst if that is finer, and a zero worst is 255.
    /// Refinement of a still picture stops at the best.
    pub min_q: u32,
    pub max_q: u32,
    /// The largest frame: the smaller of this percentage of the raw 4:2:0 picture and this many
    /// bytes; zero is 75% and 6,000,000 bytes, under every hardware decoder's limit found. A
    /// frame that would be larger is replaced (`VP9E_FRAME_REPLACED`), and so is one the
    /// encoder has no room to code, about 30% of the raw picture from 640x360 up.
    pub max_frame_percent: u32,
    pub max_frame_bytes: u64,
    pub preset: vp9e_preset,
    pub tuning: vp9e_tuning,
    pub content: vp9e_content,
    /// How many frames may be encoded and not yet unlocked at once, from 2 to the device's
    /// `max_frames_in_flight`.
    pub frames_in_flight: u32,
    /// The application's `ID3D11Device`, or null. A session made on one opens the device of
    /// `runtime` that it runs on, found by its adapter, whatever `device` says. It then takes
    /// registered textures as inputs, and its frames set completion events.
    pub d3d11_device: *mut c_void,
    /// The application's `ID3D11Fence`, or null: created shared, on the same adapter, and
    /// signalled once a texture input holds its picture (`vp9e_encode_params.wait_value`).
    pub d3d11_fence: *mut c_void,
    /// The bits of a frame's samples: 8, VP9's profile 0, or 10, its profile 2. Zero is 8, or 10 in
    /// HDR, which has no other.
    pub bit_depth: u32,
    pub color: vp9e_color,
}

/// What `vp9e_reconfigure` changes. Zero fields keep what the session has.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct vp9e_rate_change {
    /// `sizeof(vp9e_rate_change)`.
    pub size: u32,
    /// The bitrate, in bits per second.
    pub bitrate: u32,
    /// The frame rate, in frames per second: `frame_rate_num / frame_rate_den`, from which the
    /// rate control goes on following timestamps that carry time.
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    /// The VBV's size, in `vbv_unit`, which is read only with one. Changed before the first frame,
    /// the VBV starts full.
    pub vbv_unit: vp9e_vbv_unit,
    pub vbv_size: u32,
}

/// A frame to encode: a picture of the session's size, in host memory or a registered texture.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct vp9e_encode_params {
    /// `sizeof(vp9e_encode_params)`.
    pub size: u32,
    /// `VP9E_ENCODE_` flags.
    pub flags: u32,
    /// The application's time for the frame, given back with its output. In ticks of the session's
    /// `timestamp_frequency`, when that is set: the rate control follows the frame rate by it.
    pub timestamp: u64,
    pub format: vp9e_format,
    /// `VP9E_FORMAT_D3D11_TEXTURE`: the registered input.
    pub input: u32,
    /// The picture's planes, as its format lays them out, at the session's input size, and the
    /// bytes from the start of each row of a plane to the next. The last row of a plane need only
    /// be as long as its samples. The planes are read during the call only.
    pub planes: [*const u8; 2],
    pub pitches: [usize; 2],
    /// `VP9E_FORMAT_D3D11_TEXTURE`: the value of the session's `d3d11_fence` to wait for, on the
    /// GPU, before reading the texture; zero waits for nothing. The texture stays in use until the
    /// frame is done.
    pub wait_value: u64,
}

/// GPU time of each stage of a frame, in nanoseconds.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct vp9e_stage_times {
    /// The picture's conversion into the source.
    pub convert_ns: u64,
    /// The search for unchanged superblocks, and any copy of a frame kept for recovery.
    pub detect_ns: u64,
    /// The motion search.
    pub search_ns: u64,
    /// Mode decision, prediction and residual coding.
    pub code_ns: u64,
    /// The loop filter.
    pub filter_ns: u64,
    /// Entropy coding and gathering the tiles.
    pub entropy_ns: u64,
}

/// An encoded frame, locked in the session until `vp9e_unlock_output`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct vp9e_output {
    /// `sizeof(vp9e_output)`, set by the caller.
    pub size: u32,
    /// `VP9E_FRAME_` flags.
    pub flags: u32,
    pub ticket: u64,
    /// The ticket of the frame this one predicts from, which a decoder must have decoded first:
    /// the one before it, an older one after lost frames (`vp9e_invalidate_frames`), or, for a
    /// key frame, its own.
    pub reference: u64,
    /// The input's timestamp.
    pub timestamp: u64,
    /// The frame, as a decoder takes it: `length` bytes in the session's memory, which stay until
    /// the frame is unlocked or the session destroyed.
    pub data: *const u8,
    pub length: usize,
    /// The frame's quantizer index.
    pub base_q_idx: u32,
    pub times: vp9e_stage_times,
}

/// An encoding session on one GPU. Its functions may be called from any thread, and from several
/// at once: `vp9e_encode` on one, say, and `vp9e_lock_output` on another.
#[derive(Debug)]
pub struct vp9e_session(AnySession);

/// The session is shared between the threads that call its functions.
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<AnySession>();
};

/// Checks a structure the caller passes: `pointer` is not null, and its `size`, its first field,
/// is `T`'s. Gives the size.
///
/// # Safety
///
/// A non-null `pointer` points to a `T` whose `size` is set, the rest maybe not yet.
unsafe fn sized<T>(pointer: *const T, name: &'static str) -> Result<u32, Failure> {
    if pointer.is_null() {
        return Err(Failure::Null(name));
    }
    // SAFETY: every structure of the ABI starts with its size, a u32.
    let size = unsafe { pointer.cast::<u32>().read() };
    if usize::try_from(size) != Ok(size_of::<T>()) {
        return Err(Failure::Size(name, size, size_of::<T>()));
    }
    Ok(size)
}

/// The session behind a handle.
///
/// # Safety
///
/// A non-null `session` came from `vp9e_session_create` and is not yet destroyed.
unsafe fn session_of<'a>(session: *mut vp9e_session) -> Result<&'a AnySession, Failure> {
    // SAFETY: as the caller promises.
    let session = unsafe { session.as_ref() }.ok_or(Failure::Null("session"))?;
    Ok(&session.0)
}

fn runtime_of(runtime: vp9e_runtime) -> Result<Runtime, Failure> {
    match runtime {
        VP9E_RUNTIME_CUDA => Ok(Runtime::Cuda),
        VP9E_RUNTIME_VULKAN => Ok(Runtime::Vulkan),
        _ => Err(Failure::Invalid("the runtime is not a VP9E_RUNTIME_ value")),
    }
}

/// The VBV of `size` and `initial` fullness in `unit`: full without a fullness, and one frame
/// without a size. `None` if the unit is not a `VP9E_VBV_` value.
fn vbv(unit: vp9e_vbv_unit, size: u32, initial: u32) -> Option<Vbv> {
    let initial = match initial {
        0 => size,
        initial => initial,
    };
    match unit {
        _ if size == 0 => Some(Vbv::ONE_FRAME),
        VP9E_VBV_FRAMES => Some(Vbv::Frames { size, initial }),
        VP9E_VBV_MILLISECONDS => Some(Vbv::Millis { size, initial }),
        _ => None,
    }
}

/// The session parameters `params` gives, but for the device.
fn session_params(params: &vp9e_session_params) -> Result<SessionParams, Failure> {
    let q = |value: u32, unset: u8| match value {
        0 => Ok(unset),
        q => u8::try_from(q).map_err(|_| Failure::from(Error::InvalidParams)),
    };
    let mode = match params.rate_mode {
        VP9E_RATE_CONSTANT_Q => {
            RateMode::ConstantQ(u8::try_from(params.base_q_idx).map_err(|_| Error::InvalidParams)?)
        }
        VP9E_RATE_CBR => RateMode::Cbr {
            bitrate: params.bitrate,
        },
        _ => {
            return Err(Failure::Invalid(
                "params->rate_mode is not a VP9E_RATE_ value",
            ));
        }
    };
    let vbv = vbv(params.vbv_unit, params.vbv_size, params.vbv_initial).ok_or(Failure::Invalid(
        "params->vbv_unit is not a VP9E_VBV_ value",
    ))?;
    let preset = match params.preset {
        VP9E_PRESET_P1 => Preset::P1,
        VP9E_PRESET_P2 => Preset::P2,
        VP9E_PRESET_P3 => Preset::P3,
        VP9E_PRESET_DEFAULT | VP9E_PRESET_P4 => Preset::P4,
        VP9E_PRESET_P5 => Preset::P5,
        VP9E_PRESET_P6 => Preset::P6,
        VP9E_PRESET_P7 => Preset::P7,
        _ => {
            return Err(Failure::Invalid(
                "params->preset is not a VP9E_PRESET_ value",
            ));
        }
    };
    let tuning = match params.tuning {
        VP9E_TUNING_ULTRA_LOW_LATENCY => Tuning::UltraLowLatency,
        VP9E_TUNING_LOW_LATENCY => Tuning::LowLatency,
        _ => {
            return Err(Failure::Invalid(
                "params->tuning is not a VP9E_TUNING_ value",
            ));
        }
    };
    let content = match params.content {
        VP9E_CONTENT_DEFAULT => Content::Default,
        VP9E_CONTENT_SCREEN => Content::Screen,
        _ => {
            return Err(Failure::Invalid(
                "params->content is not a VP9E_CONTENT_ value",
            ));
        }
    };
    let color = match params.color {
        VP9E_COLOR_BT709 => Color::Bt709,
        VP9E_COLOR_BT2020_PQ => Color::Bt2020Pq,
        _ => {
            return Err(Failure::Invalid("params->color is not a VP9E_COLOR_ value"));
        }
    };
    let (profile, min_q) = match (params.bit_depth, color) {
        (0 | 8, Color::Bt709) => (Profile::Zero, DEFAULT_MIN_Q),
        (10, Color::Bt709) => (Profile::Two, DEFAULT_MIN_Q_10),
        (0 | 10, Color::Bt2020Pq) => (Profile::Two, DEFAULT_MIN_Q_HDR),
        _ => {
            return Err(Failure::Invalid(
                "params->bit_depth is not 8 or 10, or not 10 in HDR",
            ));
        }
    };
    let rate = Rate {
        mode,
        frame_rate: match (params.frame_rate_num, params.frame_rate_den) {
            (0, 0) => (60, 1),
            rate => rate,
        },
        ticks_per_second: params.timestamp_frequency,
        vbv,
        q_range: {
            let worst = q(params.max_q, 255)?;
            (q(params.min_q, min_q.min(worst))?, worst)
        },
        max_frame_percent: match params.max_frame_percent {
            0 => 75,
            percent => percent,
        },
        max_frame_bytes: match params.max_frame_bytes {
            0 => 6_000_000,
            bytes => bytes,
        },
    };
    let (width, height) = (index(params.width), index(params.height));
    let input = |value: u32, frame: usize| match value {
        0 => frame,
        value => index(value),
    };
    let input_size = (
        input(params.input_width, width),
        input(params.input_height, height),
    );
    Ok(SessionParams {
        profile,
        color,
        preset,
        tuning,
        content,
        frames_in_flight: index(params.frames_in_flight),
        input_size: (input_size != (width, height)).then_some(input_size),
        ..SessionParams::new(width, height, rate)
    })
}

/// A 32-bit count or index as a `usize`.
fn index(n: u32) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// A `usize` limit as a 32-bit field.
fn field(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Describes device `device` of `runtime` in `*caps`, whose `size` the caller sets. Devices are
/// numbered from 0, and the first number past the last gives `VP9E_ERROR_NO_DEVICE`, as does
/// every number on a runtime whose driver is not installed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_query_caps(
    runtime: vp9e_runtime,
    device: u32,
    caps: *mut vp9e_caps,
) -> vp9e_status {
    call("vp9e_query_caps", || {
        // SAFETY: as the caller promises.
        let size = unsafe { sized(caps, "caps") }?;
        let listed = devices(runtime_of(runtime)?)?;
        let name = &listed.get(index(device)).ok_or(Error::NoDevice)?.name;
        let mut device_name = [0; 256];
        let mut end = name.len().min(device_name.len() - 1);
        while !name.is_char_boundary(end) {
            end -= 1;
        }
        for (to, from) in device_name.iter_mut().zip(name.bytes().take(end)) {
            *to = c_char::from_ne_bytes([from]);
        }
        // SAFETY: `sized` checked the pointer.
        unsafe {
            caps.write(vp9e_caps {
                size,
                max_width: field(MAX_DIMENSION),
                max_height: field(MAX_DIMENSION),
                max_frames_in_flight: field(MAX_FRAMES_IN_FLIGHT),
                device_name,
            });
        }
        Ok(())
    })
}

/// Opens device `params->device` of `params->runtime` and a session on it, allocating everything
/// the session will need, and writes its handle to `*session`: null on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_session_create(
    params: *const vp9e_session_params,
    session: *mut *mut vp9e_session,
) -> vp9e_status {
    call("vp9e_session_create", || {
        if session.is_null() {
            return Err(Failure::Null("session"));
        }
        // SAFETY: as the caller promises.
        unsafe { session.write(null_mut()) };
        // SAFETY: as the caller promises.
        unsafe { sized(params, "params") }?;
        // SAFETY: `sized` checked the pointer, and the caller filled the structure.
        let params = unsafe { &*params };
        let runtime = runtime_of(params.runtime)?;
        let session_params = session_params(params)?;
        let opened = if params.d3d11_device.is_null() {
            AnySession::open(runtime, index(params.device), session_params)?
        } else {
            // SAFETY: the caller's device and fence, as the structure says they must be.
            unsafe {
                AnySession::open_d3d11(
                    runtime,
                    params.d3d11_device,
                    params.d3d11_fence,
                    session_params,
                )
            }?
        };
        let handle = Box::into_raw(Box::new(vp9e_session(opened)));
        // SAFETY: as the caller promises.
        unsafe { session.write(handle) };
        Ok(())
    })
}

/// Destroys a session from `vp9e_session_create`, after waiting for its frames in flight. Neither
/// the handle nor its locked frames' bytes may be used again. A null session is ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_session_destroy(session: *mut vp9e_session) {
    let destroy = || {
        if !session.is_null() {
            // SAFETY: as the caller promises.
            drop(unsafe { Box::from_raw(session) });
        }
    };
    guard((), std::panic::AssertUnwindSafe(destroy));
}

/// Changes the session's bitrate, frame rate or VBV, whichever `*change` gives, from the next frame
/// encoded on and without a key frame: an application calls it when its link's bandwidth changes,
/// as often as it likes. A VBV in frames keeps its frames, at the new rates. A session at a
/// constant quantizer has none of these to change (`VP9E_ERROR_INVALID_ARGUMENT`). A change that
/// fails leaves the session as it was.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_reconfigure(
    session: *mut vp9e_session,
    change: *const vp9e_rate_change,
) -> vp9e_status {
    call("vp9e_reconfigure", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        // SAFETY: as the caller promises.
        unsafe { sized(change, "change") }?;
        // SAFETY: `sized` checked the pointer, and the caller filled the structure.
        let change = unsafe { &*change };
        session.reconfigure(&RateChange {
            bitrate: (change.bitrate != 0).then_some(change.bitrate),
            frame_rate: match (change.frame_rate_num, change.frame_rate_den) {
                (0, 0) => None,
                rate => Some(rate),
            },
            vbv: match change.vbv_size {
                0 => None,
                size => Some(vbv(change.vbv_unit, size, size).ok_or(Failure::Invalid(
                    "change->vbv_unit is not a VP9E_VBV_ value",
                ))?),
            },
        })?;
        Ok(())
    })
}

/// Writes the codec string of the session's stream to `codec`, `size` bytes of room, at least
/// `VP9E_CODEC_STRING_SIZE`: what a viewer configures its decoder with (`VideoDecoderConfig.codec`
/// in WebCodecs), such as `vp09.02.41.10.00.09.16.09.00`. It names the profile, the level, the bit
/// depth and the colour, NUL-terminated. A stream itself names only its colour's matrix, and Chrome
/// takes the rest from the string. The level is the first that holds the frame size and the rates
/// the session has now.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_get_codec_string(
    session: *mut vp9e_session,
    codec: *mut c_char,
    size: usize,
) -> vp9e_status {
    call("vp9e_get_codec_string", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        if codec.is_null() {
            return Err(Failure::Null("codec"));
        }
        if size < VP9E_CODEC_STRING_SIZE {
            return Err(Failure::Invalid("size is under VP9E_CODEC_STRING_SIZE"));
        }
        // All but the last byte, which stays zero and ends the string.
        let mut text = [0; VP9E_CODEC_STRING_SIZE];
        let mut room = text.split_last_mut().map_or(&mut [][..], |(_, room)| room);
        write!(room, "{}", session.codec())
            .map_err(|_| Failure::Invalid("the codec string has no room"))?;
        // SAFETY: the caller's room is at least the string's.
        unsafe { codec.cast::<[u8; VP9E_CODEC_STRING_SIZE]>().write(text) };
        Ok(())
    })
}

/// Tells the session that the viewer has none of the frames `first` to `last`, by their tickets:
/// they were lost, or not decoded for want of one that was. The next frame then predicts from an
/// older one that the viewer has, if the session still keeps one, and is a key frame if not: the
/// session keeps some frames of the last 48 or more. An application that encodes only pictures
/// that changed encodes its last one again for it.
///
/// A viewer tells by a frame's `reference`, sent along with it, whether it can decode the frame.
/// `first` is the first frame it lacks, and `last` the newest it has seen or missed. Frames already
/// encoded still come out, and the same report again, while the frame that recovers is on its way,
/// changes nothing. A frame not yet encoded is `VP9E_ERROR_UNKNOWN_TICKET`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_invalidate_frames(
    session: *mut vp9e_session,
    first: u64,
    last: u64,
) -> vp9e_status {
    call("vp9e_invalidate_frames", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        session.invalidate(Ticket(first), Ticket(last))?;
        Ok(())
    })
}

/// The picture `params` points at, each plane's slice as long as the rows of a `width` by `height`
/// picture reach at its pitch.
///
/// # Safety
///
/// The planes the format reads hold their rows, readable for the slices' life.
unsafe fn picture<'a>(
    params: &vp9e_encode_params,
    width: usize,
    height: usize,
) -> Result<Picture<'a>, Failure> {
    let [first, second] = params.planes;
    let [first_pitch, second_pitch] = params.pitches;
    match params.format {
        VP9E_FORMAT_NV12 => Ok(Picture::Nv12 {
            // SAFETY: as the caller promises.
            luma: unsafe { plane(first, first_pitch, height, width, "params->planes[0]") }?,
            luma_pitch: first_pitch,
            // SAFETY: as the caller promises.
            uv: unsafe {
                let (rows, row_bytes) = (height.div_ceil(2), 2 * width.div_ceil(2));
                plane(second, second_pitch, rows, row_bytes, "params->planes[1]")
            }?,
            uv_pitch: second_pitch,
        }),
        VP9E_FORMAT_BGRA => Ok(Picture::Bgra {
            // SAFETY: as the caller promises.
            pixels: unsafe { plane(first, first_pitch, height, 4 * width, "params->planes[0]") }?,
            pitch: first_pitch,
        }),
        VP9E_FORMAT_P010 => Ok(Picture::P010 {
            // SAFETY: as the caller promises.
            luma: unsafe { plane(first, first_pitch, height, 2 * width, "params->planes[0]") }?,
            luma_pitch: first_pitch,
            // SAFETY: as the caller promises.
            uv: unsafe {
                let (rows, row_bytes) = (height.div_ceil(2), 4 * width.div_ceil(2));
                plane(second, second_pitch, rows, row_bytes, "params->planes[1]")
            }?,
            uv_pitch: second_pitch,
        }),
        VP9E_FORMAT_RGBA16F => Ok(Picture::Rgba16f {
            // SAFETY: as the caller promises.
            pixels: unsafe { plane(first, first_pitch, height, 8 * width, "params->planes[0]") }?,
            pitch: first_pitch,
        }),
        VP9E_FORMAT_RGB10A2 => Ok(Picture::Rgb10a2 {
            // SAFETY: as the caller promises.
            pixels: unsafe { plane(first, first_pitch, height, 4 * width, "params->planes[0]") }?,
            pitch: first_pitch,
        }),
        VP9E_FORMAT_D3D11_TEXTURE => Ok(Picture::Texture {
            input: InputId(params.input),
            wait: params.wait_value,
        }),
        _ => Err(Failure::Invalid(
            "params->format is not a VP9E_FORMAT_ value",
        )),
    }
}

/// A plane of `rows` rows from `data`, `pitch` bytes apart, the last only `row_bytes` long.
///
/// # Safety
///
/// A non-null `data` holds the plane, readable for the slice's life.
unsafe fn plane<'a>(
    data: *const u8,
    pitch: usize,
    rows: usize,
    row_bytes: usize,
    name: &'static str,
) -> Result<&'a [u8], Failure> {
    if data.is_null() {
        return Err(Failure::Null(name));
    }
    let len = pitch
        .checked_mul(rows.saturating_sub(1))
        .and_then(|n| n.checked_add(row_bytes))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or(Failure::Invalid("a plane reaches past the address space"))?;
    // SAFETY: as the caller promises.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

/// Encodes a frame: copies the picture `*params` describes, submits the frame to the GPU, and
/// writes its ticket to `*ticket` at once, without waiting for the GPU. Tickets number frames
/// from 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_encode(
    session: *mut vp9e_session,
    params: *const vp9e_encode_params,
    ticket: *mut u64,
) -> vp9e_status {
    call("vp9e_encode", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        // SAFETY: as the caller promises.
        unsafe { sized(params, "params") }?;
        // SAFETY: `sized` checked the pointer, and the caller filled the structure.
        let params = unsafe { &*params };
        if ticket.is_null() {
            return Err(Failure::Null("ticket"));
        }
        if params.flags & !VP9E_ENCODE_FORCE_KEY != 0 {
            return Err(Failure::Invalid("params->flags holds an unknown flag"));
        }
        let (width, height) = session.params().input();
        // SAFETY: as the caller promises.
        let picture = unsafe { picture(params, width, height) }?;
        let encoded = session.encode(&Input {
            picture,
            timestamp: params.timestamp,
            force_key: params.flags & VP9E_ENCODE_FORCE_KEY != 0,
        })?;
        // SAFETY: as the caller promises.
        unsafe { ticket.write(encoded.0) };
        Ok(())
    })
}

/// Waits up to `timeout_ms` milliseconds for the frame of `ticket`, then locks it and describes it
/// in `*output`, whose `size` the caller sets. A zero timeout only checks, and `VP9E_INFINITE`
/// waits as long as it takes. The frame keeps its slot, one of the frames in flight, until
/// `vp9e_unlock_output`.
///
/// A frame that came out over one and a half times the VBV is coded again, coarser, before it is
/// locked, if no later frame has been encoded (`VP9E_FRAME_CODED_AGAIN`): the wait covers that
/// too, and a lock that times out meanwhile leaves the frame to the next.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_lock_output(
    session: *mut vp9e_session,
    ticket: u64,
    timeout_ms: u32,
    output: *mut vp9e_output,
) -> vp9e_status {
    call("vp9e_lock_output", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        // SAFETY: as the caller promises.
        let size = unsafe { sized(output, "output") }?;
        let timeout = match timeout_ms {
            VP9E_INFINITE => Duration::MAX,
            ms => Duration::from_millis(ms.into()),
        };
        let locked = session.lock_raw(Ticket(ticket), timeout)?;
        let FrameInfo {
            ticket,
            reference,
            key,
            base_q_idx,
            replaced,
            refinement_pending,
            coded_again,
            timestamp,
            times,
        } = locked.info;
        let StageTimes {
            convert,
            detect,
            search,
            code,
            filter,
            entropy,
        } = times;
        // SAFETY: `sized` checked the pointer.
        unsafe {
            output.write(vp9e_output {
                size,
                flags: (if key { VP9E_FRAME_KEY } else { 0 })
                    | (if replaced { VP9E_FRAME_REPLACED } else { 0 })
                    | (if refinement_pending {
                        VP9E_FRAME_REFINEMENT_PENDING
                    } else {
                        0
                    })
                    | (if coded_again {
                        VP9E_FRAME_CODED_AGAIN
                    } else {
                        0
                    }),
                ticket: ticket.0,
                reference: reference.0,
                timestamp,
                data: locked.bytes.cast(),
                length: locked.bytes.len(),
                base_q_idx: base_q_idx.into(),
                times: vp9e_stage_times {
                    convert_ns: convert,
                    detect_ns: detect,
                    search_ns: search,
                    code_ns: code,
                    filter_ns: filter,
                    entropy_ns: entropy,
                },
            });
        }
        Ok(())
    })
}

/// Registers the `ID3D11Texture2D` `texture` as an input and writes its number to `*input`: a
/// BGRA8 texture or, in HDR, one of `DXGI_FORMAT_R16G16B16A16_FLOAT` or
/// `DXGI_FORMAT_R10G10B10A2_UNORM`, of the session's input size, created with
/// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, on the session's adapter, from any Direct3D 11 device.
/// Other formats are `VP9E_ERROR_UNSUPPORTED`, and so is any texture in a session of 10-bit samples
/// in SDR or one not made on a Direct3D 11 device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_register_input(
    session: *mut vp9e_session,
    texture: *mut c_void,
    input: *mut u32,
) -> vp9e_status {
    call("vp9e_register_input", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        if texture.is_null() {
            return Err(Failure::Null("texture"));
        }
        if input.is_null() {
            return Err(Failure::Null("input"));
        }
        // SAFETY: the caller's texture, as the function's documentation says it must be.
        let registered = unsafe { session.register_input(texture) }?;
        // SAFETY: as the caller promises.
        unsafe { input.write(registered.0) };
        Ok(())
    })
}

/// Unregisters an input, once the frames already submitted are done with it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_unregister_input(
    session: *mut vp9e_session,
    input: u32,
) -> vp9e_status {
    call("vp9e_unregister_input", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        Ok(session.unregister_input(InputId(input))?)
    })
}

/// Sets the Win32 event `event` once the frame of `ticket` is done: its picture read, its bytes
/// ready to lock. A frame already done sets it at once. `event` stays the caller's, open until it
/// is set or the session destroyed. Sessions made on a Direct3D 11 device only.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_set_completion_event(
    session: *mut vp9e_session,
    ticket: u64,
    event: *mut c_void,
) -> vp9e_status {
    call("vp9e_set_completion_event", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        if event.is_null() {
            return Err(Failure::Null("event"));
        }
        // SAFETY: the caller's event, as the function's documentation says it must be.
        Ok(unsafe { session.completion_event(Ticket(ticket), event) }?)
    })
}

/// Unlocks the frame of `ticket`, locked by `vp9e_lock_output`, and frees its slot for another
/// frame. Its bytes must not be read again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_unlock_output(
    session: *mut vp9e_session,
    ticket: u64,
) -> vp9e_status {
    call("vp9e_unlock_output", || {
        // SAFETY: as the caller promises.
        let session = unsafe { session_of(session) }?;
        Ok(session.unlock(Ticket(ticket))?)
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// Zeroes, but for what the caller must choose: a bitrate session of 1080p.
    fn params() -> vp9e_session_params {
        // SAFETY: integers and null pointers, for which zeroes are values.
        let zeroes: vp9e_session_params = unsafe { std::mem::zeroed() };
        vp9e_session_params {
            width: 1920,
            height: 1080,
            rate_mode: VP9E_RATE_CBR,
            bitrate: 20_000_000,
            ..zeroes
        }
    }

    /// Fields left at zero mean 8 bits in SDR; the bit depth follows the colour, and the finest
    /// quantizer both, unless they are given.
    #[test]
    fn fields_left_at_zero_follow_the_depth_and_the_colour() {
        let (sdr, hdr) = (VP9E_COLOR_BT709, VP9E_COLOR_BT2020_PQ);
        for (bit_depth, color, expected) in [
            (0, sdr, (Profile::Zero, Color::Bt709, 40)),
            (8, sdr, (Profile::Zero, Color::Bt709, 40)),
            (10, sdr, (Profile::Two, Color::Bt709, 46)),
            (0, hdr, (Profile::Two, Color::Bt2020Pq, 24)),
            (10, hdr, (Profile::Two, Color::Bt2020Pq, 24)),
        ] {
            let given = |min_q, max_q| {
                let params = vp9e_session_params {
                    bit_depth,
                    color,
                    min_q,
                    max_q,
                    ..params()
                };
                let session = session_params(&params).unwrap();
                (session.profile, session.color, session.rate.q_range)
            };
            let (profile, color, best) = expected;
            assert_eq!(given(0, 0), (profile, color, (best, 255)));
            assert_eq!(given(0, 20), (profile, color, (20, 20)));
            assert_eq!(given(60, 100), (profile, color, (60, 100)));
        }
        for (bit_depth, color) in [(9, sdr), (12, sdr), (8, hdr), (12, hdr), (0, 2), (10, 2)] {
            let params = vp9e_session_params {
                bit_depth,
                color,
                ..params()
            };
            assert!(session_params(&params).is_err(), "{bit_depth}, {color}");
        }
    }
}
