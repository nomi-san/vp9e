//! The machine's FFmpeg, libavcodec and libavutil, opened at run time and never linked. No FFmpeg
//! header is compiled in, so one build of the player works with FFmpeg 4 through 9.
//!
//! What is relied on is the same in every major accepted, checked against the headers of FFmpeg
//! 4.4, 5.1, 6.1, 7.1, 8.0 and 9.0.1:
//! - the entry points below, by name;
//! - the leading fields of a frame and of a packet, which are checked again at load;
//! - two error codes;
//! - and, for hardware decoding, the codec context's `hw_device_ctx`, the one field written. No
//!   option names it, but it is the pointer just before `hwaccel_flags`, which one does: the
//!   option's offset comes from `av_opt_find`, through the leading fields of an option.
//!
//! Codecs, pixel formats and device types are resolved by name: FFmpeg has renumbered such
//! values between majors.

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use core::ptr::{null, null_mut};
use std::ffi::CString;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use vp9e_ref::md5::Md5;
use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LoadLibraryExW,
};

/// The pairs accepted, newest first: `(libavcodec major, libavutil major, FFmpeg major)`.
const MAJORS: [(u32, u32, u32); 6] = [
    (63, 61, 9),
    (62, 60, 8),
    (61, 59, 7),
    (60, 58, 6),
    (59, 57, 5),
    (58, 56, 4),
];

/// `AVERROR(EAGAIN)`: the decoder wants input before it has another picture. FFmpeg's Windows
/// builds take `EAGAIN` from the C runtime, where it is 11.
const EAGAIN: c_int = -11;
/// `AVERROR_EOF`: the decoder is drained.
const EOF: c_int = -0x2046_4f45;
/// `AV_NOPTS_VALUE`, which a fresh packet's timestamps read.
const NOPTS: i64 = i64::MIN;

/// Opaque: only ever a pointer.
#[derive(Debug)]
pub(crate) enum AVCodec {}
#[derive(Debug)]
pub(crate) enum AVCodecContext {}
#[derive(Debug)]
pub(crate) enum AVDictionary {}
#[derive(Debug)]
pub(crate) enum AVBufferRef {}

/// The leading fields of a frame, the same in every major accepted. Only ever read through a
/// pointer the library handed out; the rest of the structure is the library's.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Frame {
    data: [*mut u8; 8],
    linesize: [c_int; 8],
    extended_data: *mut *mut u8,
    width: c_int,
    height: c_int,
    nb_samples: c_int,
    format: c_int,
}

/// The leading fields of a packet, likewise.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Packet {
    buf: *mut AVBufferRef,
    pts: i64,
    dts: i64,
    data: *mut u8,
    size: c_int,
}

/// The leading fields of an option, likewise: where its field lies in an object of its class.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct OptionView {
    name: *const c_char,
    help: *const c_char,
    offset: c_int,
}

type Version = unsafe extern "C" fn() -> c_uint;
type Licence = unsafe extern "C" fn() -> *const c_char;
type FrameAlloc = unsafe extern "C" fn() -> *mut Frame;
type FrameFree = unsafe extern "C" fn(*mut *mut Frame);
type FrameUnref = unsafe extern "C" fn(*mut Frame);
type PacketAlloc = unsafe extern "C" fn() -> *mut Packet;
type PacketFree = unsafe extern "C" fn(*mut *mut Packet);
type PacketUnref = unsafe extern "C" fn(*mut Packet);
/// A buffer of the size given, padded as decoders require, owned by the packet.
type NewPacket = unsafe extern "C" fn(*mut Packet, c_int) -> c_int;
type DictSet =
    unsafe extern "C" fn(*mut *mut AVDictionary, *const c_char, *const c_char, c_int) -> c_int;
type DictFree = unsafe extern "C" fn(*mut *mut AVDictionary);
/// A name's number; -1 for a name the library does not know.
type GetPixFmt = unsafe extern "C" fn(*const c_char) -> c_int;
type GetPixFmtName = unsafe extern "C" fn(c_int) -> *const c_char;
type FindDecoderByName = unsafe extern "C" fn(*const c_char) -> *const AVCodec;
type AllocContext = unsafe extern "C" fn(*const AVCodec) -> *mut AVCodecContext;
type FreeContext = unsafe extern "C" fn(*mut *mut AVCodecContext);
type Open =
    unsafe extern "C" fn(*mut AVCodecContext, *const AVCodec, *mut *mut AVDictionary) -> c_int;
type SendPacket = unsafe extern "C" fn(*mut AVCodecContext, *const Packet) -> c_int;
type ReceiveFrame = unsafe extern "C" fn(*mut AVCodecContext, *mut Frame) -> c_int;
/// The option of an object (one whose first field is its class) by name; null if none.
type OptFind = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    c_int,
) -> *const OptionView;
/// A device type's number; 0, none, for a name the library does not know.
type FindDeviceType = unsafe extern "C" fn(*const c_char) -> c_int;
type DeviceCreate = unsafe extern "C" fn(
    *mut *mut AVBufferRef,
    c_int,
    *const c_char,
    *mut AVDictionary,
    c_int,
) -> c_int;
type BufferUnref = unsafe extern "C" fn(*mut *mut AVBufferRef);
type TransferData = unsafe extern "C" fn(*mut Frame, *const Frame, c_int) -> c_int;
type StrError = unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int;
type LogSetLevel = unsafe extern "C" fn(c_int);

/// `AV_LOG_WARNING`: FFmpeg's warnings and errors reach the console, its device notes do not.
const LOG_WARNING: c_int = 24;

/// An open DLL, freed on drop.
#[derive(Debug)]
struct Library(HMODULE);

impl Library {
    /// Opens the DLL at `path`, which must be absolute; its own directory is searched for the
    /// DLLs it needs, as FFmpeg's shared builds ship them side by side.
    fn open(path: &Path) -> Option<Self> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `wide` is NUL-terminated and the reserved handle must be null.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        (!module.is_null()).then_some(Self(module))
    }

    /// # Safety
    ///
    /// `F` is a function pointer type matching the export's signature.
    unsafe fn symbol<F: Copy>(&self, name: &CStr) -> Result<F, Refusal> {
        const { assert!(size_of::<F>() == size_of::<usize>()) };
        // SAFETY: the module is open and the name NUL-terminated.
        match unsafe { GetProcAddress(self.0, name.as_ptr().cast()) } {
            // SAFETY: function pointers share one representation; the caller vouches for `F`.
            Some(f) => Ok(unsafe { core::mem::transmute_copy::<_, F>(&f) }),
            None => Err(Refusal::MissingSymbol(name.to_string_lossy().into_owned())),
        }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the module came from LoadLibraryExW and is freed once.
        unsafe { FreeLibrary(self.0) };
    }
}

/// Why a directory's FFmpeg could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No accepted pair of DLLs opens there.
    Absent,
    /// The DLLs report other majors than their names promise.
    Version,
    MissingSymbol(String),
    /// Frames or packets are not laid out as every major accepted lays them out.
    Layout,
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Absent => f.write_str("no avcodec and avutil DLLs of FFmpeg 4 to 9 open there"),
            Self::Version => f.write_str("the DLLs report other versions than their names"),
            Self::MissingSymbol(name) => write!(f, "the DLLs lack {name}"),
            Self::Layout => f.write_str("the DLLs lay frames or packets out unexpectedly"),
        }
    }
}

/// How a decoded picture's chroma is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Chroma {
    /// U and V in planes of their own (`yuv420p`, `yuv420p10le`).
    Planar,
    /// U and V interleaved in one plane (`nv12`, `p010le`), as hardware decoders hand pictures
    /// back.
    Interleaved,
}

/// How a decoded picture's samples are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Samples {
    /// A byte each, at 8 bits.
    Bytes,
    /// A little-endian 16-bit word each, at 10 bits: the value `shift` bits up, 0 in
    /// `yuv420p10le`, 6 in `p010le`.
    Words { shift: u32 },
}

/// The loaded pair. Its entry points are called directly, each call `unsafe` at its site.
#[derive(Debug)]
pub(crate) struct Lavc {
    frame_alloc: FrameAlloc,
    frame_free: FrameFree,
    frame_unref: FrameUnref,
    packet_alloc: PacketAlloc,
    packet_free: PacketFree,
    packet_unref: PacketUnref,
    new_packet: NewPacket,
    dict_set: DictSet,
    dict_free: DictFree,
    get_pix_fmt: GetPixFmt,
    get_pix_fmt_name: GetPixFmtName,
    find_decoder_by_name: FindDecoderByName,
    alloc_context: AllocContext,
    free_context: FreeContext,
    open: Open,
    send_packet: SendPacket,
    receive_frame: ReceiveFrame,
    opt_find: OptFind,
    find_device_type: FindDeviceType,
    device_create: DeviceCreate,
    buffer_unref: BufferUnref,
    transfer_data: TransferData,
    strerror: StrError,
    /// The numbers of `yuv420p`, `nv12`, `yuv420p10le` and `p010le`.
    yuv420p: c_int,
    nv12: c_int,
    yuv420p10: c_int,
    p010: c_int,
    /// FFmpeg's major, and libavcodec's `(major, minor, micro)`.
    pub(crate) major: u32,
    pub(crate) version: (u32, u32, u32),
    pub(crate) licence: String,
    pub(crate) dir: PathBuf,
    /// Last, so both outlive the entry points taken from them; libavcodec before libavutil.
    _avcodec: Library,
    _avutil: Library,
}

/// A static string of the library's; empty for null.
///
/// # Safety
///
/// `s` is null or a NUL-terminated string that outlives the copy.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: the caller's contract.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

impl Lavc {
    /// Opens the newest accepted pair of FFmpeg DLLs in `dir`.
    pub(crate) fn open(dir: &Path) -> Result<Self, Refusal> {
        let dir = std::path::absolute(dir).map_err(|_| Refusal::Absent)?;
        let mut refusal = Refusal::Absent;
        for (avcodec, avutil, major) in MAJORS {
            let util = dir.join(format!("avutil-{avutil}.dll"));
            let codec = dir.join(format!("avcodec-{avcodec}.dll"));
            if !(util.is_file() && codec.is_file()) {
                continue;
            }
            // libavutil first: libavcodec needs it.
            let (Some(util), Some(codec)) = (Library::open(&util), Library::open(&codec)) else {
                continue;
            };
            match Self::check(&dir, util, codec, (avcodec, avutil, major)) {
                Ok(lavc) => return Ok(lavc),
                Err(e) => refusal = e,
            }
        }
        Err(refusal)
    }

    fn check(
        dir: &Path,
        util: Library,
        codec: Library,
        (avcodec, avutil, major): (u32, u32, u32),
    ) -> Result<Self, Refusal> {
        macro_rules! symbol {
            ($library:expr, $name:literal) => {
                // SAFETY: the binding's type is the export's documented signature, unchanged
                // across the majors accepted.
                unsafe { $library.symbol($name) }?
            };
        }
        let codec_version: Version = symbol!(codec, c"avcodec_version");
        let util_version: Version = symbol!(util, c"avutil_version");
        // SAFETY: constant-returning entry points without arguments.
        let (codec_version, util_version) = unsafe { (codec_version(), util_version()) };
        if codec_version >> 16 != avcodec || util_version >> 16 != avutil {
            return Err(Refusal::Version);
        }
        let licence: Licence = symbol!(codec, c"avcodec_license");
        // SAFETY: returns a static string.
        let licence = unsafe { text(licence()) };
        let get_pix_fmt: GetPixFmt = symbol!(util, c"av_get_pix_fmt");
        let log_set_level: LogSetLevel = symbol!(util, c"av_log_set_level");
        // SAFETY: sets a global of the library's.
        unsafe { log_set_level(LOG_WARNING) };
        let lavc = Self {
            frame_alloc: symbol!(util, c"av_frame_alloc"),
            frame_free: symbol!(util, c"av_frame_free"),
            frame_unref: symbol!(util, c"av_frame_unref"),
            packet_alloc: symbol!(codec, c"av_packet_alloc"),
            packet_free: symbol!(codec, c"av_packet_free"),
            packet_unref: symbol!(codec, c"av_packet_unref"),
            new_packet: symbol!(codec, c"av_new_packet"),
            dict_set: symbol!(util, c"av_dict_set"),
            dict_free: symbol!(util, c"av_dict_free"),
            get_pix_fmt,
            get_pix_fmt_name: symbol!(util, c"av_get_pix_fmt_name"),
            find_decoder_by_name: symbol!(codec, c"avcodec_find_decoder_by_name"),
            alloc_context: symbol!(codec, c"avcodec_alloc_context3"),
            free_context: symbol!(codec, c"avcodec_free_context"),
            open: symbol!(codec, c"avcodec_open2"),
            send_packet: symbol!(codec, c"avcodec_send_packet"),
            receive_frame: symbol!(codec, c"avcodec_receive_frame"),
            opt_find: symbol!(util, c"av_opt_find"),
            find_device_type: symbol!(util, c"av_hwdevice_find_type_by_name"),
            device_create: symbol!(util, c"av_hwdevice_ctx_create"),
            buffer_unref: symbol!(util, c"av_buffer_unref"),
            transfer_data: symbol!(util, c"av_hwframe_transfer_data"),
            strerror: symbol!(util, c"av_strerror"),
            // SAFETY: lookups in a static table.
            yuv420p: unsafe { get_pix_fmt(c"yuv420p".as_ptr()) },
            // SAFETY: as above.
            nv12: unsafe { get_pix_fmt(c"nv12".as_ptr()) },
            // SAFETY: as above.
            yuv420p10: unsafe { get_pix_fmt(c"yuv420p10le".as_ptr()) },
            // SAFETY: as above.
            p010: unsafe { get_pix_fmt(c"p010le".as_ptr()) },
            major,
            version: (
                codec_version >> 16,
                (codec_version >> 8) & 0xff,
                codec_version & 0xff,
            ),
            licence,
            dir: dir.to_path_buf(),
            _avcodec: codec,
            _avutil: util,
        };
        if lavc.layout_holds() {
            Ok(lavc)
        } else {
            Err(Refusal::Layout)
        }
    }

    /// The two views checked against this library: a fresh frame points its extended data at
    /// its own first field and has no format or width; a fresh packet sized to sixteen bytes has
    /// sixteen, a buffer, and no timestamp. Every major accepted sets exactly these.
    fn layout_holds(&self) -> bool {
        // SAFETY: allocated and freed through the library's own entry points; the fields read
        // are the leading ones of each view.
        unsafe {
            let mut frame = (self.frame_alloc)();
            if frame.is_null() {
                return false;
            }
            let frame_ok = (*frame).extended_data.cast_const()
                == core::ptr::addr_of!((*frame).data).cast()
                && (*frame).format == -1
                && (*frame).width == 0;
            (self.frame_free)(&raw mut frame);

            let mut packet = (self.packet_alloc)();
            if packet.is_null() {
                return false;
            }
            let sized = (self.new_packet)(packet, 16) == 0;
            let packet_ok = sized
                && (*packet).size == 16
                && !(*packet).data.is_null()
                && (*packet).pts == NOPTS;
            (self.packet_free)(&raw mut packet);
            frame_ok && packet_ok
        }
    }

    /// FFmpeg's message for an error code.
    fn error(&self, code: c_int) -> String {
        let mut buffer = [0 as c_char; 128];
        // SAFETY: the buffer's length is passed with it, and the library NUL-terminates.
        unsafe {
            (self.strerror)(code, buffer.as_mut_ptr(), buffer.len());
            text(buffer.as_ptr())
        }
    }

    fn format_name(&self, format: c_int) -> String {
        // SAFETY: a lookup in a static table; null for an unknown number.
        let name = unsafe { text((self.get_pix_fmt_name)(format)) };
        if name.is_empty() {
            format!("format {format}")
        } else {
            name
        }
    }
}

/// A hardware decoder: the decoder that drives it and, where FFmpeg's native decoder runs on a
/// device, FFmpeg's name for the device type and for the pixel format of its pictures.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Hwaccel {
    pub(crate) name: &'static str,
    decoder: &'static CStr,
    device: Option<(&'static CStr, &'static CStr)>,
}

pub(crate) const HWACCELS: [Hwaccel; 4] = [
    Hwaccel {
        name: "d3d11va",
        decoder: c"vp9",
        device: Some((c"d3d11va", c"d3d11")),
    },
    Hwaccel {
        name: "cuda",
        decoder: c"vp9",
        device: Some((c"cuda", c"cuda")),
    },
    Hwaccel {
        name: "vulkan",
        decoder: c"vp9",
        device: Some((c"vulkan", c"vulkan")),
    },
    // Intel's decoder through its own session, which picks the Intel GPU. It has no software
    // fallback, so every picture it returns was decoded in hardware. (Through a QSV device of
    // FFmpeg's, it fails to open a session with FFmpeg 9 on Arc, from the command line too.)
    Hwaccel {
        name: "qsv",
        decoder: c"vp9_qsv",
        device: None,
    },
];

/// A picture as [`Decoder::decode_live`] hands it out, valid until the call it was handed to
/// returns.
#[derive(Debug)]
pub(crate) enum Picture<'a> {
    /// A slice of an array texture of the decoder's Direct3D 11 device, an `ID3D11Texture2D`:
    /// FFmpeg's d3d11 frames carry the texture in `data[0]` and the slice in `data[1]`.
    Texture {
        texture: *mut c_void,
        slice: u32,
        width: usize,
        height: usize,
    },
    /// In memory as NV12, `width` and `height` rounded up to even: the luma rows, then the
    /// interleaved chroma rows, all the rounded width apart.
    Nv12 {
        data: &'a [u8],
        width: usize,
        height: usize,
    },
}

/// A decoded picture.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Decoded {
    /// See [`checksum`].
    pub(crate) md5: [u8; 16],
    /// From the coded frame going in to the picture in system memory.
    pub(crate) latency: Duration,
}

/// A VP9 decoder, in software or on a device.
#[derive(Debug)]
pub(crate) struct Decoder<'a> {
    lavc: &'a Lavc,
    context: *mut AVCodecContext,
    packet: *mut Packet,
    frame: *mut Frame,
    /// Where a hardware picture is copied to be read.
    download: *mut Frame,
    /// The pixel format of hardware pictures, if decoding on a device.
    hardware: Option<c_int>,
    /// Hardware pictures are Direct3D 11 textures.
    textures: bool,
    /// A live picture packed as NV12.
    packed: Vec<u8>,
}

impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        let lavc = self.lavc;
        // SAFETY: each was allocated by the library and is freed once; the free functions take
        // null. Freeing the context releases the device it holds.
        unsafe {
            (lavc.frame_free)(&raw mut self.download);
            (lavc.frame_free)(&raw mut self.frame);
            (lavc.packet_free)(&raw mut self.packet);
            (lavc.free_context)(&raw mut self.context);
        }
    }
}

impl<'a> Decoder<'a> {
    /// A decoder on `hwaccel`'s device `device`, or in software. One thread, and for Intel's
    /// decoder one frame in flight rather than four, so each picture comes out as soon as its
    /// frame goes in; decoders without the option ignore it.
    pub(crate) fn new(
        lavc: &'a Lavc,
        hwaccel: Option<Hwaccel>,
        device: Option<&str>,
    ) -> Result<Self, String> {
        let decoder = hwaccel.map_or(c"vp9", |h| h.decoder);
        // SAFETY: a lookup by name; null if this FFmpeg lacks the decoder.
        let codec = unsafe { (lavc.find_decoder_by_name)(decoder.as_ptr()) };
        if codec.is_null() {
            return Err(format!(
                "FFmpeg has no {} decoder",
                decoder.to_string_lossy()
            ));
        }
        // SAFETY: allocations through the library; each pointer is checked before use, and
        // `Drop` frees whatever was allocated.
        let mut this = unsafe {
            Self {
                lavc,
                context: (lavc.alloc_context)(codec),
                packet: (lavc.packet_alloc)(),
                frame: (lavc.frame_alloc)(),
                download: (lavc.frame_alloc)(),
                hardware: None,
                textures: false,
                packed: Vec::new(),
            }
        };
        if this.context.is_null()
            || this.packet.is_null()
            || this.frame.is_null()
            || this.download.is_null()
        {
            return Err("FFmpeg could not allocate a decoder".to_owned());
        }
        match (hwaccel.and_then(|h| h.device), device) {
            (Some(kind), device) => this.attach(kind, device)?,
            (None, Some(_)) => return Err("this decoder picks its device itself".to_owned()),
            (None, None) => {}
        }
        let mut options = null_mut();
        // SAFETY: the dictionary is created by the first set, handed to the open, and freed.
        let status = unsafe {
            (lavc.dict_set)(&mut options, c"threads".as_ptr(), c"1".as_ptr(), 0);
            (lavc.dict_set)(&mut options, c"async_depth".as_ptr(), c"1".as_ptr(), 0);
            let status = (lavc.open)(this.context, codec, &mut options);
            (lavc.dict_free)(&mut options);
            status
        };
        if status < 0 {
            return Err(format!(
                "FFmpeg could not open the decoder: {}",
                lavc.error(status)
            ));
        }
        Ok(this)
    }

    /// Opens a device of type `kind`, `(device type, pixel format)`, and hands it to the codec
    /// context.
    fn attach(
        &mut self,
        (device_type, format): (&CStr, &CStr),
        device: Option<&str>,
    ) -> Result<(), String> {
        let lavc = self.lavc;
        let kind = device_type.to_string_lossy();
        let textures = format == c"d3d11";
        // SAFETY: lookups by name in static tables.
        let (device_type, format) = unsafe {
            (
                (lavc.find_device_type)(device_type.as_ptr()),
                (lavc.get_pix_fmt)(format.as_ptr()),
            )
        };
        if device_type == 0 || format < 0 {
            return Err(format!("this FFmpeg has no {kind} support"));
        }
        let device = device
            .map(CString::new)
            .transpose()
            .map_err(|_| "a device name with a NUL in it".to_owned())?;
        let mut buffer = null_mut();
        // SAFETY: the device string, when there is one, outlives the call.
        let status = unsafe {
            let name = device.as_ref().map_or(null(), |d| d.as_ptr());
            (lavc.device_create)(&mut buffer, device_type, name, null_mut(), 0)
        };
        if status < 0 {
            return Err(format!(
                "FFmpeg could not open the {kind} device: {}",
                lavc.error(status)
            ));
        }
        // SAFETY: `av_opt_find` returns the context's option or null, and its leading fields are
        // read only once its name proves the view. In every major accepted the device field is
        // the pointer just before `hwaccel_flags` (see the module's documentation), so it is
        // aligned and lies inside the context, and a fresh context's is null; anything else is
        // refused rather than written.
        unsafe {
            let option =
                (lavc.opt_find)(self.context.cast(), c"hwaccel_flags".as_ptr(), null(), 0, 0);
            let offset = (!option.is_null() && text((*option).name) == "hwaccel_flags")
                .then(|| usize::try_from((*option).offset).ok())
                .flatten()
                .filter(|&offset| offset >= size_of::<usize>() && offset % size_of::<usize>() == 0);
            let slot = offset.map(|offset| {
                self.context
                    .cast::<u8>()
                    .add(offset - size_of::<usize>())
                    .cast::<*mut AVBufferRef>()
            });
            let Some(slot) = slot.filter(|slot| slot.read().is_null()) else {
                (lavc.buffer_unref)(&mut buffer);
                return Err("this FFmpeg's codec context is laid out unexpectedly".to_owned());
            };
            // The context takes this reference and releases it when it is freed.
            slot.write(buffer);
        }
        self.hardware = Some(format);
        self.textures = textures;
        Ok(())
    }

    /// Feeds one coded frame, or `None` at the end of the stream to drain the decoder, and
    /// returns each picture that comes out.
    pub(crate) fn decode(&mut self, data: Option<&[u8]>) -> Result<Vec<Decoded>, String> {
        let lavc = self.lavc;
        let start = Instant::now();
        self.send(data)?;
        let mut pictures = Vec::new();
        loop {
            // SAFETY: the context and frame are the library's; the frame is unreferenced after
            // each picture is read.
            let status = unsafe { (lavc.receive_frame)(self.context, self.frame) };
            if status == EAGAIN || status == EOF {
                return Ok(pictures);
            }
            if status < 0 {
                return Err(format!("the decoder failed: {}", lavc.error(status)));
            }
            let picture = self.picture(start);
            // SAFETY: as above.
            unsafe { (lavc.frame_unref)(self.frame) };
            pictures.push(picture?);
        }
    }

    /// Feeds one coded frame and hands each picture that comes out to `show` while the decoder
    /// still holds it: a d3d11va picture where it lies, any other in memory.
    pub(crate) fn decode_live(
        &mut self,
        data: &[u8],
        mut show: impl FnMut(Picture<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let lavc = self.lavc;
        self.send(Some(data))?;
        loop {
            // SAFETY: as in `decode`.
            let status = unsafe { (lavc.receive_frame)(self.context, self.frame) };
            if status == EAGAIN || status == EOF {
                return Ok(());
            }
            if status < 0 {
                return Err(format!("the decoder failed: {}", lavc.error(status)));
            }
            let shown = self.show(&mut show);
            // SAFETY: as in `decode`.
            unsafe { (lavc.frame_unref)(self.frame) };
            shown?;
        }
    }

    /// Hands the picture in `frame` to `show`.
    fn show(
        &mut self,
        show: &mut impl FnMut(Picture<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let lavc = self.lavc;
        // SAFETY: `frame` holds a picture the decoder returned. A d3d11 frame's first two data
        // pointers are its texture and slice; `download` is empty and the transfer fills it
        // with a copy in system memory, unreferenced once packed.
        unsafe {
            let frame = &*self.frame;
            let size = |v: c_int| usize::try_from(v).map_err(|_| "a negative size".to_owned());
            let Some(hardware) = self.hardware else {
                let (width, height) =
                    pack_nv12(frame, self.chroma(frame.format)?, &mut self.packed)?;
                return show(Picture::Nv12 {
                    data: &self.packed,
                    width,
                    height,
                });
            };
            if frame.format != hardware {
                return Err(format!(
                    "the device did not decode: the picture came back as {}",
                    lavc.format_name(frame.format)
                ));
            }
            if self.textures {
                return show(Picture::Texture {
                    texture: frame.data[0].cast(),
                    slice: u32::try_from(frame.data[1].addr())
                        .map_err(|_| "a slice out of range")?,
                    width: size(frame.width)?,
                    height: size(frame.height)?,
                });
            }
            let status = (lavc.transfer_data)(self.download, self.frame, 0);
            if status < 0 {
                return Err(format!(
                    "the picture could not be copied from the device: {}",
                    lavc.error(status)
                ));
            }
            let packed = self
                .chroma((*self.download).format)
                .and_then(|chroma| pack_nv12(&*self.download, chroma, &mut self.packed));
            (lavc.frame_unref)(self.download);
            let (width, height) = packed?;
            show(Picture::Nv12 {
                data: &self.packed,
                width,
                height,
            })
        }
    }

    /// Sends one coded frame to the decoder, or `None` to drain it.
    fn send(&mut self, data: Option<&[u8]>) -> Result<(), String> {
        let lavc = self.lavc;
        // SAFETY: the packet was allocated by the library; `av_new_packet` gives it a buffer of
        // `data.len()` bytes, which the copy fills, and the unref releases it.
        let status = unsafe {
            match data {
                Some(data) => {
                    let size = c_int::try_from(data.len()).map_err(|_| "a frame too large")?;
                    let status = (lavc.new_packet)(self.packet, size);
                    if status < 0 {
                        return Err(lavc.error(status));
                    }
                    core::ptr::copy_nonoverlapping(data.as_ptr(), (*self.packet).data, data.len());
                    let status = (lavc.send_packet)(self.context, self.packet);
                    (lavc.packet_unref)(self.packet);
                    status
                }
                None => (lavc.send_packet)(self.context, null()),
            }
        };
        if status < 0 && status != EOF {
            return Err(format!(
                "the decoder refused a frame: {}",
                lavc.error(status)
            ));
        }
        Ok(())
    }

    /// The picture in `frame`, copied from its device first if it is on one.
    fn picture(&mut self, start: Instant) -> Result<Decoded, String> {
        let lavc = self.lavc;
        // SAFETY: `frame` holds a picture the decoder returned; `download` is empty, and the
        // transfer fills it with a copy in system memory, unreferenced once read.
        unsafe {
            let format = (*self.frame).format;
            let Some(hardware) = self.hardware else {
                let latency = start.elapsed();
                let (chroma, samples) = self.layout(format)?;
                let md5 = checksum(&*self.frame, chroma, samples)?;
                return Ok(Decoded { md5, latency });
            };
            if format != hardware {
                return Err(format!(
                    "the device did not decode: the picture came back as {}",
                    lavc.format_name(format)
                ));
            }
            let status = (lavc.transfer_data)(self.download, self.frame, 0);
            if status < 0 {
                return Err(format!(
                    "the picture could not be copied from the device: {}",
                    lavc.error(status)
                ));
            }
            let latency = start.elapsed();
            let result = self
                .layout((*self.download).format)
                .and_then(|(chroma, samples)| checksum(&*self.download, chroma, samples));
            (lavc.frame_unref)(self.download);
            Ok(Decoded {
                md5: result?,
                latency,
            })
        }
    }

    fn layout(&self, format: c_int) -> Result<(Chroma, Samples), String> {
        let lavc = self.lavc;
        if format == lavc.yuv420p {
            Ok((Chroma::Planar, Samples::Bytes))
        } else if format == lavc.nv12 {
            Ok((Chroma::Interleaved, Samples::Bytes))
        } else if format == lavc.yuv420p10 {
            Ok((Chroma::Planar, Samples::Words { shift: 0 }))
        } else if format == lavc.p010 {
            Ok((Chroma::Interleaved, Samples::Words { shift: 6 }))
        } else {
            Err(format!(
                "pictures come out as {}, not 4:2:0 at 8 or 10 bits",
                lavc.format_name(format)
            ))
        }
    }

    /// The chroma of a picture shown live, which takes 8-bit samples only.
    fn chroma(&self, format: c_int) -> Result<Chroma, String> {
        match self.layout(format)? {
            (chroma, Samples::Bytes) => Ok(chroma),
            (_, Samples::Words { .. }) => Err(format!(
                "pictures come out as {}: only 8-bit pictures are shown",
                self.lavc.format_name(format)
            )),
        }
    }
}

/// The MD5 of a picture's visible Y, U and V samples, one plane after another: the checksum the
/// encoder's tools write beside a stream. A 10-bit sample counts as its value in a little-endian
/// 16-bit word, as in `yuv420p10le`.
///
/// # Safety
///
/// `frame`'s planes hold `height` rows of at least `width` luma samples and the matching
/// chroma, `linesize` bytes apart, as a decoded 4:2:0 picture's do.
pub(crate) unsafe fn checksum(
    frame: &Frame,
    chroma: Chroma,
    samples: Samples,
) -> Result<[u8; 16], String> {
    let size = |v: c_int| usize::try_from(v).map_err(|_| "a negative size".to_owned());
    let (width, height) = (size(frame.width)?, size(frame.height)?);
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let bytes = match samples {
        Samples::Bytes => 1,
        Samples::Words { .. } => 2,
    };
    let row = |plane: usize, row: usize, len: usize| -> Result<&[u8], String> {
        let stride = size(frame.linesize[plane])?;
        // SAFETY: the caller's contract; rows are in bounds and the stride positive.
        Ok(unsafe { core::slice::from_raw_parts(frame.data[plane].add(row * stride), len) })
    };
    // `count` samples of a row, `step` apart from the `first`, as the checksum covers them.
    let mut line = Vec::new();
    let mut add = |md5: &mut Md5, row: &[u8], count: usize, first: usize, step: usize| {
        line.clear();
        for sample in row
            .chunks_exact(bytes)
            .skip(first)
            .step_by(step)
            .take(count)
        {
            match samples {
                Samples::Bytes => line.push(sample[0]),
                Samples::Words { shift } => {
                    line.extend(
                        (u16::from_le_bytes([sample[0], sample[1]]) >> shift).to_le_bytes(),
                    );
                }
            }
        }
        md5.update(&line);
    };
    let mut md5 = Md5::new();
    for y in 0..height {
        add(&mut md5, row(0, y, width * bytes)?, width, 0, 1);
    }
    match chroma {
        Chroma::Planar => {
            for plane in 1..3 {
                for y in 0..chroma_height {
                    let row = row(plane, y, chroma_width * bytes)?;
                    add(&mut md5, row, chroma_width, 0, 1);
                }
            }
        }
        Chroma::Interleaved => {
            for phase in 0..2 {
                for y in 0..chroma_height {
                    let row = row(1, y, 2 * chroma_width * bytes)?;
                    add(&mut md5, row, chroma_width, phase, 2);
                }
            }
        }
    }
    Ok(md5.finish())
}

/// Packs a picture into `out` as NV12 at its size rounded up to even, the size an NV12 texture
/// takes: the luma rows, then the interleaved chroma rows, all the rounded width apart. The row
/// and column added to an odd size are zero; the visible size is returned.
///
/// # Safety
///
/// As for [`checksum`].
pub(crate) unsafe fn pack_nv12(
    frame: &Frame,
    chroma: Chroma,
    out: &mut Vec<u8>,
) -> Result<(usize, usize), String> {
    let size = |v: c_int| usize::try_from(v).map_err(|_| "a negative size".to_owned());
    let (width, height) = (size(frame.width)?, size(frame.height)?);
    let (even_width, even_height) = (width.next_multiple_of(2), height.next_multiple_of(2));
    let (chroma_width, chroma_height) = (even_width / 2, even_height / 2);
    let row = |plane: usize, row: usize, len: usize| -> Result<&[u8], String> {
        let stride = size(frame.linesize[plane])?;
        // SAFETY: the caller's contract; rows are in bounds and the stride positive.
        Ok(unsafe { core::slice::from_raw_parts(frame.data[plane].add(row * stride), len) })
    };
    out.clear();
    out.resize(even_width * (even_height + chroma_height), 0);
    let (luma, interleaved) = out.split_at_mut(even_width * even_height);
    for y in 0..height {
        luma[y * even_width..][..width].copy_from_slice(row(0, y, width)?);
    }
    for y in 0..chroma_height {
        let line = &mut interleaved[y * even_width..][..even_width];
        match chroma {
            Chroma::Interleaved => line.copy_from_slice(row(1, y, even_width)?),
            Chroma::Planar => {
                let (u, v) = (row(1, y, chroma_width)?, row(2, y, chroma_width)?);
                for (pair, (&u, &v)) in line.as_chunks_mut::<2>().0.iter_mut().zip(u.iter().zip(v))
                {
                    *pair = [u, v];
                }
            }
        }
    }
    Ok((width, height))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vp9e_ref::md5::md5;

    /// A frame view over planes the test owns.
    fn view(width: c_int, height: c_int, planes: &mut [Vec<u8>], strides: &[c_int]) -> Frame {
        let mut data = [null_mut(); 8];
        let mut linesize = [0; 8];
        for (i, (plane, &stride)) in planes.iter_mut().zip(strides).enumerate() {
            data[i] = plane.as_mut_ptr();
            linesize[i] = stride;
        }
        Frame {
            data,
            linesize,
            extended_data: null_mut(),
            width,
            height,
            nb_samples: 0,
            format: 0,
        }
    }

    #[test]
    fn interleaved_chroma_checksums_like_planar() {
        // 5x3: chroma 3x2, with padding past each row.
        let (w, h, cw, ch) = (5usize, 3usize, 3usize, 2usize);
        let luma: Vec<u8> = (0..24).collect();
        let u: Vec<u8> = (100..108).collect();
        let v: Vec<u8> = (200..208).collect();
        let mut interleaved = vec![0xee; 8 * ch];
        for y in 0..ch {
            for x in 0..cw {
                interleaved[y * 8 + 2 * x] = u[y * 4 + x];
                interleaved[y * 8 + 2 * x + 1] = v[y * 4 + x];
            }
        }
        let mut expected = Vec::new();
        for y in 0..h {
            expected.extend(&luma[y * 8..y * 8 + w]);
        }
        for plane in [&u, &v] {
            for y in 0..ch {
                expected.extend(&plane[y * 4..y * 4 + cw]);
            }
        }
        let expected = md5(&expected);

        let mut planar = [luma.clone(), u.clone(), v.clone()];
        let frame = view(5, 3, &mut planar, &[8, 4, 4]);
        // SAFETY: the planes hold the rows the view describes.
        assert_eq!(
            unsafe { checksum(&frame, Chroma::Planar, Samples::Bytes) }.unwrap(),
            expected
        );
        let mut nv12 = [luma, interleaved];
        let frame = view(5, 3, &mut nv12, &[8, 8]);
        // SAFETY: as above.
        assert_eq!(
            unsafe { checksum(&frame, Chroma::Interleaved, Samples::Bytes) }.unwrap(),
            expected
        );
    }

    #[test]
    fn ten_bit_pictures_checksum_their_values_as_words() {
        // 3x3: chroma 2x2; yuv420p10le holds the values in the low bits, P010 six bits up, each
        // with padding past its rows.
        let (w, h, cw, ch) = (3u16, 3u16, 2u16, 2u16);
        let value = |plane: u16, x: u16, y: u16| 1023 - plane * 300 - (y * 7 + x);
        let words = |values: &[u16]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let mut expected = Vec::new();
        let mut low = [Vec::new(), Vec::new(), Vec::new()];
        let (mut p010_luma, mut p010_uv) = (Vec::new(), Vec::new());
        for y in 0..h {
            let row: Vec<u16> = (0..w).map(|x| value(0, x, y)).collect();
            expected.extend(words(&row));
            low[0].extend(words(&[row.clone(), vec![0xffff]].concat()));
            p010_luma.extend(words(
                &[row.iter().map(|v| v << 6).collect(), vec![0x3f]].concat(),
            ));
        }
        for plane in 1..3u16 {
            for y in 0..ch {
                let row: Vec<u16> = (0..cw).map(|x| value(plane, x, y)).collect();
                expected.extend(words(&row));
                low[usize::from(plane)].extend(words(&[row, vec![0xffff]].concat()));
            }
        }
        for y in 0..ch {
            let pairs: Vec<u16> = (0..cw)
                .flat_map(|x| [value(1, x, y) << 6, value(2, x, y) << 6])
                .collect();
            p010_uv.extend(words(&[pairs, vec![0x3f, 0x3f]].concat()));
        }
        let expected = md5(&expected);

        let frame = view(3, 3, &mut low, &[8, 6, 6]);
        // SAFETY: the planes hold the rows the view describes.
        let planar = unsafe { checksum(&frame, Chroma::Planar, Samples::Words { shift: 0 }) };
        assert_eq!(planar.unwrap(), expected);
        let mut p010 = [p010_luma, p010_uv];
        let frame = view(3, 3, &mut p010, &[8, 12]);
        // SAFETY: as above.
        let interleaved =
            unsafe { checksum(&frame, Chroma::Interleaved, Samples::Words { shift: 6 }) };
        assert_eq!(interleaved.unwrap(), expected);
    }

    #[test]
    fn odd_pictures_pack_as_even_nv12() {
        // 3x3: luma 4 wide and 4 high once packed, chroma 2x2, interleaved U then V.
        let luma: Vec<u8> = (0..12).collect();
        let (u, v) = (vec![10, 11, 12, 13], vec![20, 21, 22, 23]);
        let mut expected = vec![0, 1, 2, 0, 4, 5, 6, 0, 8, 9, 10, 0, 0, 0, 0, 0];
        expected.extend([10, 20, 11, 21, 12, 22, 13, 23]);
        let mut planar = [luma.clone(), u, v];
        let frame = view(3, 3, &mut planar, &[4, 2, 2]);
        let mut out = Vec::new();
        // SAFETY: the planes hold the rows the view describes.
        assert_eq!(
            unsafe { pack_nv12(&frame, Chroma::Planar, &mut out) }.unwrap(),
            (3, 3)
        );
        assert_eq!(out, expected);
        let mut nv12 = [luma, vec![10, 20, 11, 21, 12, 22, 13, 23]];
        let frame = view(3, 3, &mut nv12, &[4, 4]);
        // SAFETY: as above.
        unsafe { pack_nv12(&frame, Chroma::Interleaved, &mut out) }.unwrap();
        assert_eq!(out, expected);
    }
}
