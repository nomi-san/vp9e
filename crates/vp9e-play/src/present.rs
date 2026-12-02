//! The live window: a flip-model swap chain on a Direct3D 11 device, and that device's video
//! processor, which converts each picture from BT.709 limited-range YUV and scales it into the
//! swap chain's buffer, without shaders. A picture of the device's own decoder (d3d11va) is
//! blitted where it lies; a picture in memory is copied to the device first.

use core::ffi::c_void;
use core::ptr::{null, null_mut};
use std::collections::HashMap;

use vp9e_sys::d3d11::{Com, D3d11, Interface};
use vp9e_sys::ffi::windows::d3d11 as d3d;
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRect, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, GetClientRect, IDC_ARROW, LoadCursorW, MSG, PM_REMOVE, PeekMessageW,
    PostQuitMessage, RegisterClassW, TranslateMessage, WM_DESTROY, WM_QUIT, WNDCLASSW,
    WS_OVERLAPPEDWINDOW, WS_POPUP, WS_VISIBLE,
};

use crate::lavc::Picture;

fn check(what: &str, hr: d3d::HRESULT) -> Result<(), String> {
    if hr >= 0 {
        Ok(())
    } else {
        Err(format!("{what}: HRESULT {hr:#010x}"))
    }
}

fn method<F>(what: &str, f: Option<F>) -> Result<F, String> {
    f.ok_or(format!("{what}: no such method"))
}

/// A pointer a COM call handed over with one reference, owned.
fn owned<T>(what: &str, ptr: *mut T) -> Result<Com<T>, String> {
    // SAFETY: the callers pass pointers that a successful call wrote, each with one reference.
    unsafe { Com::from_raw(ptr) }.ok_or(format!("{what}: no object"))
}

/// A top-level window, destroyed on drop.
pub(crate) struct Window {
    hwnd: HWND,
}

unsafe extern "system" fn procedure(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_DESTROY {
        // SAFETY: ends this thread's message loop.
        unsafe { PostQuitMessage(0) };
        return 0;
    }
    // SAFETY: everything else as Windows does it.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

impl Window {
    /// A window for pictures of `width` x `height`: borderless over the desktop rectangle `at`
    /// (x, y, width, height), or a normal one whose inside is the pictures' size.
    pub(crate) fn open(at: Option<[i32; 4]>, width: usize, height: usize) -> Result<Self, String> {
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (class, title) = (wide("vp9e-play"), wide("vp9e-play"));
        let size = |v: usize| i32::try_from(v).map_err(|_| "a picture too large".to_owned());
        // SAFETY: plain calls into user32 with live strings; a class that is already registered
        // is refused, which is harmless.
        unsafe {
            let instance = GetModuleHandleW(null());
            let class_info = WNDCLASSW {
                style: 0,
                lpfnWndProc: Some(procedure),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: instance,
                hIcon: null_mut(),
                hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class.as_ptr(),
            };
            RegisterClassW(&class_info);
            let (style, [x, y, w, h]) = match at {
                Some(rect) => (WS_POPUP | WS_VISIBLE, rect),
                None => {
                    let mut rect = RECT {
                        left: 0,
                        top: 0,
                        right: size(width)?,
                        bottom: size(height)?,
                    };
                    AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, 0);
                    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
                    (
                        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                        [CW_USEDEFAULT, CW_USEDEFAULT, w, h],
                    )
                }
            };
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                style,
                x,
                y,
                w,
                h,
                null_mut(),
                null_mut(),
                instance,
                null(),
            );
            if hwnd.is_null() {
                return Err(format!(
                    "the window could not be created: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self { hwnd })
        }
    }

    /// Handles the window's messages; false once it is closed.
    pub(crate) fn pump(&self) -> bool {
        // SAFETY: the message is written before it is read.
        unsafe {
            let mut message: MSG = core::mem::zeroed();
            while PeekMessageW(&mut message, null_mut(), 0, 0, PM_REMOVE) != 0 {
                if message.message == WM_QUIT {
                    return false;
                }
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
        true
    }

    fn client(&self) -> Result<(u32, u32), String> {
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        // SAFETY: the window is live and the rectangle written.
        if unsafe { GetClientRect(self.hwnd, &mut rect) } == 0 {
            return Err("the window has no size".to_owned());
        }
        let side = |v: i32| u32::try_from(v.max(1)).map_err(|_| "a window too large".to_owned());
        Ok((side(rect.right - rect.left)?, side(rect.bottom - rect.top)?))
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the window is this value's.
        unsafe { DestroyWindow(self.hwnd) };
    }
}

/// The swap chain and the video processor that fills it, on one device.
pub(crate) struct Presenter {
    context: Com<d3d::ID3D11DeviceContext>,
    video_device: Com<d3d::ID3D11VideoDevice>,
    video_context: Com<d3d::ID3D11VideoContext>,
    enumerator: Com<d3d::ID3D11VideoProcessorEnumerator>,
    processor: Com<d3d::ID3D11VideoProcessor>,
    swap_chain: Com<d3d::IDXGISwapChain1>,
    /// The swap chain's buffer 0, which in Direct3D 11 stays the one to draw into.
    output: Com<d3d::ID3D11VideoProcessorOutputView>,
    /// Input views of the decoder's texture slices, by texture and slice, made once each.
    inputs: HashMap<(usize, u32), Com<d3d::ID3D11VideoProcessorInputView>>,
    /// For pictures in memory: a texture the processor reads, and one the CPU writes that is
    /// copied into it.
    upload: Option<Upload>,
    device: Com<d3d::ID3D11Device>,
    /// Holds Direct3D 11 loaded for a device of this player's own.
    _d3d11: Option<D3d11>,
}

struct Upload {
    staging: Com<d3d::ID3D11Texture2D>,
    texture: Com<d3d::ID3D11Texture2D>,
    view: Com<d3d::ID3D11VideoProcessorInputView>,
}

impl Presenter {
    /// A presenter for `picture`'s kind: on the decoder's device for a texture, on a device of
    /// the first adapter for a picture in memory.
    pub(crate) fn new(window: &Window, picture: &Picture<'_>) -> Result<Self, String> {
        let (device, d3d11, width, height) = match *picture {
            Picture::Texture {
                texture,
                width,
                height,
                ..
            } => {
                let texture = texture.cast::<d3d::ID3D11Texture2D>();
                // SAFETY: the decoder's texture is live while the picture is; the device comes
                // back with a reference of its own.
                let device = unsafe {
                    let get = method("GetDevice", (*(*texture).lpVtbl).GetDevice)?;
                    let mut device = null_mut();
                    get(texture, &mut device);
                    device
                };
                (owned("GetDevice", device)?, None, width, height)
            }
            Picture::Nv12 { width, height, .. } => {
                let d3d11 = D3d11::load().map_err(|e| format!("Direct3D 11: {e}"))?;
                let adapters = d3d11.adapters().map_err(|e| format!("DXGI: {e:?}"))?;
                let (adapter, _) = adapters
                    .iter()
                    .find(|(_, info)| !info.software)
                    .ok_or("no hardware adapter")?;
                let (device, _) = d3d11
                    .create_device(adapter)
                    .map_err(|e| format!("Direct3D 11: {e:?}"))?;
                (device, Some(d3d11), width, height)
            }
        };
        let (output_width, output_height) = window.client()?;
        let dimension = |v: usize| u32::try_from(v).map_err(|_| "a picture too large".to_owned());
        let (width, height) = (dimension(width)?, dimension(height)?);

        // SAFETY: COM calls on live objects through their tables; every object written comes
        // back with one reference, which `owned` takes.
        unsafe {
            let get_context = method(
                "GetImmediateContext",
                (*(*device.as_ptr()).lpVtbl).GetImmediateContext,
            )?;
            let mut context = null_mut();
            get_context(device.as_ptr(), &mut context);
            let context = owned("GetImmediateContext", context)?;
            let video_device = device
                .query::<d3d::ID3D11VideoDevice>()
                .map_err(|e| format!("the device has no video processor: {e:?}"))?;
            let video_context = context
                .query::<d3d::ID3D11VideoContext>()
                .map_err(|e| format!("the device has no video processor: {e:?}"))?;
            let video = &*(*video_device.as_ptr()).lpVtbl;

            let rate = d3d::DXGI_RATIONAL {
                Numerator: 60,
                Denominator: 1,
            };
            let content = d3d::D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
                InputFrameFormat: d3d::D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
                InputFrameRate: rate,
                InputWidth: width,
                InputHeight: height,
                OutputFrameRate: rate,
                OutputWidth: output_width,
                OutputHeight: output_height,
                Usage: d3d::D3D11_VIDEO_USAGE_PLAYBACK_NORMAL,
            };
            let create = method(
                "CreateVideoProcessorEnumerator",
                video.CreateVideoProcessorEnumerator,
            )?;
            let mut enumerator = null_mut();
            check(
                "CreateVideoProcessorEnumerator",
                create(video_device.as_ptr(), &content, &mut enumerator),
            )?;
            let enumerator = owned("CreateVideoProcessorEnumerator", enumerator)?;
            let create = method("CreateVideoProcessor", video.CreateVideoProcessor)?;
            let mut processor = null_mut();
            check(
                "CreateVideoProcessor",
                create(
                    video_device.as_ptr(),
                    enumerator.as_ptr(),
                    0,
                    &mut processor,
                ),
            )?;
            let processor = owned("CreateVideoProcessor", processor)?;

            let swap_chain = swap_chain(&device, window, output_width, output_height)?;
            let get_buffer = method("GetBuffer", (*(*swap_chain.as_ptr()).lpVtbl).GetBuffer)?;
            let mut buffer: *mut c_void = null_mut();
            check(
                "GetBuffer",
                get_buffer(
                    swap_chain.as_ptr(),
                    0,
                    &d3d::ID3D11Texture2D::IID,
                    &mut buffer,
                ),
            )?;
            let buffer = owned("GetBuffer", buffer.cast::<d3d::ID3D11Texture2D>())?;
            let view = d3d::D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
                ViewDimension: d3d::D3D11_VPOV_DIMENSION_TEXTURE2D,
                __bindgen_anon_1: d3d::D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC__bindgen_ty_1 {
                    Texture2D: d3d::D3D11_TEX2D_VPOV { MipSlice: 0 },
                },
            };
            let create = method(
                "CreateVideoProcessorOutputView",
                video.CreateVideoProcessorOutputView,
            )?;
            let mut output = null_mut();
            check(
                "CreateVideoProcessorOutputView",
                create(
                    video_device.as_ptr(),
                    buffer.as_ptr().cast(),
                    enumerator.as_ptr(),
                    &view,
                    &mut output,
                ),
            )?;
            let output = owned("CreateVideoProcessorOutputView", output)?;

            // The picture as the encoder codes it: progressive, BT.709 limited range, the
            // visible rectangle only (a decoder's texture is often larger); out as full-range
            // RGB filling the window, with none of the driver's own enhancements.
            let vc = &*(*video_context.as_ptr()).lpVtbl;
            let (vcp, pp) = (video_context.as_ptr(), processor.as_ptr());
            method(
                "SetStreamFrameFormat",
                vc.VideoProcessorSetStreamFrameFormat,
            )?(vcp, pp, 0, d3d::D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
            method(
                "SetStreamAutoProcessingMode",
                vc.VideoProcessorSetStreamAutoProcessingMode,
            )?(vcp, pp, 0, 0);
            let input_space = d3d::D3D11_VIDEO_PROCESSOR_COLOR_SPACE {
                _bitfield_align_1: [],
                _bitfield_1: d3d::D3D11_VIDEO_PROCESSOR_COLOR_SPACE::new_bitfield_1(
                    0,
                    0,
                    1,
                    0,
                    d3d::D3D11_VIDEO_PROCESSOR_NOMINAL_RANGE_16_235 as u32,
                    0,
                ),
            };
            method("SetStreamColorSpace", vc.VideoProcessorSetStreamColorSpace)?(
                vcp,
                pp,
                0,
                &input_space,
            );
            let output_space = d3d::D3D11_VIDEO_PROCESSOR_COLOR_SPACE {
                _bitfield_align_1: [],
                _bitfield_1: d3d::D3D11_VIDEO_PROCESSOR_COLOR_SPACE::new_bitfield_1(
                    0, 0, 1, 0, 0, 0,
                ),
            };
            method("SetOutputColorSpace", vc.VideoProcessorSetOutputColorSpace)?(
                vcp,
                pp,
                &output_space,
            );
            let rect = |w: u32, h: u32| d3d::RECT {
                left: 0,
                top: 0,
                right: i32::try_from(w).unwrap_or(i32::MAX),
                bottom: i32::try_from(h).unwrap_or(i32::MAX),
            };
            method("SetStreamSourceRect", vc.VideoProcessorSetStreamSourceRect)?(
                vcp,
                pp,
                0,
                1,
                &rect(width, height),
            );
            let target = rect(output_width, output_height);
            method("SetStreamDestRect", vc.VideoProcessorSetStreamDestRect)?(
                vcp, pp, 0, 1, &target,
            );
            method("SetOutputTargetRect", vc.VideoProcessorSetOutputTargetRect)?(
                vcp, pp, 1, &target,
            );

            Ok(Self {
                context,
                video_device,
                video_context,
                enumerator,
                processor,
                swap_chain,
                output,
                inputs: HashMap::new(),
                upload: None,
                device,
                _d3d11: d3d11,
            })
        }
    }

    /// Blits a picture into the swap chain and presents it.
    pub(crate) fn show(&mut self, picture: &Picture<'_>) -> Result<(), String> {
        let view = match *picture {
            Picture::Texture { texture, slice, .. } => self.input(texture, slice)?,
            Picture::Nv12 {
                data,
                width,
                height,
            } => self.upload(data, width, height)?,
        };
        // SAFETY: COM calls on live objects; the stream names a live input view.
        unsafe {
            let stream = d3d::D3D11_VIDEO_PROCESSOR_STREAM {
                Enable: 1,
                OutputIndex: 0,
                InputFrameOrField: 0,
                PastFrames: 0,
                FutureFrames: 0,
                ppPastSurfaces: null_mut(),
                pInputSurface: view,
                ppFutureSurfaces: null_mut(),
                ppPastSurfacesRight: null_mut(),
                pInputSurfaceRight: null_mut(),
                ppFutureSurfacesRight: null_mut(),
            };
            let blt = method(
                "VideoProcessorBlt",
                (*(*self.video_context.as_ptr()).lpVtbl).VideoProcessorBlt,
            )?;
            check(
                "VideoProcessorBlt",
                blt(
                    self.video_context.as_ptr(),
                    self.processor.as_ptr(),
                    self.output.as_ptr(),
                    0,
                    1,
                    &stream,
                ),
            )?;
            let present = method("Present", (*(*self.swap_chain.as_ptr()).lpVtbl).Present)?;
            check("Present", present(self.swap_chain.as_ptr(), 0, 0))
        }
    }

    /// The input view of a slice of the decoder's texture.
    fn input(
        &mut self,
        texture: *mut c_void,
        slice: u32,
    ) -> Result<*mut d3d::ID3D11VideoProcessorInputView, String> {
        if let Some(view) = self.inputs.get(&(texture.addr(), slice)) {
            return Ok(view.as_ptr());
        }
        let view = self.create_input(texture.cast(), slice)?;
        let ptr = view.as_ptr();
        self.inputs.insert((texture.addr(), slice), view);
        Ok(ptr)
    }

    fn create_input(
        &self,
        texture: *mut d3d::ID3D11Texture2D,
        slice: u32,
    ) -> Result<Com<d3d::ID3D11VideoProcessorInputView>, String> {
        let desc = d3d::D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
            FourCC: 0,
            ViewDimension: d3d::D3D11_VPIV_DIMENSION_TEXTURE2D,
            __bindgen_anon_1: d3d::D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC__bindgen_ty_1 {
                Texture2D: d3d::D3D11_TEX2D_VPIV {
                    MipSlice: 0,
                    ArraySlice: slice,
                },
            },
        };
        // SAFETY: the texture is live; the view, written on success, holds its own reference.
        unsafe {
            let create = method(
                "CreateVideoProcessorInputView",
                (*(*self.video_device.as_ptr()).lpVtbl).CreateVideoProcessorInputView,
            )?;
            let mut view = null_mut();
            check(
                "CreateVideoProcessorInputView",
                create(
                    self.video_device.as_ptr(),
                    texture.cast(),
                    self.enumerator.as_ptr(),
                    &desc,
                    &mut view,
                ),
            )?;
            owned("CreateVideoProcessorInputView", view)
        }
    }

    /// Copies an NV12 picture to the device and returns the input view that reads it.
    fn upload(
        &mut self,
        data: &[u8],
        width: usize,
        height: usize,
    ) -> Result<*mut d3d::ID3D11VideoProcessorInputView, String> {
        let (even_width, even_height) = (width.next_multiple_of(2), height.next_multiple_of(2));
        if self.upload.is_none() {
            let side = |v: usize| u32::try_from(v).map_err(|_| "a picture too large".to_owned());
            let mut desc = d3d::D3D11_TEXTURE2D_DESC {
                Width: side(even_width)?,
                Height: side(even_height)?,
                MipLevels: 1,
                ArraySize: 1,
                Format: d3d::DXGI_FORMAT_NV12,
                SampleDesc: d3d::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: d3d::D3D11_USAGE_DEFAULT,
                // Bound as a decoder's pictures are: NVIDIA's video processor refuses an NV12
                // texture bound only as a shader resource.
                BindFlags: d3d::D3D11_BIND_DECODER as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let texture = self
                .device
                .create_texture(&desc, None)
                .map_err(|e| format!("an NV12 texture: {e:?}"))?;
            desc.Usage = d3d::D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = d3d::D3D11_CPU_ACCESS_WRITE as u32;
            let staging = self
                .device
                .create_texture(&desc, None)
                .map_err(|e| format!("an NV12 staging texture: {e:?}"))?;
            let view = self.create_input(texture.as_ptr(), 0)?;
            self.upload = Some(Upload {
                staging,
                texture,
                view,
            });
        }
        let upload = self.upload.as_ref().ok_or("no upload texture")?;
        let rows = even_height + even_height / 2;
        if data.len() < even_width * rows {
            return Err("a picture shorter than its size".to_owned());
        }
        // SAFETY: the staging texture is mapped for writing, `RowPitch` bytes a row with the
        // chroma rows after the luma rows, as NV12 maps; every row written lies inside it, and
        // it is unmapped before the copy reads it.
        unsafe {
            let table = &*(*self.context.as_ptr()).lpVtbl;
            let staging = upload.staging.as_ptr().cast::<d3d::ID3D11Resource>();
            let mut mapped: d3d::D3D11_MAPPED_SUBRESOURCE = core::mem::zeroed();
            check(
                "Map",
                method("Map", table.Map)?(
                    self.context.as_ptr(),
                    staging,
                    0,
                    d3d::D3D11_MAP_WRITE,
                    0,
                    &mut mapped,
                ),
            )?;
            let pitch = mapped.RowPitch as usize;
            for row in 0..rows {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr().add(row * even_width),
                    mapped.pData.cast::<u8>().add(row * pitch),
                    even_width,
                );
            }
            method("Unmap", table.Unmap)?(self.context.as_ptr(), staging, 0);
            method("CopyResource", table.CopyResource)?(
                self.context.as_ptr(),
                upload.texture.as_ptr().cast(),
                staging,
            );
        }
        Ok(upload.view.as_ptr())
    }
}

/// A flip-model swap chain for `window` on `device`, from the factory of the device's adapter.
fn swap_chain(
    device: &Com<d3d::ID3D11Device>,
    window: &Window,
    width: u32,
    height: u32,
) -> Result<Com<d3d::IDXGISwapChain1>, String> {
    let dxgi = device
        .query::<d3d::IDXGIDevice>()
        .map_err(|e| format!("IDXGIDevice: {e:?}"))?;
    // SAFETY: COM calls on live objects; each object written comes back with one reference.
    unsafe {
        let get_adapter = method("GetAdapter", (*(*dxgi.as_ptr()).lpVtbl).GetAdapter)?;
        let mut adapter = null_mut();
        check("GetAdapter", get_adapter(dxgi.as_ptr(), &mut adapter))?;
        let adapter = owned("GetAdapter", adapter)?
            .query::<d3d::IDXGIAdapter1>()
            .map_err(|e| format!("IDXGIAdapter1: {e:?}"))?;
        let get_parent = method("GetParent", (*(*adapter.as_ptr()).lpVtbl).GetParent)?;
        let mut factory: *mut c_void = null_mut();
        check(
            "GetParent",
            get_parent(adapter.as_ptr(), &d3d::IDXGIFactory2::IID, &mut factory),
        )?;
        let factory = owned("GetParent", factory.cast::<d3d::IDXGIFactory2>())?;
        let desc = d3d::DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: d3d::DXGI_FORMAT_B8G8R8A8_UNORM,
            Stereo: 0,
            SampleDesc: d3d::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: d3d::DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: d3d::DXGI_SCALING_STRETCH,
            SwapEffect: d3d::DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: d3d::DXGI_ALPHA_MODE_IGNORE,
            Flags: 0,
        };
        let create = method(
            "CreateSwapChainForHwnd",
            (*(*factory.as_ptr()).lpVtbl).CreateSwapChainForHwnd,
        )?;
        let mut swap_chain = null_mut();
        check(
            "CreateSwapChainForHwnd",
            create(
                factory.as_ptr(),
                device.as_ptr().cast(),
                window.hwnd.cast(),
                &desc,
                null(),
                null_mut(),
                &mut swap_chain,
            ),
        )?;
        owned("CreateSwapChainForHwnd", swap_chain)
    }
}
