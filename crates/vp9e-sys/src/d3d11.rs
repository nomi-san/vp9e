//! Direct3D 11 and DXGI, opened at run time: the adapter walk and device creation.

use core::ffi::c_void;
use core::ptr::{NonNull, null_mut};

use crate::ffi::windows::d3d11::*;
use crate::ffi::windows::d3d11_guids::*;
use crate::library::Library;
use crate::{LoadError, OptionFn};

type CreateDxgiFactory1 =
    unsafe extern "C" fn(riid: *const GUID, factory: *mut *mut c_void) -> HRESULT;
type CreateDevice = <PFN_D3D11_CREATE_DEVICE as OptionFn>::Fn;

/// `DXGI_ERROR_NOT_FOUND`: the end of an enumeration.
const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002_u32 as HRESULT;

/// A failed COM call: the HRESULT as returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HresultError(pub HRESULT);

fn check(hr: HRESULT) -> Result<(), HresultError> {
    if hr >= 0 {
        Ok(())
    } else {
        Err(HresultError(hr))
    }
}

/// An owned COM interface pointer, released on drop.
#[derive(Debug)]
pub struct Com<T> {
    ptr: NonNull<T>,
}

impl<T> Com<T> {
    /// Takes over one reference.
    ///
    /// # Safety
    ///
    /// `ptr` is null or a live interface pointer of type `T` whose reference the caller owns.
    pub unsafe fn from_raw(ptr: *mut T) -> Option<Self> {
        NonNull::new(ptr).map(|ptr| Self { ptr })
    }

    pub fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }
}

impl<T> Drop for Com<T> {
    fn drop(&mut self) {
        let unknown = self.ptr.as_ptr().cast::<IUnknown>();
        // SAFETY: every interface's table begins with IUnknown's, and this owns one reference.
        unsafe {
            if let Some(release) = (*(*unknown).lpVtbl).Release {
                release(unknown);
            }
        }
    }
}

/// One adapter as DXGI describes it.
#[derive(Debug, Clone, Copy)]
pub struct AdapterInfo {
    /// Stable until reboot or driver reload only: rediscover, never persist.
    pub luid: LUID,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_video_memory: u64,
    /// The software rasterizer, which no encoder backend runs on.
    pub software: bool,
    description: [u16; 128],
}

impl AdapterInfo {
    /// The adapter's description, as the driver names it.
    pub fn name(&self) -> String {
        let len = self
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(self.description.len());
        String::from_utf16_lossy(self.description.get(..len).unwrap_or_default())
    }
}

/// DXGI and Direct3D 11, loaded. The devices it creates must not outlive it, which would unload
/// the libraries their code is in, unless the process holds those libraries itself.
#[derive(Debug)]
pub struct D3d11 {
    create_factory: CreateDxgiFactory1,
    create_device: CreateDevice,
    _dxgi: Library,
    _d3d11: Library,
}

impl D3d11 {
    /// Opens both libraries, which every supported Windows version ships.
    pub fn load() -> Result<Self, LoadError> {
        let dxgi = Library::system("dxgi.dll")?;
        let d3d11 = Library::system("d3d11.dll")?;
        // SAFETY: the documented signature of CreateDXGIFactory1.
        let create_factory = unsafe { dxgi.symbol::<CreateDxgiFactory1>(c"CreateDXGIFactory1") }?;
        // SAFETY: the generated typedef is D3D11CreateDevice's signature.
        let create_device = unsafe { d3d11.symbol::<CreateDevice>(c"D3D11CreateDevice") }?;
        Ok(Self {
            create_factory,
            create_device,
            _dxgi: dxgi,
            _d3d11: d3d11,
        })
    }

    /// Every adapter, in DXGI's order, with its description.
    pub fn adapters(&self) -> Result<Vec<(Com<IDXGIAdapter1>, AdapterInfo)>, HresultError> {
        let mut factory: *mut c_void = null_mut();
        // SAFETY: the factory pointer is written on success.
        check(unsafe { (self.create_factory)(&IID_IDXGIFactory1, &mut factory) })?;
        // SAFETY: success hands over one reference to an IDXGIFactory1.
        let factory = unsafe { Com::from_raw(factory.cast::<IDXGIFactory1>()) }
            .ok_or(HresultError(DXGI_ERROR_NOT_FOUND))?;
        // SAFETY: the table belongs to a live factory.
        let table = unsafe { &*(*factory.as_ptr()).lpVtbl };
        let enum_adapters = table
            .EnumAdapters1
            .ok_or(HresultError(DXGI_ERROR_NOT_FOUND))?;

        let mut adapters = Vec::new();
        for index in 0.. {
            let mut adapter: *mut IDXGIAdapter1 = null_mut();
            // SAFETY: the adapter pointer is written on success.
            let hr = unsafe { enum_adapters(factory.as_ptr(), index, &mut adapter) };
            if hr == DXGI_ERROR_NOT_FOUND {
                break;
            }
            check(hr)?;
            // SAFETY: success hands over one reference.
            let Some(adapter) = (unsafe { Com::from_raw(adapter) }) else {
                break;
            };
            // SAFETY: the table belongs to a live adapter.
            let table = unsafe { &*(*adapter.as_ptr()).lpVtbl };
            let get_desc = table.GetDesc1.ok_or(HresultError(DXGI_ERROR_NOT_FOUND))?;
            // SAFETY: the description is plain data.
            let mut desc: DXGI_ADAPTER_DESC1 = unsafe { core::mem::zeroed() };
            // SAFETY: the description is written in full on success.
            check(unsafe { get_desc(adapter.as_ptr(), &mut desc) })?;
            let info = AdapterInfo {
                luid: desc.AdapterLuid,
                vendor_id: desc.VendorId,
                device_id: desc.DeviceId,
                dedicated_video_memory: desc.DedicatedVideoMemory,
                software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE as u32 != 0,
                description: desc.Description,
            };
            adapters.push((adapter, info));
        }
        Ok(adapters)
    }

    /// Creates a device on `adapter`, with BGRA support for the capture formats, at feature level
    /// 11.1 where the driver offers it and 11.0 otherwise.
    pub fn create_device(
        &self,
        adapter: &Com<IDXGIAdapter1>,
    ) -> Result<(Com<ID3D11Device>, Com<ID3D11DeviceContext>), HresultError> {
        let levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut device: *mut ID3D11Device = null_mut();
        let mut context: *mut ID3D11DeviceContext = null_mut();
        // SAFETY: an explicit adapter takes the unknown driver type; the outputs are written on
        // success.
        #[expect(clippy::cast_possible_truncation, reason = "a two-element array")]
        check(unsafe {
            (self.create_device)(
                adapter.as_ptr().cast(),
                D3D_DRIVER_TYPE_UNKNOWN,
                null_mut(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT as u32,
                levels.as_ptr(),
                levels.len() as u32,
                D3D11_SDK_VERSION,
                &mut device,
                null_mut(),
                &mut context,
            )
        })?;
        // SAFETY: success hands over one reference to each.
        let device = unsafe { Com::from_raw(device) }.ok_or(HresultError(DXGI_ERROR_NOT_FOUND))?;
        // SAFETY: as above.
        let context =
            unsafe { Com::from_raw(context) }.ok_or(HresultError(DXGI_ERROR_NOT_FOUND))?;
        Ok((device, context))
    }
}

/// `E_NOINTERFACE`: the object lacks the interface, or the interface the method.
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as HRESULT;

/// `E_INVALIDARG`: data too short for the texture it fills.
const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as HRESULT;

/// `DXGI_ERROR_WAIT_TIMEOUT`: no new desktop frame within the wait.
const DXGI_ERROR_WAIT_TIMEOUT: HRESULT = 0x887A_0027_u32 as HRESULT;

/// `GENERIC_ALL`, the access a shared fence's handle grants.
const GENERIC_ALL: u32 = 0x1000_0000;

/// A COM interface, by its identifier.
pub trait Interface {
    const IID: GUID;
}

macro_rules! interfaces {
    ($($name:ident = $iid:ident,)*) => {
        $(impl Interface for $name {
            const IID: GUID = $iid;
        })*
    };
}

interfaces! {
    ID3D11Device = IID_ID3D11Device,
    ID3D11Device5 = IID_ID3D11Device5,
    ID3D11DeviceContext4 = IID_ID3D11DeviceContext4,
    ID3D11Fence = IID_ID3D11Fence,
    ID3D11Texture2D = IID_ID3D11Texture2D,
    ID3D11VideoContext = IID_ID3D11VideoContext,
    ID3D11VideoDevice = IID_ID3D11VideoDevice,
    IDXGIAdapter1 = IID_IDXGIAdapter1,
    IDXGIDevice = IID_IDXGIDevice,
    IDXGIFactory2 = IID_IDXGIFactory2,
    IDXGIOutput1 = IID_IDXGIOutput1,
    IDXGIOutput5 = IID_IDXGIOutput5,
    IDXGIResource1 = IID_IDXGIResource1,
    IDXGISwapChain1 = IID_IDXGISwapChain1,
}

/// A method of an interface's table, or `E_NOINTERFACE` if the table lacks it.
fn method<F>(f: Option<F>) -> Result<F, HresultError> {
    f.ok_or(HresultError(E_NOINTERFACE))
}

impl<T> Com<T> {
    /// Another interface of the same object.
    pub fn query<U: Interface>(&self) -> Result<Com<U>, HresultError> {
        let unknown = self.ptr.as_ptr().cast::<IUnknown>();
        // SAFETY: every interface's table begins with IUnknown's.
        let query = method(unsafe { (*(*unknown).lpVtbl).QueryInterface })?;
        let mut out: *mut c_void = null_mut();
        // SAFETY: the object is live; on success `out` holds one reference to interface `U::IID`.
        check(unsafe { query(unknown, &U::IID, &mut out) })?;
        // SAFETY: as above.
        unsafe { Com::from_raw(out.cast::<U>()) }.ok_or(HresultError(E_NOINTERFACE))
    }

    /// A reference of its own to the interface `ptr`, which stays the caller's too.
    ///
    /// # Safety
    ///
    /// `ptr` is null or a live interface pointer of type `T`.
    pub unsafe fn from_borrowed(ptr: *mut T) -> Option<Self> {
        let ptr = NonNull::new(ptr)?;
        let unknown = ptr.as_ptr().cast::<IUnknown>();
        // SAFETY: every interface's table begins with IUnknown's; the reference added is the
        // new value's to release.
        unsafe {
            if let Some(add_ref) = (*(*unknown).lpVtbl).AddRef {
                add_ref(unknown);
            }
        }
        Some(Self { ptr })
    }

    /// Another reference to the same interface.
    pub fn clone_ref(&self) -> Self {
        let unknown = self.ptr.as_ptr().cast::<IUnknown>();
        // SAFETY: every interface's table begins with IUnknown's; the new reference is this
        // value's to release.
        unsafe {
            if let Some(add_ref) = (*(*unknown).lpVtbl).AddRef {
                add_ref(unknown);
            }
        }
        Self { ptr: self.ptr }
    }
}

/// An NT handle, closed on drop.
#[derive(Debug)]
pub struct Handle(HANDLE);

impl Handle {
    /// Takes over a handle.
    ///
    /// # Safety
    ///
    /// `handle` is open, and the caller's to give away: nothing else closes it.
    pub unsafe fn from_raw(handle: HANDLE) -> Self {
        Self(handle)
    }

    pub fn as_raw(&self) -> HANDLE {
        self.0
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle is this value's, closed once.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

// SAFETY: an NT handle may be used and closed from any thread.
unsafe impl Send for Handle {}
// SAFETY: as above.
unsafe impl Sync for Handle {}

/// An adapter's locally unique identifier as 8 bytes, the layout Vulkan and CUDA give it in.
pub fn luid_bytes(luid: LUID) -> [u8; 8] {
    let [a, b, c, d] = luid.LowPart.to_le_bytes();
    let [e, f, g, h] = luid.HighPart.to_le_bytes();
    [a, b, c, d, e, f, g, h]
}

/// One output of an adapter, a display, as DXGI describes it.
#[derive(Debug, Clone)]
pub struct OutputInfo {
    /// The display's GDI name, such as `\\.\DISPLAY1`.
    pub name: String,
    /// The desktop rectangle it shows: left, top, right, bottom.
    pub desktop: [i32; 4],
    /// Whether it is part of the desktop.
    pub attached: bool,
}

impl Com<IDXGIAdapter1> {
    /// Every output of the adapter, in DXGI's order.
    pub fn outputs(&self) -> Result<Vec<(Com<IDXGIOutput1>, OutputInfo)>, HresultError> {
        // SAFETY: the table belongs to a live object.
        let enum_outputs = method(unsafe { (*(*self.as_ptr()).lpVtbl).EnumOutputs })?;
        let mut outputs = Vec::new();
        for index in 0.. {
            let mut output: *mut IDXGIOutput = null_mut();
            // SAFETY: the output is written on success, with one reference.
            let hr = unsafe { enum_outputs(self.as_ptr(), index, &mut output) };
            if hr == DXGI_ERROR_NOT_FOUND {
                break;
            }
            check(hr)?;
            // SAFETY: as above.
            let output = unsafe { Com::from_raw(output) }.ok_or(HresultError(E_NOINTERFACE))?;
            let output = output.query::<IDXGIOutput1>()?;
            // SAFETY: the table belongs to a live object.
            let get_desc = method(unsafe { (*(*output.as_ptr()).lpVtbl).GetDesc })?;
            // SAFETY: the description is plain data.
            let mut desc: DXGI_OUTPUT_DESC = unsafe { core::mem::zeroed() };
            // SAFETY: the description is written in full on success.
            check(unsafe { get_desc(output.as_ptr(), &mut desc) })?;
            let len = desc
                .DeviceName
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.DeviceName.len());
            let name = String::from_utf16_lossy(desc.DeviceName.get(..len).unwrap_or_default());
            let r = desc.DesktopCoordinates;
            let info = OutputInfo {
                name,
                desktop: [r.left, r.top, r.right, r.bottom],
                attached: desc.AttachedToDesktop != 0,
            };
            outputs.push((output, info));
        }
        Ok(outputs)
    }
}

impl Com<IDXGIOutput1> {
    /// Duplicates the output's desktop for `device`, a device on its adapter.
    pub fn duplicate(
        &self,
        device: &Com<ID3D11Device>,
    ) -> Result<Com<IDXGIOutputDuplication>, HresultError> {
        // SAFETY: the table belongs to a live object.
        let duplicate = method(unsafe { (*(*self.as_ptr()).lpVtbl).DuplicateOutput })?;
        let mut duplication: *mut IDXGIOutputDuplication = null_mut();
        // SAFETY: the device is live; the duplication is written on success, with one reference.
        check(unsafe { duplicate(self.as_ptr(), device.as_ptr().cast(), &mut duplication) })?;
        // SAFETY: as above.
        unsafe { Com::from_raw(duplication) }.ok_or(HresultError(E_NOINTERFACE))
    }

    /// [`Self::duplicate`], whose frames are BGRA8 whatever the desktop is, an HDR one cut to SDR,
    /// with frames in one of `formats` instead: the desktop's own where it is among them. Windows
    /// refuses it with `DXGI_ERROR_UNSUPPORTED` to a process that is not per-monitor DPI aware.
    pub fn duplicate_in(
        &self,
        device: &Com<ID3D11Device>,
        formats: &[DXGI_FORMAT],
    ) -> Result<Com<IDXGIOutputDuplication>, HresultError> {
        let output = self.query::<IDXGIOutput5>()?;
        let count = u32::try_from(formats.len()).map_err(|_| HresultError(E_INVALIDARG))?;
        // SAFETY: the table belongs to a live object.
        let duplicate = method(unsafe { (*(*output.as_ptr()).lpVtbl).DuplicateOutput1 })?;
        let mut duplication: *mut IDXGIOutputDuplication = null_mut();
        // SAFETY: the device is live and the formats outlive the call; the duplication is written
        // on success, with one reference.
        check(unsafe {
            duplicate(
                output.as_ptr(),
                device.as_ptr().cast(),
                0,
                count,
                formats.as_ptr(),
                &mut duplication,
            )
        })?;
        // SAFETY: as above.
        unsafe { Com::from_raw(duplication) }.ok_or(HresultError(E_NOINTERFACE))
    }
}

impl Com<IDXGIOutputDuplication> {
    /// Waits up to `timeout_ms` for a new desktop frame: `None` if none came, or the frame's
    /// texture and information. The frame is the duplication's until [`Self::release_frame`].
    pub fn acquire_frame(
        &self,
        timeout_ms: u32,
    ) -> Result<Option<(Com<ID3D11Texture2D>, DXGI_OUTDUPL_FRAME_INFO)>, HresultError> {
        // SAFETY: the table belongs to a live object.
        let acquire = method(unsafe { (*(*self.as_ptr()).lpVtbl).AcquireNextFrame })?;
        // SAFETY: the information is plain data.
        let mut info: DXGI_OUTDUPL_FRAME_INFO = unsafe { core::mem::zeroed() };
        let mut resource: *mut IDXGIResource = null_mut();
        // SAFETY: both are written on success, the resource with one reference.
        let hr = unsafe { acquire(self.as_ptr(), timeout_ms, &mut info, &mut resource) };
        if hr == DXGI_ERROR_WAIT_TIMEOUT {
            return Ok(None);
        }
        check(hr)?;
        // SAFETY: as above.
        let resource = unsafe { Com::from_raw(resource) }.ok_or(HresultError(E_NOINTERFACE))?;
        Ok(Some((resource.query::<ID3D11Texture2D>()?, info)))
    }

    /// Hands the frame acquired last back to the desktop.
    pub fn release_frame(&self) -> Result<(), HresultError> {
        // SAFETY: the table belongs to a live object.
        let release = method(unsafe { (*(*self.as_ptr()).lpVtbl).ReleaseFrame })?;
        // SAFETY: the duplication is live.
        check(unsafe { release(self.as_ptr()) })
    }
}

/// The bytes a texture's contents take at `pitch` bytes a row: of the formats here, whose rows are
/// no longer than that. `None` for others.
fn texture_bytes(desc: &D3D11_TEXTURE2D_DESC, pitch: u32) -> Option<usize> {
    let texel = match desc.Format {
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => 4,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
        _ => return None,
    };
    if u64::from(desc.Width) * texel > u64::from(pitch) {
        return None;
    }
    usize::try_from(u64::from(pitch) * u64::from(desc.Height)).ok()
}

impl Com<ID3D11Device> {
    /// The locally unique identifier of the adapter the device runs on.
    pub fn adapter_luid(&self) -> Result<[u8; 8], HresultError> {
        let device = self.query::<IDXGIDevice>()?;
        // SAFETY: the table belongs to a live object.
        let get_adapter = method(unsafe { (*(*device.as_ptr()).lpVtbl).GetAdapter })?;
        let mut adapter: *mut IDXGIAdapter = null_mut();
        // SAFETY: the adapter pointer is written on success, with one reference.
        check(unsafe { get_adapter(device.as_ptr(), &mut adapter) })?;
        // SAFETY: as above.
        let adapter = unsafe { Com::from_raw(adapter) }.ok_or(HresultError(E_NOINTERFACE))?;
        let adapter = adapter.query::<IDXGIAdapter1>()?;
        // SAFETY: the table belongs to a live object.
        let get_desc = method(unsafe { (*(*adapter.as_ptr()).lpVtbl).GetDesc1 })?;
        // SAFETY: the description is plain data.
        let mut desc: DXGI_ADAPTER_DESC1 = unsafe { core::mem::zeroed() };
        // SAFETY: the description is written in full on success.
        check(unsafe { get_desc(adapter.as_ptr(), &mut desc) })?;
        Ok(luid_bytes(desc.AdapterLuid))
    }

    /// Creates a texture, filled from `initial` if given: rows `pitch` bytes apart. Only textures
    /// of BGRA8, R10G10B10A2 and RGBA16F take initial contents here.
    pub fn create_texture(
        &self,
        desc: &D3D11_TEXTURE2D_DESC,
        initial: Option<(&[u8], u32)>,
    ) -> Result<Com<ID3D11Texture2D>, HresultError> {
        let data = match initial {
            Some((bytes, pitch)) => {
                let needed = texture_bytes(desc, pitch).ok_or(HresultError(E_INVALIDARG))?;
                if bytes.len() < needed {
                    return Err(HresultError(E_INVALIDARG));
                }
                Some(D3D11_SUBRESOURCE_DATA {
                    pSysMem: bytes.as_ptr().cast(),
                    SysMemPitch: pitch,
                    SysMemSlicePitch: 0,
                })
            }
            None => None,
        };
        // SAFETY: the table belongs to a live object.
        let create = method(unsafe { (*(*self.as_ptr()).lpVtbl).CreateTexture2D })?;
        let mut texture: *mut ID3D11Texture2D = null_mut();
        let initial = data.as_ref().map_or(core::ptr::null(), core::ptr::from_ref);
        // SAFETY: the description and the initial data, long enough for the texture (checked
        // above), outlive the call; the texture is written on success, with one reference.
        check(unsafe { create(self.as_ptr(), desc, initial, &mut texture) })?;
        // SAFETY: as above.
        unsafe { Com::from_raw(texture) }.ok_or(HresultError(E_NOINTERFACE))
    }

    /// Creates a fence at `initial` that other devices and APIs may open.
    pub fn create_shared_fence(&self, initial: u64) -> Result<Com<ID3D11Fence>, HresultError> {
        let device = self.query::<ID3D11Device5>()?;
        // SAFETY: the table belongs to a live object.
        let create = method(unsafe { (*(*device.as_ptr()).lpVtbl).CreateFence })?;
        let mut fence: *mut c_void = null_mut();
        // SAFETY: the fence is written on success, with one reference to an ID3D11Fence.
        check(unsafe {
            create(
                device.as_ptr(),
                initial,
                D3D11_FENCE_FLAG_SHARED,
                &ID3D11Fence::IID,
                &mut fence,
            )
        })?;
        // SAFETY: as above.
        unsafe { Com::from_raw(fence.cast::<ID3D11Fence>()) }.ok_or(HresultError(E_NOINTERFACE))
    }
}

impl Com<ID3D11Texture2D> {
    pub fn desc(&self) -> Result<D3D11_TEXTURE2D_DESC, HresultError> {
        // SAFETY: the table belongs to a live object.
        let get_desc = method(unsafe { (*(*self.as_ptr()).lpVtbl).GetDesc })?;
        // SAFETY: the description is plain data.
        let mut desc: D3D11_TEXTURE2D_DESC = unsafe { core::mem::zeroed() };
        // SAFETY: the description is written in full.
        unsafe { get_desc(self.as_ptr(), &mut desc) };
        Ok(desc)
    }

    /// An NT handle that opens the texture elsewhere, for reading and writing. The texture must
    /// have been created with `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`.
    pub fn shared_handle(&self) -> Result<Handle, HresultError> {
        let resource = self.query::<IDXGIResource1>()?;
        // SAFETY: the table belongs to a live object.
        let create = method(unsafe { (*(*resource.as_ptr()).lpVtbl).CreateSharedHandle })?;
        let mut handle: HANDLE = null_mut();
        // SAFETY: no security attributes or name; the handle is written on success, and is the
        // caller's to close.
        check(unsafe {
            create(
                resource.as_ptr(),
                core::ptr::null(),
                DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
                core::ptr::null(),
                &mut handle,
            )
        })?;
        Ok(Handle(handle))
    }
}

impl Com<ID3D11Fence> {
    /// An NT handle that opens the fence elsewhere.
    pub fn shared_handle(&self) -> Result<Handle, HresultError> {
        // SAFETY: the table belongs to a live object.
        let create = method(unsafe { (*(*self.as_ptr()).lpVtbl).CreateSharedHandle })?;
        let mut handle: HANDLE = null_mut();
        // SAFETY: as for a texture's handle.
        check(unsafe {
            create(
                self.as_ptr(),
                core::ptr::null(),
                GENERIC_ALL,
                core::ptr::null(),
                &mut handle,
            )
        })?;
        Ok(Handle(handle))
    }

    /// The value the fence has reached.
    pub fn completed_value(&self) -> Result<u64, HresultError> {
        // SAFETY: the table belongs to a live object.
        let get = method(unsafe { (*(*self.as_ptr()).lpVtbl).GetCompletedValue })?;
        // SAFETY: the fence is live.
        Ok(unsafe { get(self.as_ptr()) })
    }

    /// Sets the Win32 event `event` once the fence reaches `value`.
    ///
    /// # Safety
    ///
    /// `event` is an event handle that stays open until it is set or the fence is released.
    pub unsafe fn set_event_on_completion(
        &self,
        value: u64,
        event: HANDLE,
    ) -> Result<(), HresultError> {
        // SAFETY: the table belongs to a live object.
        let set = method(unsafe { (*(*self.as_ptr()).lpVtbl).SetEventOnCompletion })?;
        // SAFETY: the fence is live; the event is the caller's (see above).
        check(unsafe { set(self.as_ptr(), value, event) })
    }
}

impl Com<ID3D11DeviceContext> {
    /// Replaces a BGRA8 texture's contents with `data`: rows `pitch` bytes apart.
    pub fn update_texture(
        &self,
        texture: &Com<ID3D11Texture2D>,
        data: &[u8],
        pitch: u32,
    ) -> Result<(), HresultError> {
        let desc = texture.desc()?;
        let needed = texture_bytes(&desc, pitch).ok_or(HresultError(E_INVALIDARG))?;
        if data.len() < needed {
            return Err(HresultError(E_INVALIDARG));
        }
        // SAFETY: the table belongs to a live object.
        let update = method(unsafe { (*(*self.as_ptr()).lpVtbl).UpdateSubresource })?;
        // SAFETY: the data, long enough for the whole texture (checked above), outlives the
        // call, which copies it.
        unsafe {
            update(
                self.as_ptr(),
                texture.as_ptr().cast(),
                0,
                core::ptr::null(),
                data.as_ptr().cast(),
                pitch,
                0,
            );
        }
        Ok(())
    }

    /// Sets `fence` to `value` once the work recorded on the context so far is done.
    pub fn signal(&self, fence: &Com<ID3D11Fence>, value: u64) -> Result<(), HresultError> {
        let context = self.query::<ID3D11DeviceContext4>()?;
        // SAFETY: the table belongs to a live object.
        let signal = method(unsafe { (*(*context.as_ptr()).lpVtbl).Signal })?;
        // SAFETY: both objects are live.
        check(unsafe { signal(context.as_ptr(), fence.as_ptr(), value) })
    }

    /// Copies `from` into `to`, a texture of the same size and format, on the GPU.
    pub fn copy_texture(
        &self,
        to: &Com<ID3D11Texture2D>,
        from: &Com<ID3D11Texture2D>,
    ) -> Result<(), HresultError> {
        // SAFETY: the table belongs to a live object.
        let copy = method(unsafe { (*(*self.as_ptr()).lpVtbl).CopyResource })?;
        // SAFETY: both textures are live; the runtime checks that they match.
        unsafe { copy(self.as_ptr(), to.as_ptr().cast(), from.as_ptr().cast()) };
        Ok(())
    }

    /// Sends the work recorded so far to the GPU.
    pub fn flush(&self) -> Result<(), HresultError> {
        // SAFETY: the table belongs to a live object.
        let flush = method(unsafe { (*(*self.as_ptr()).lpVtbl).Flush })?;
        // SAFETY: the context is live.
        unsafe { flush(self.as_ptr()) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapters_enumerate_and_hardware_ones_create_devices() {
        let d3d11 = D3d11::load().unwrap();
        let adapters = d3d11.adapters().unwrap();
        // Every Windows machine has at least the software rasterizer.
        assert!(!adapters.is_empty());
        for (adapter, info) in adapters.iter().filter(|(_, info)| !info.software) {
            d3d11
                .create_device(adapter)
                .unwrap_or_else(|e| panic!("{}: {e:?}", info.name()));
        }
    }

    #[test]
    fn texture_contents_have_whole_rows() {
        // SAFETY: plain data, valid as zeroes.
        let mut desc: D3D11_TEXTURE2D_DESC = unsafe { core::mem::zeroed() };
        (desc.Width, desc.Height) = (64, 32);
        for (format, row) in [
            (DXGI_FORMAT_B8G8R8A8_UNORM, 256),
            (DXGI_FORMAT_R10G10B10A2_UNORM, 256),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 512),
        ] {
            desc.Format = format;
            assert_eq!(texture_bytes(&desc, row), Some(row as usize * 32));
            assert_eq!(
                texture_bytes(&desc, row + 16),
                Some((row as usize + 16) * 32)
            );
            assert_eq!(texture_bytes(&desc, row - 4), None, "rows too short");
        }
        desc.Format = DXGI_FORMAT_NV12;
        assert_eq!(texture_bytes(&desc, 256), None, "a format of two planes");
    }

    /// On every hardware adapter: its outputs list with their display names, the device names
    /// its adapter's LUID, fences and BGRA8 textures give NT handles, data too short for a texture
    /// is refused, and a fence the context signals sets a Win32 event. Nothing is captured.
    #[test]
    fn hardware_adapters_share_fences_and_textures() {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let d3d11 = D3d11::load().unwrap();
        for (adapter, info) in d3d11
            .adapters()
            .unwrap()
            .iter()
            .filter(|(_, i)| !i.software)
        {
            let name = info.name();
            for (_, output) in adapter.outputs().unwrap() {
                assert!(output.name.starts_with(r"\\.\"), "{name}: {}", output.name);
            }
            let (device, context) = d3d11.create_device(adapter).unwrap();
            assert_eq!(
                device.adapter_luid().unwrap(),
                luid_bytes(info.luid),
                "{name}"
            );
            let fence = device.create_shared_fence(0).unwrap();
            fence.shared_handle().unwrap();
            {
                let format = DXGI_FORMAT_B8G8R8A8_UNORM;
                let desc = D3D11_TEXTURE2D_DESC {
                    Width: 64,
                    Height: 32,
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
                    MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED)
                        as u32,
                };
                let pixels = vec![7u8; 256 * 48];
                let texture = device.create_texture(&desc, Some((&pixels, 256))).unwrap();
                assert_eq!(texture.desc().unwrap().Format, format, "{name}");
                texture.shared_handle().unwrap();
                context.update_texture(&texture, &pixels, 256).unwrap();
                let short = pixels.get(..100).unwrap();
                assert!(
                    context.update_texture(&texture, short, 256).is_err(),
                    "{name}"
                );
                assert!(
                    device.create_texture(&desc, Some((short, 256))).is_err(),
                    "{name}"
                );
            }
            context.signal(&fence, 5).unwrap();
            context.flush().unwrap();
            // SAFETY: a manual-reset event, not set, without a name or security attributes.
            let event = Handle(unsafe { CreateEventW(core::ptr::null(), 1, 0, core::ptr::null()) });
            // SAFETY: the event stays open until the fence is released below.
            unsafe { fence.set_event_on_completion(5, event.as_raw()) }.unwrap();
            // SAFETY: the event is live.
            assert_eq!(
                unsafe { WaitForSingleObject(event.as_raw(), 10_000) },
                WAIT_OBJECT_0
            );
            assert_eq!(fence.completed_value().unwrap(), 5, "{name}");
        }
    }
}
