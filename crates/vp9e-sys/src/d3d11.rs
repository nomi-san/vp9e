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

/// DXGI and Direct3D 11, loaded.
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
}
