//! NVENC, opened from `nvEncodeAPI64.dll` at run time. vp9e drives it in
//! motion-estimation-only mode as an optional source of motion candidates; nothing here encodes.

use crate::LoadError;
use crate::ffi::windows::nvenc::*;
use crate::ffi::windows::nvenc_versions::NV_ENCODE_API_FUNCTION_LIST_VER;
use crate::library::Library;

type GetMaxSupportedVersion = unsafe extern "C" fn(version: *mut u32) -> NVENCSTATUS;
type CreateInstance =
    unsafe extern "C" fn(functions: *mut NV_ENCODE_API_FUNCTION_LIST) -> NVENCSTATUS;

/// The NVENC library, loaded.
#[derive(Debug)]
pub struct Nvenc {
    get_max_supported_version: GetMaxSupportedVersion,
    create_instance: CreateInstance,
    _library: Library,
}

/// A failed NVENC call: the status as the library returned it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvencError(pub NVENCSTATUS);

fn check(status: NVENCSTATUS) -> Result<(), NvencError> {
    if status == NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(NvencError(status))
    }
}

impl Nvenc {
    /// The interface version the bindings were generated against, `(major, minor)`. Every
    /// structure carries it, so it is the oldest driver interface this build can talk to.
    pub const HEADER_VERSION: (u32, u32) = (NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);

    /// Opens the library. A machine without NVIDIA's driver reports [`LoadError::Missing`].
    pub fn load() -> Result<Self, LoadError> {
        let library = Library::system("nvEncodeAPI64.dll")?;
        // SAFETY: both signatures are the header's.
        let get_max_supported_version = unsafe {
            library.symbol::<GetMaxSupportedVersion>(c"NvEncodeAPIGetMaxSupportedVersion")
        }?;
        // SAFETY: as above.
        let create_instance =
            unsafe { library.symbol::<CreateInstance>(c"NvEncodeAPICreateInstance") }?;
        Ok(Self {
            get_max_supported_version,
            create_instance,
            _library: library,
        })
    }

    /// The newest interface version the installed driver supports, `(major, minor)`.
    pub fn max_supported_version(&self) -> Result<(u32, u32), NvencError> {
        let mut version = 0u32;
        // SAFETY: the library writes one u32.
        check(unsafe { (self.get_max_supported_version)(&mut version) })?;
        Ok((version >> 4, version & 0xf))
    }

    /// The driver's function table, at the header's interface version.
    pub fn functions(&self) -> Result<NV_ENCODE_API_FUNCTION_LIST, NvencError> {
        // SAFETY: the table is plain data, and all-zero is the state the interface expects
        // before it is filled in.
        let mut list: NV_ENCODE_API_FUNCTION_LIST = unsafe { core::mem::zeroed() };
        list.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        // SAFETY: the table is stamped with its version, which is how the library sizes it.
        check(unsafe { (self.create_instance)(&mut list) })?;
        Ok(list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn the_driver_accepts_the_header_interface_and_has_motion_estimation_only() {
        let nvenc = Nvenc::load().unwrap();
        let supported = nvenc.max_supported_version().unwrap();
        assert!(
            supported >= Nvenc::HEADER_VERSION,
            "driver supports {supported:?}"
        );
        let functions = nvenc.functions().unwrap();
        assert!(functions.nvEncOpenEncodeSessionEx.is_some());
        assert!(functions.nvEncRunMotionEstimationOnly.is_some());
        assert!(functions.nvEncCreateMVBuffer.is_some());
    }
}
