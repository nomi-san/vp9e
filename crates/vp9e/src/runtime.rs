//! Sessions on either GPU runtime, chosen when the session opens: CUDA on NVIDIA's devices, and
//! Vulkan on any.

use core::ffi::c_void;
use std::time::Duration;

use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::{VulkanDevice, VulkanInstance};
use vp9e_gpu::{DeviceInfo, Gpu};

use vp9e_sys::d3d11::Com;
use vp9e_sys::ffi::windows::d3d11::ID3D11Device;

use crate::codec::Codec;
use crate::rate::RateChange;
use crate::session::{Error, Input, InputId, RawOutput, Session, SessionParams, Ticket};

/// A GPU runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Runtime {
    Cuda,
    Vulkan,
}

/// The Vulkan instance, if the loader is installed and finds a driver.
fn vulkan() -> Result<Option<VulkanInstance>, Error> {
    match VulkanInstance::new() {
        Ok(instance) => Ok(Some(instance)),
        Err(vp9e_gpu::Error::VulkanMissing | vp9e_gpu::Error::NoDevice) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// `runtime`'s devices, in the order [`AnySession::open`] numbers them. A runtime whose driver
/// is not installed has none.
pub fn devices(runtime: Runtime) -> Result<Vec<DeviceInfo>, Error> {
    match runtime {
        Runtime::Cuda => Ok(CudaDevice::devices()?),
        Runtime::Vulkan => {
            let Some(instance) = vulkan()? else {
                return Ok(Vec::new());
            };
            let physical = instance.physical_devices()?;
            Ok(physical
                .into_iter()
                .map(|p| instance.device_info(p))
                .collect())
        }
    }
}

/// A session on either runtime.
#[derive(Debug)]
#[expect(clippy::large_enum_variant, reason = "one per session, opened once")]
pub enum AnySession {
    Cuda(Session<CudaDevice>),
    Vulkan(Session<VulkanDevice>),
}

impl AnySession {
    /// Opens device `index` of `runtime`, numbered as [`devices`] lists them, and a session on it.
    pub fn open(runtime: Runtime, index: usize, params: SessionParams) -> Result<Self, Error> {
        match runtime {
            Runtime::Cuda => {
                if index >= CudaDevice::devices()?.len() {
                    return Err(Error::NoDevice);
                }
                let ordinal = i32::try_from(index).map_err(|_| Error::NoDevice)?;
                Ok(Self::Cuda(Session::new(
                    CudaDevice::open(ordinal)?,
                    params,
                )?))
            }
            Runtime::Vulkan => {
                let instance = vulkan()?.ok_or(Error::NoDevice)?;
                let physical = instance.physical_devices()?;
                let device = *physical.get(index).ok_or(Error::NoDevice)?;
                Ok(Self::Vulkan(Session::new(instance.open(device)?, params)?))
            }
        }
    }

    /// Opens the device of `runtime` that the Direct3D 11 device `device` runs on, found by its
    /// adapter's LUID, and a session on it that takes textures ([`Session::with_d3d11`]). An
    /// adapter no device of the runtime shares, such as a virtual display's, has no device.
    ///
    /// # Safety
    ///
    /// `device` is an `ID3D11Device`, and `fence` is null or an `ID3D11Fence` created shared, on
    /// the same adapter.
    pub unsafe fn open_d3d11(
        runtime: Runtime,
        device: *mut c_void,
        fence: *mut c_void,
        params: SessionParams,
    ) -> Result<Self, Error> {
        // SAFETY: as the caller promises.
        let d3d11 = unsafe { Com::from_borrowed(device.cast::<ID3D11Device>()) }
            .ok_or(Error::InvalidParams)?;
        let luid = d3d11.adapter_luid()?;
        let listed = devices(runtime)?;
        let index = listed
            .iter()
            .position(|info| info.luid == Some(luid))
            .ok_or(Error::NoDevice)?;
        match runtime {
            Runtime::Cuda => {
                let ordinal = i32::try_from(index).map_err(|_| Error::NoDevice)?;
                let gpu = CudaDevice::open(ordinal)?;
                // SAFETY: the GPU is on the device's adapter; the rest as the caller promises.
                Ok(Self::Cuda(unsafe {
                    Session::with_d3d11(gpu, params, device, fence)
                }?))
            }
            Runtime::Vulkan => {
                let instance = vulkan()?.ok_or(Error::NoDevice)?;
                let physical = instance.physical_devices()?;
                let gpu = instance.open(*physical.get(index).ok_or(Error::NoDevice)?)?;
                // SAFETY: as above.
                Ok(Self::Vulkan(unsafe {
                    Session::with_d3d11(gpu, params, device, fence)
                }?))
            }
        }
    }

    /// The device's name.
    pub fn device_name(&self) -> &str {
        match self {
            Self::Cuda(session) => session.gpu().name(),
            Self::Vulkan(session) => session.gpu().name(),
        }
    }

    pub fn params(&self) -> &SessionParams {
        match self {
            Self::Cuda(session) => session.params(),
            Self::Vulkan(session) => session.params(),
        }
    }

    /// [`Session::codec`].
    pub fn codec(&self) -> Codec {
        match self {
            Self::Cuda(session) => session.codec(),
            Self::Vulkan(session) => session.codec(),
        }
    }

    /// [`Session::reconfigure`].
    pub fn reconfigure(&self, change: &RateChange) -> Result<(), Error> {
        match self {
            Self::Cuda(session) => session.reconfigure(change),
            Self::Vulkan(session) => session.reconfigure(change),
        }
    }

    /// [`Session::invalidate`].
    pub fn invalidate(&self, first: Ticket, last: Ticket) -> Result<(), Error> {
        match self {
            Self::Cuda(session) => session.invalidate(first, last),
            Self::Vulkan(session) => session.invalidate(first, last),
        }
    }

    /// [`Session::encode`].
    pub fn encode(&self, input: &Input<'_>) -> Result<Ticket, Error> {
        match self {
            Self::Cuda(session) => session.encode(input),
            Self::Vulkan(session) => session.encode(input),
        }
    }

    /// [`Session::lock_raw`].
    pub fn lock_raw(&self, ticket: Ticket, timeout: Duration) -> Result<RawOutput, Error> {
        match self {
            Self::Cuda(session) => session.lock_raw(ticket, timeout),
            Self::Vulkan(session) => session.lock_raw(ticket, timeout),
        }
    }

    /// [`Session::unlock`].
    pub fn unlock(&self, ticket: Ticket) -> Result<(), Error> {
        match self {
            Self::Cuda(session) => session.unlock(ticket),
            Self::Vulkan(session) => session.unlock(ticket),
        }
    }

    /// [`Session::register_input`].
    ///
    /// # Safety
    ///
    /// As there.
    pub unsafe fn register_input(&self, texture: *mut c_void) -> Result<InputId, Error> {
        // SAFETY: as the caller promises.
        unsafe {
            match self {
                Self::Cuda(session) => session.register_input(texture),
                Self::Vulkan(session) => session.register_input(texture),
            }
        }
    }

    /// [`Session::unregister_input`].
    pub fn unregister_input(&self, input: InputId) -> Result<(), Error> {
        match self {
            Self::Cuda(session) => session.unregister_input(input),
            Self::Vulkan(session) => session.unregister_input(input),
        }
    }

    /// [`Session::completion_event`].
    ///
    /// # Safety
    ///
    /// As there.
    pub unsafe fn completion_event(&self, ticket: Ticket, event: *mut c_void) -> Result<(), Error> {
        // SAFETY: as the caller promises.
        unsafe {
            match self {
                Self::Cuda(session) => session.completion_event(ticket, event),
                Self::Vulkan(session) => session.completion_event(ticket, event),
            }
        }
    }
}
