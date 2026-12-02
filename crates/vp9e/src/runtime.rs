//! Sessions on either GPU runtime, chosen when the session opens: CUDA on NVIDIA's devices, and
//! Vulkan on any.

use std::time::Duration;

use vp9e_gpu::cuda::CudaDevice;
use vp9e_gpu::vulkan::{VulkanDevice, VulkanInstance};
use vp9e_gpu::{DeviceInfo, Gpu};

use crate::session::{Error, Input, RawOutput, Session, SessionParams, Ticket};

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
}
