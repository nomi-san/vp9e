//! Sessions on an application's Direct3D 11 device: textures of its adapter as inputs, its fence
//! to wait for before reading one, and a fence of the session's on its device, set as each frame
//! is done.

use core::ffi::c_void;
use std::sync::{Mutex, MutexGuard, PoisonError};

use vp9e_gpu::{Gpu, TextureFormat};
use vp9e_sys::d3d11::{Com, HresultError};
use vp9e_sys::ffi::windows::d3d11::{
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT, ID3D11Device, ID3D11Fence, ID3D11Texture2D,
};

use crate::session::{Error, InputId, Ticket};

impl From<HresultError> for Error {
    fn from(error: HresultError) -> Self {
        Self::Direct3d(error.0)
    }
}

/// A Direct3D 11 fence, used from any thread.
struct Fence(Com<ID3D11Fence>);

// SAFETY: a fence's methods are free-threaded, as those of every Direct3D 11 object but a device
// context are, and so is its release.
unsafe impl Send for Fence {}
// SAFETY: as above.
unsafe impl Sync for Fence {}

/// A texture registered with a session, and its format.
pub(crate) type Registered<G> = (<G as Gpu>::Texture, TextureFormat);

/// What a session on an application's Direct3D 11 device keeps.
pub(crate) struct Link<G: Gpu> {
    /// The application's fence, which it signals once a texture holds its picture.
    pub(crate) input: Option<G::Fence>,
    /// The session's fence on the application's device, which each frame sets to its ticket plus
    /// one once it is done; and the GPU's import of it, which sets it.
    completion: Fence,
    pub(crate) completion_in: G::Fence,
    /// The textures registered, by input; `None` once unregistered.
    textures: Mutex<Vec<Option<Registered<G>>>>,
}

impl<G: Gpu> Link<G> {
    /// The link to `device`, and to `fence` if it is not null.
    ///
    /// # Safety
    ///
    /// `device` is an `ID3D11Device` on `gpu`'s adapter, and `fence` is null or an
    /// `ID3D11Fence` created shared, on the same adapter.
    pub(crate) unsafe fn new(
        gpu: &G,
        device: *mut c_void,
        fence: *mut c_void,
    ) -> Result<Self, Error> {
        // SAFETY: as the caller promises.
        let device = unsafe { Com::from_borrowed(device.cast::<ID3D11Device>()) }
            .ok_or(Error::InvalidParams)?;
        let completion = device.create_shared_fence(0)?;
        let handle = completion.shared_handle()?;
        // SAFETY: the handle is a fence's on the device's adapter, which is `gpu`'s.
        let completion_in = unsafe { gpu.import_fence(handle.as_raw()) }?;
        // SAFETY: as the caller promises.
        let input = match unsafe { Com::from_borrowed(fence.cast::<ID3D11Fence>()) } {
            Some(fence) => {
                let handle = fence.shared_handle()?;
                // SAFETY: as above.
                Some(unsafe { gpu.import_fence(handle.as_raw()) }?)
            }
            None => None,
        };
        Ok(Self {
            input,
            completion: Fence(completion),
            completion_in,
            textures: Mutex::new(Vec::new()),
        })
    }

    /// The textures registered, locked.
    pub(crate) fn textures(&self) -> MutexGuard<'_, Vec<Option<Registered<G>>>> {
        self.textures.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Registers `texture`, which must be of `width` by `height`, created shareable by NT handle
    /// and BGRA8 or, if `hdr`, RGBA16F or R10G10B10A2.
    ///
    /// # Safety
    ///
    /// `texture` is an `ID3D11Texture2D` on `gpu`'s adapter.
    pub(crate) unsafe fn register(
        &self,
        gpu: &G,
        texture: *mut c_void,
        (width, height): (usize, usize),
        hdr: bool,
    ) -> Result<InputId, Error> {
        // SAFETY: as the caller promises.
        let texture = unsafe { Com::from_borrowed(texture.cast::<ID3D11Texture2D>()) }
            .ok_or(Error::InvalidInput)?;
        let desc = texture.desc()?;
        let format = match desc.Format {
            DXGI_FORMAT_B8G8R8A8_UNORM if !hdr => TextureFormat::Bgra8,
            DXGI_FORMAT_R16G16B16A16_FLOAT if hdr => TextureFormat::Rgba16f,
            DXGI_FORMAT_R10G10B10A2_UNORM if hdr => TextureFormat::Rgb10a2,
            _ => return Err(Error::Unsupported),
        };
        let shareable = desc.MiscFlags & D3D11_RESOURCE_MISC_SHARED_NTHANDLE as u32 != 0;
        let size = (usize::try_from(desc.Width), usize::try_from(desc.Height));
        if size != (Ok(width), Ok(height))
            || (desc.MipLevels, desc.ArraySize, desc.SampleDesc.Count) != (1, 1, 1)
            || !shareable
        {
            return Err(Error::InvalidInput);
        }
        let handle = texture.shared_handle()?;
        // SAFETY: the handle is a texture's of that size and format, on `gpu`'s adapter.
        let imported =
            unsafe { gpu.import_texture(handle.as_raw(), desc.Width, desc.Height, format) }?;
        let mut textures = self.textures();
        let index = match textures.iter().position(Option::is_none) {
            Some(free) => free,
            None => {
                textures.push(None);
                textures.len() - 1
            }
        };
        let id = InputId(u32::try_from(index).map_err(|_| Error::InvalidInput)?);
        if let Some(entry) = textures.get_mut(index) {
            *entry = Some((imported, format));
        }
        Ok(id)
    }

    /// Unregisters a texture, once the frames already submitted are done with it.
    pub(crate) fn unregister(&self, input: InputId) -> Result<(), Error> {
        let index = usize::try_from(input.0).map_err(|_| Error::UnknownInput)?;
        let taken = self
            .textures()
            .get_mut(index)
            .and_then(Option::take)
            .ok_or(Error::UnknownInput)?;
        // Dropped with the registry unlocked: it waits for the work submitted so far.
        drop(taken);
        Ok(())
    }

    /// Whether the completion fence says the frame of `ticket` is done.
    pub(crate) fn done(&self, ticket: Ticket) -> bool {
        self.completion
            .0
            .completed_value()
            .is_ok_and(|value| value > ticket.0)
    }

    /// Sets `event` once the frame of `ticket` is done.
    ///
    /// # Safety
    ///
    /// `event` is an event handle that stays open until it is set or the session is dropped.
    pub(crate) unsafe fn event_on_completion(
        &self,
        ticket: Ticket,
        event: *mut c_void,
    ) -> Result<(), Error> {
        // SAFETY: as the caller promises.
        Ok(unsafe {
            self.completion
                .0
                .set_event_on_completion(ticket.0 + 1, event)
        }?)
    }
}
