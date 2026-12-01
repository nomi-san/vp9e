//! Opening a system library and resolving its entry points by name.

use core::ffi::CStr;
use core::fmt;
use core::mem::{size_of, transmute_copy};

use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

/// Why a library could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadError {
    /// The library is not installed.
    Missing(&'static str),
    /// The library is installed but lacks an entry point we need.
    Symbol(&'static CStr),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(name) => write!(f, "library not installed: {name}"),
            Self::Symbol(symbol) => write!(f, "entry point missing: {}", symbol.to_string_lossy()),
        }
    }
}

impl core::error::Error for LoadError {}

/// An open library, closed on drop. It must outlive every entry point resolved from it.
#[derive(Debug)]
pub(crate) struct Library {
    module: HMODULE,
}

// SAFETY: a module handle may be used and freed from any thread.
unsafe impl Send for Library {}
// SAFETY: resolving symbols through a module handle is thread-safe.
unsafe impl Sync for Library {}

impl Library {
    /// Opens `name` from System32 only, so that a copy planted beside the executable or on PATH is
    /// never loaded in its place. Every library loaded here ships with Windows or with the
    /// graphics driver, and both install into System32.
    pub(crate) fn system(name: &'static str) -> Result<Self, LoadError> {
        // Names are short ASCII constants; one byte maps to one UTF-16 unit, plus the terminator.
        let mut wide = [0u16; 64];
        if name.len() >= wide.len() || !name.is_ascii() {
            return Err(LoadError::Missing(name));
        }
        for (dst, src) in wide.iter_mut().zip(name.bytes()) {
            *dst = u16::from(src);
        }
        // SAFETY: `wide` is NUL-terminated, and the reserved handle must be null.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                core::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return Err(LoadError::Missing(name));
        }
        Ok(Self { module })
    }

    /// Resolves `symbol` as a function pointer of type `F`.
    ///
    /// # Safety
    ///
    /// `F` must be a function pointer type whose signature matches the exported symbol.
    pub(crate) unsafe fn symbol<F: Copy>(&self, symbol: &'static CStr) -> Result<F, LoadError> {
        const { assert!(size_of::<F>() == size_of::<usize>()) };
        // SAFETY: the module is open and `symbol` is NUL-terminated.
        let proc = unsafe { GetProcAddress(self.module, symbol.as_ptr().cast()) };
        match proc {
            // SAFETY: function pointers share one representation, and the caller guarantees the
            // signature.
            Some(f) => Ok(unsafe { transmute_copy::<_, F>(&f) }),
            None => Err(LoadError::Symbol(symbol)),
        }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the module came from LoadLibraryExW and is freed exactly once.
        unsafe { FreeLibrary(self.module) };
    }
}

/// The full path of `name` in System32, for loaders that take a path rather than a name. The
/// same rule as [`Library::system`]: a driver library is only ever taken from there.
pub fn system_library_path(name: &str) -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    const CAPACITY: u32 = 260;
    let mut buffer = [0u16; CAPACITY as usize];
    // SAFETY: the buffer's capacity is passed with it.
    let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), CAPACITY) } as usize;
    // Zero is failure; a length at or past the capacity means the path did not fit.
    let directory = buffer.get(..len).filter(|_| len != 0)?;
    let mut path = std::path::PathBuf::from(std::ffi::OsString::from_wide(directory));
    path.push(name);
    Some(path)
}

/// The function pointer inside a generated `Option<fn>` typedef. Entry point tables hold the
/// pointer itself: a symbol that resolves is never null, so the `Option` would only add a check
/// to every call.
#[doc(hidden)]
pub trait OptionFn {
    type Fn: Copy;
}

impl<F: Copy> OptionFn for Option<F> {
    type Fn = F;
}

/// Declares a table of entry points and its resolver. Each field holds the function pointer
/// inside the named generated typedef, resolved from the given symbol.
macro_rules! entry_points {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($field:ident: $ty:ty = $symbol:literal,)*
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy)]
        $vis struct $name {
            $(pub $field: <$ty as $crate::OptionFn>::Fn,)*
        }

        impl ::core::fmt::Debug for $name {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(stringify!($name))
            }
        }

        impl $name {
            /// # Safety
            ///
            /// Each typedef must match its symbol's signature, which the generated bindings do
            /// by construction.
            unsafe fn resolve(
                library: &$crate::library::Library,
            ) -> ::core::result::Result<Self, $crate::LoadError> {
                // SAFETY: the caller's contract.
                Ok(Self { $($field: unsafe { library.symbol($symbol)? },)* })
            }
        }
    };
}
pub(crate) use entry_points;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_reported_by_name() {
        let error = Library::system("vp9e-no-such-library.dll").unwrap_err();
        assert_eq!(error, LoadError::Missing("vp9e-no-such-library.dll"));
    }

    #[test]
    fn symbols_resolve_and_missing_ones_are_reported() {
        let kernel32 = Library::system("kernel32.dll").unwrap();
        type GetTickCount64 = unsafe extern "system" fn() -> u64;
        // SAFETY: GetTickCount64 takes nothing and returns a 64-bit count.
        let tick = unsafe { kernel32.symbol::<GetTickCount64>(c"GetTickCount64") }.unwrap();
        // SAFETY: as above.
        assert!(unsafe { tick() } > 0);
        // SAFETY: the symbol is never called.
        let missing = unsafe { kernel32.symbol::<GetTickCount64>(c"Vp9eNoSuchExport") };
        assert_eq!(missing.unwrap_err(), LoadError::Symbol(c"Vp9eNoSuchExport"));
    }
}
