//! The C ABI: `vp9e.dll` and `include/vp9e.h`, a thin layer over the `vp9e` crate.
//!
//! Names here follow the header's C conventions, the one place in the workspace that does. Every
//! entry point catches unwinding at the boundary: a panic crossing into a C caller would be
//! undefined behaviour in someone else's process. A call that fails says why in a message kept for
//! the calling thread, formatted into storage of the thread's own: failing allocates nothing.

#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::mem_forget
)]

use std::cell::RefCell;
use std::ffi::c_char;
use std::fmt::{self, Write as _};
use std::panic::{AssertUnwindSafe, UnwindSafe, catch_unwind};

use api::session::Error;

#[cfg(windows)]
pub mod session;

/// A call's outcome. Zero is success; every failure keeps its number across releases.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum vp9e_status {
    VP9E_OK = 0,
    /// An argument is null, out of range, or inconsistent with another, or a structure's `size` is
    /// not this library's.
    VP9E_ERROR_INVALID_ARGUMENT = 1,
    /// The library failed internally; the failure was contained at the call. A session it
    /// happened in should be destroyed.
    VP9E_ERROR_INTERNAL = 2,
    /// The runtime has no device at that index, or its driver is not installed.
    VP9E_ERROR_NO_DEVICE = 3,
    /// The GPU or its driver failed. The session cannot go on: destroy it and create another.
    VP9E_ERROR_GPU = 4,
    /// Every frame in flight is encoded and not yet unlocked.
    VP9E_ERROR_BUSY = 5,
    /// The ticket is not a frame waiting to be locked or, to `vp9e_unlock_output`, a locked frame.
    VP9E_ERROR_UNKNOWN_TICKET = 6,
    /// The frame was not done in time. It may be locked again.
    VP9E_ERROR_TIMEOUT = 7,
    /// A coded frame did not fit the room the session keeps for it. The frame is lost, and so is
    /// every frame after it until a key frame.
    VP9E_ERROR_FRAME_TOO_LARGE = 8,
    /// The session does not take this input: a texture other than BGRA8, or a texture or a
    /// completion event in a session not made on a Direct3D 11 device.
    VP9E_ERROR_UNSUPPORTED = 9,
}

/// Why a call failed.
#[derive(Debug)]
enum Failure {
    /// The named pointer is null.
    Null(&'static str),
    /// An argument the C layer rejects, described.
    Invalid(&'static str),
    /// The named structure's `size` is the first number, not the second.
    Size(&'static str, u32, usize),
    /// The safe API refused or failed.
    Api(Error),
}

impl Failure {
    fn status(&self) -> vp9e_status {
        use vp9e_status::*;
        match self {
            Self::Null(_) | Self::Invalid(_) | Self::Size(..) => VP9E_ERROR_INVALID_ARGUMENT,
            Self::Api(e) => match e {
                Error::Gpu(_) | Error::Direct3d(_) => VP9E_ERROR_GPU,
                Error::NoDevice => VP9E_ERROR_NO_DEVICE,
                Error::InvalidParams | Error::InvalidInput | Error::UnknownInput => {
                    VP9E_ERROR_INVALID_ARGUMENT
                }
                Error::Unsupported => VP9E_ERROR_UNSUPPORTED,
                Error::Busy => VP9E_ERROR_BUSY,
                Error::UnknownTicket => VP9E_ERROR_UNKNOWN_TICKET,
                Error::Timeout => VP9E_ERROR_TIMEOUT,
                Error::FrameTooLarge => VP9E_ERROR_FRAME_TOO_LARGE,
                _ => VP9E_ERROR_INTERNAL,
            },
        }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null(name) => write!(f, "{name} is null"),
            Self::Invalid(what) => f.write_str(what),
            Self::Size(name, size, expected) => {
                write!(f, "{name}->size is {size}, not this library's {expected}")
            }
            Self::Api(e) => write!(f, "{e}"),
        }
    }
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Self::Api(e)
    }
}

/// The room for a failure's message, its terminating NUL included.
const MESSAGE_ROOM: usize = 256;

thread_local! {
    /// The message of the calling thread's last failed call, NUL-terminated.
    static LAST_ERROR: RefCell<[u8; MESSAGE_ROOM]> = const { RefCell::new([0; MESSAGE_ROOM]) };
}

/// A message being formatted into a thread's storage, cut short at whole characters to leave
/// room for the NUL.
struct Message<'a> {
    bytes: &'a mut [u8; MESSAGE_ROOM],
    len: usize,
}

impl fmt::Write for Message<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let room = (MESSAGE_ROOM - 1).saturating_sub(self.len);
        let mut end = s.len().min(room);
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        let to = self.bytes.get_mut(self.len..self.len + end);
        if let (Some(to), Some(from)) = (to, s.as_bytes().get(..end)) {
            to.copy_from_slice(from);
            self.len += end;
        }
        Ok(())
    }
}

/// Records `function`'s failure as the calling thread's last.
fn record(function: &str, failure: &dyn fmt::Display) {
    // A thread being torn down has no storage left, and its failure goes unrecorded.
    let _ = LAST_ERROR.try_with(|last| {
        let Ok(mut bytes) = last.try_borrow_mut() else {
            return;
        };
        let mut message = Message {
            bytes: &mut bytes,
            len: 0,
        };
        let _ = write!(message, "{function}: {failure}");
        let end = message.len;
        if let Some(nul) = bytes.get_mut(end) {
            *nul = 0;
        }
    });
}

/// Runs an entry point's body, turning a panic into `fallback`.
fn guard<T>(fallback: T, body: impl FnOnce() -> T + UnwindSafe) -> T {
    catch_unwind(body).unwrap_or(fallback)
}

/// Runs the body of `function`, an entry point that returns a status: a failure, or a panic
/// contained as an internal one, is recorded for the calling thread. A panic leaves no state the
/// caller goes on to use but a session, which [`vp9e_status::VP9E_ERROR_INTERNAL`] tells it to
/// destroy.
fn call(function: &str, body: impl FnOnce() -> Result<(), Failure>) -> vp9e_status {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => vp9e_status::VP9E_OK,
        Ok(Err(failure)) => {
            record(function, &failure);
            failure.status()
        }
        Err(_) => {
            record(function, &"a panic was contained");
            vp9e_status::VP9E_ERROR_INTERNAL
        }
    }
}

/// The library's version, packed as `major << 22 | minor << 12 | patch` so that later versions
/// compare greater as plain integers.
#[unsafe(no_mangle)]
pub extern "C" fn vp9e_get_version() -> u32 {
    guard(0, || api::VERSION.packed())
}

/// Why the calling thread's last failed call failed, or an empty string if none has. The text is
/// NUL-terminated UTF-8 in the library's memory, kept until the thread's next failed call.
#[unsafe(no_mangle)]
pub extern "C" fn vp9e_get_last_error_message() -> *const c_char {
    guard(c"".as_ptr(), || {
        LAST_ERROR
            .try_with(|last| last.as_ptr().cast::<c_char>().cast_const())
            .unwrap_or(c"".as_ptr())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::ffi::CStr;

    /// The calling thread's last message.
    fn last() -> String {
        // SAFETY: the message is NUL-terminated, and stays until this thread's next failure.
        let message = unsafe { CStr::from_ptr(vp9e_get_last_error_message()) };
        message.to_str().unwrap_or_default().to_owned()
    }

    #[test]
    fn the_version_is_the_api_crate_version() {
        assert_eq!(vp9e_get_version(), api::VERSION.packed());
    }

    #[test]
    #[expect(clippy::panic, reason = "the panic is what the guard must contain")]
    fn a_panic_becomes_the_fallback() {
        assert_eq!(
            guard(vp9e_status::VP9E_ERROR_INTERNAL, || panic!("contained")),
            vp9e_status::VP9E_ERROR_INTERNAL
        );
    }

    #[test]
    #[expect(clippy::panic, reason = "the panic is what the call must contain")]
    fn a_failure_is_recorded_for_its_thread_alone() {
        let status = call("vp9e_test", || Err(Failure::Null("session")));
        assert_eq!(status, vp9e_status::VP9E_ERROR_INVALID_ARGUMENT);
        assert_eq!(last(), "vp9e_test: session is null");
        let other = std::thread::spawn(|| {
            assert_eq!(last(), "");
            assert_eq!(
                call("vp9e_other", || panic!("contained")),
                vp9e_status::VP9E_ERROR_INTERNAL
            );
            assert_eq!(last(), "vp9e_other: a panic was contained");
        });
        assert!(other.join().is_ok(), "the other thread's checks failed");
        assert_eq!(call("vp9e_test", || Ok(())), vp9e_status::VP9E_OK);
        assert_eq!(last(), "vp9e_test: session is null");
    }

    #[test]
    fn a_long_message_is_cut_at_a_whole_character() {
        let long = "\u{e9}".repeat(MESSAGE_ROOM);
        let status = call("vp9e_test", || Err(Failure::Invalid(long.clone().leak())));
        assert_eq!(status, vp9e_status::VP9E_ERROR_INVALID_ARGUMENT);
        let message = last();
        assert!(message.len() < MESSAGE_ROOM, "{}", message.len());
        assert!(message.len() >= MESSAGE_ROOM - 2, "{}", message.len());
        assert!(message.starts_with("vp9e_test: \u{e9}"));
    }
}
