//! The process's GPU scheduling class: an opt-in helper for the application (D10).

#![allow(non_camel_case_types)]

use api::priority::{GpuPriority, set_process_gpu_priority};

use crate::{Failure, call, vp9e_status};

/// A process's GPU scheduling class, as Windows schedules its GPU work against other processes':
/// a `VP9E_GPU_PRIORITY_` value.
pub type vp9e_gpu_priority = u32;

/// The class this library recommends for streaming beside games, REALTIME today: to
/// `vp9e_set_process_gpu_priority`, never written back.
pub const VP9E_GPU_PRIORITY_DEFAULT: vp9e_gpu_priority = 0;

pub const VP9E_GPU_PRIORITY_IDLE: vp9e_gpu_priority = 1;

pub const VP9E_GPU_PRIORITY_BELOW_NORMAL: vp9e_gpu_priority = 2;

/// Every process's class until it asks for another.
pub const VP9E_GPU_PRIORITY_NORMAL: vp9e_gpu_priority = 3;

pub const VP9E_GPU_PRIORITY_ABOVE_NORMAL: vp9e_gpu_priority = 4;

pub const VP9E_GPU_PRIORITY_HIGH: vp9e_gpu_priority = 5;

pub const VP9E_GPU_PRIORITY_REALTIME: vp9e_gpu_priority = 6;

/// Asks Windows to schedule the calling process's GPU work at `priority` against other
/// processes', and writes the class the process has afterwards to `*obtained`: the one asked for,
/// unless the kernel refused it. The class is the whole process's, the application's own devices
/// included; the library never changes it itself. Beside a game holding an RTX 5060 at full load,
/// only REALTIME kept a session's latency near its idle latency, at the cost of up to 13% of the
/// game's frames; HIGH changed nothing, and on an RX 9060 XT no class changed anything.
///
/// # Safety
///
/// `obtained` must point to a writable `vp9e_gpu_priority`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vp9e_set_process_gpu_priority(
    priority: vp9e_gpu_priority,
    obtained: *mut vp9e_gpu_priority,
) -> vp9e_status {
    call("vp9e_set_process_gpu_priority", || {
        if obtained.is_null() {
            return Err(Failure::Null("obtained"));
        }
        let wanted = match priority {
            VP9E_GPU_PRIORITY_DEFAULT => GpuPriority::RECOMMENDED,
            VP9E_GPU_PRIORITY_IDLE => GpuPriority::Idle,
            VP9E_GPU_PRIORITY_BELOW_NORMAL => GpuPriority::BelowNormal,
            VP9E_GPU_PRIORITY_NORMAL => GpuPriority::Normal,
            VP9E_GPU_PRIORITY_ABOVE_NORMAL => GpuPriority::AboveNormal,
            VP9E_GPU_PRIORITY_HIGH => GpuPriority::High,
            VP9E_GPU_PRIORITY_REALTIME => GpuPriority::Realtime,
            _ => {
                return Err(Failure::Invalid(
                    "priority is not a VP9E_GPU_PRIORITY_ value",
                ));
            }
        };
        let got = match set_process_gpu_priority(wanted)? {
            GpuPriority::Idle => VP9E_GPU_PRIORITY_IDLE,
            GpuPriority::BelowNormal => VP9E_GPU_PRIORITY_BELOW_NORMAL,
            GpuPriority::Normal => VP9E_GPU_PRIORITY_NORMAL,
            GpuPriority::AboveNormal => VP9E_GPU_PRIORITY_ABOVE_NORMAL,
            GpuPriority::High => VP9E_GPU_PRIORITY_HIGH,
            GpuPriority::Realtime => VP9E_GPU_PRIORITY_REALTIME,
        };
        // SAFETY: not null, and writable as the caller promises.
        unsafe { obtained.write(got) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_class_obtained_is_written_back() {
        let mut got = VP9E_GPU_PRIORITY_DEFAULT;
        // SAFETY: `got` is writable.
        let status = unsafe { vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_HIGH, &raw mut got) };
        assert_eq!(
            (status, got),
            (vp9e_status::VP9E_OK, VP9E_GPU_PRIORITY_HIGH)
        );
        // SAFETY: as above.
        let status =
            unsafe { vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_NORMAL, &raw mut got) };
        assert_eq!(
            (status, got),
            (vp9e_status::VP9E_OK, VP9E_GPU_PRIORITY_NORMAL)
        );
    }

    #[test]
    fn a_bad_argument_is_refused() {
        let mut got = VP9E_GPU_PRIORITY_DEFAULT;
        // SAFETY: a null pointer is refused before any write; `got` is writable.
        unsafe {
            assert_eq!(
                vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_HIGH, core::ptr::null_mut()),
                vp9e_status::VP9E_ERROR_INVALID_ARGUMENT
            );
            assert_eq!(
                vp9e_set_process_gpu_priority(VP9E_GPU_PRIORITY_REALTIME + 1, &raw mut got),
                vp9e_status::VP9E_ERROR_INVALID_ARGUMENT
            );
        }
        assert_eq!(got, VP9E_GPU_PRIORITY_DEFAULT);
    }
}
