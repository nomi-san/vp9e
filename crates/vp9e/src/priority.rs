//! The process's GPU scheduling class: an opt-in helper for the application, which owns the
//! choice (D10). Windows schedules every GPU context of a process at the process's class, against
//! other processes' contexts; the SDK never changes it on its own.

use vp9e_sys::d3dkmt::{Kmt, SchedulingClass};

use crate::session::Error;

/// A process's GPU scheduling class, lowest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuPriority {
    Idle,
    BelowNormal,
    Normal,
    AboveNormal,
    High,
    Realtime,
}

impl GpuPriority {
    /// The class to ask for beside games (D234). Beside a game holding an RTX 5060 at full load,
    /// only REALTIME kept a session's latency near its idle latency, at the cost of up to 13% of
    /// the game's frames; HIGH changed nothing, and on an RX 9060 XT no class changed anything
    /// (D230 to D232).
    pub const RECOMMENDED: Self = Self::Realtime;

    fn class(self) -> SchedulingClass {
        match self {
            Self::Idle => SchedulingClass::Idle,
            Self::BelowNormal => SchedulingClass::BelowNormal,
            Self::Normal => SchedulingClass::Normal,
            Self::AboveNormal => SchedulingClass::AboveNormal,
            Self::High => SchedulingClass::High,
            Self::Realtime => SchedulingClass::Realtime,
        }
    }
}

/// `STATUS_DLL_NOT_FOUND`: `gdi32.dll`, which exports the kernel's graphics calls, did not load.
const STATUS_DLL_NOT_FOUND: i32 = 0xC000_0135_u32 as i32;
/// `STATUS_INVALID_PARAMETER`: the kernel reported a class this API does not name.
const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;

/// Asks Windows to schedule the calling process's GPU work at `priority`, and returns the class
/// the process has afterwards: the one asked for, unless the kernel refused it. The class is the
/// whole process's, every context of every device it opens included, the application's own.
pub fn set_process_gpu_priority(priority: GpuPriority) -> Result<GpuPriority, Error> {
    let kmt = Kmt::load().map_err(|_| Error::Kernel(STATUS_DLL_NOT_FOUND))?;
    // A refusal leaves the class as it was, which reading it back reports.
    let _ = kmt.set_process_class(priority.class());
    Ok(match kmt.process_class().map_err(|e| Error::Kernel(e.0))? {
        SchedulingClass::Idle => GpuPriority::Idle,
        SchedulingClass::BelowNormal => GpuPriority::BelowNormal,
        SchedulingClass::Normal => GpuPriority::Normal,
        SchedulingClass::AboveNormal => GpuPriority::AboveNormal,
        SchedulingClass::High => GpuPriority::High,
        SchedulingClass::Realtime => GpuPriority::Realtime,
        _ => return Err(Error::Kernel(STATUS_INVALID_PARAMETER)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_process_gets_the_class_it_asks_for() {
        assert_eq!(
            set_process_gpu_priority(GpuPriority::High),
            Ok(GpuPriority::High)
        );
        assert_eq!(
            set_process_gpu_priority(GpuPriority::Normal),
            Ok(GpuPriority::Normal)
        );
    }
}
