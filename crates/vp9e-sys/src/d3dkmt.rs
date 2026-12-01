//! The kernel's graphics thunks (D3DKMT), opened from `gdi32.dll`: the process GPU scheduling
//! class, and the adapter query that says whether hardware-accelerated GPU scheduling is on.

use core::mem::size_of;

use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::LoadError;
use crate::ffi::windows::d3d11::*;
use crate::library::{Library, entry_points};

entry_points! {
    struct Api {
        set_process_class: PFND3DKMT_SETPROCESSSCHEDULINGPRIORITYCLASS =
            c"D3DKMTSetProcessSchedulingPriorityClass",
        get_process_class: PFND3DKMT_GETPROCESSSCHEDULINGPRIORITYCLASS =
            c"D3DKMTGetProcessSchedulingPriorityClass",
        open_adapter_from_luid: PFND3DKMT_OPENADAPTERFROMLUID = c"D3DKMTOpenAdapterFromLuid",
        query_adapter_info: PFND3DKMT_QUERYADAPTERINFO = c"D3DKMTQueryAdapterInfo",
        close_adapter: PFND3DKMT_CLOSEADAPTER = c"D3DKMTCloseAdapter",
    }
}

/// The kernel thunks, loaded.
#[derive(Debug)]
pub struct Kmt {
    api: Api,
    _library: Library,
}

/// A failed kernel call: the NTSTATUS as returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NtStatus(pub NTSTATUS);

fn check(status: NTSTATUS) -> Result<(), NtStatus> {
    if status >= 0 {
        Ok(())
    } else {
        Err(NtStatus(status))
    }
}

/// A process's GPU scheduling class. Every context the process creates is scheduled at it,
/// relative to other processes' contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SchedulingClass {
    Idle,
    BelowNormal,
    Normal,
    AboveNormal,
    High,
    Realtime,
}

impl SchedulingClass {
    fn to_raw(self) -> D3DKMT_SCHEDULINGPRIORITYCLASS {
        match self {
            Self::Idle => D3DKMT_SCHEDULINGPRIORITYCLASS_IDLE,
            Self::BelowNormal => D3DKMT_SCHEDULINGPRIORITYCLASS_BELOW_NORMAL,
            Self::Normal => D3DKMT_SCHEDULINGPRIORITYCLASS_NORMAL,
            Self::AboveNormal => D3DKMT_SCHEDULINGPRIORITYCLASS_ABOVE_NORMAL,
            Self::High => D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH,
            Self::Realtime => D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME,
        }
    }

    fn from_raw(raw: D3DKMT_SCHEDULINGPRIORITYCLASS) -> Option<Self> {
        Some(match raw {
            D3DKMT_SCHEDULINGPRIORITYCLASS_IDLE => Self::Idle,
            D3DKMT_SCHEDULINGPRIORITYCLASS_BELOW_NORMAL => Self::BelowNormal,
            D3DKMT_SCHEDULINGPRIORITYCLASS_NORMAL => Self::Normal,
            D3DKMT_SCHEDULINGPRIORITYCLASS_ABOVE_NORMAL => Self::AboveNormal,
            D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH => Self::High,
            D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME => Self::Realtime,
            _ => return None,
        })
    }
}

/// Whether an adapter supports, and has turned on, hardware-accelerated GPU scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareScheduling {
    pub supported: bool,
    pub enabled: bool,
}

impl Kmt {
    /// Opens the thunks, which every supported Windows version exports from `gdi32.dll`.
    pub fn load() -> Result<Self, LoadError> {
        let library = Library::system("gdi32.dll")?;
        // SAFETY: the generated typedefs are the system's signatures.
        let api = unsafe { Api::resolve(&library) }?;
        Ok(Self {
            api,
            _library: library,
        })
    }

    /// The calling process's GPU scheduling class.
    pub fn process_class(&self) -> Result<SchedulingClass, NtStatus> {
        let mut raw: D3DKMT_SCHEDULINGPRIORITYCLASS = 0;
        // SAFETY: the pseudo-handle names this process; the kernel writes one value.
        check(unsafe { (self.api.get_process_class)(GetCurrentProcess(), &mut raw) })?;
        // An out-of-range class from the kernel is a contract violation; report it as such.
        SchedulingClass::from_raw(raw).ok_or(NtStatus(STATUS_INVALID_PARAMETER))
    }

    /// Sets the calling process's GPU scheduling class. This is process-wide and belongs to the
    /// application: the SDK calls it only when the application asks it to.
    pub fn set_process_class(&self, class: SchedulingClass) -> Result<(), NtStatus> {
        // SAFETY: the pseudo-handle names this process.
        check(unsafe { (self.api.set_process_class)(GetCurrentProcess(), class.to_raw()) })
    }

    /// Hardware-accelerated GPU scheduling on the adapter with this LUID.
    pub fn hardware_scheduling(&self, luid: LUID) -> Result<HardwareScheduling, NtStatus> {
        let mut open = D3DKMT_OPENADAPTERFROMLUID {
            AdapterLuid: luid,
            hAdapter: 0,
        };
        // SAFETY: the kernel fills in the adapter handle.
        check(unsafe { (self.api.open_adapter_from_luid)(&mut open) })?;

        // SAFETY: the capability word is plain data.
        let mut caps: D3DKMT_WDDM_2_7_CAPS = unsafe { core::mem::zeroed() };
        const { assert!(size_of::<D3DKMT_WDDM_2_7_CAPS>() == size_of::<u32>()) };
        let query = D3DKMT_QUERYADAPTERINFO {
            hAdapter: open.hAdapter,
            Type: KMTQAITYPE_WDDM_2_7_CAPS,
            pPrivateDriverData: (&raw mut caps).cast(),
            // One 32-bit word, asserted above.
            PrivateDriverDataSize: 4,
        };
        // SAFETY: the buffer is the size the query type names.
        let queried = check(unsafe { (self.api.query_adapter_info)(&query) });
        let close = D3DKMT_CLOSEADAPTER {
            hAdapter: open.hAdapter,
        };
        // SAFETY: the handle was opened above and is closed once. A failed close leaves nothing
        // to recover.
        unsafe { (self.api.close_adapter)(&close) };
        queried?;

        // SAFETY: the structure is exactly one 32-bit word (asserted above). The kernel sets
        // bit 0 when the adapter supports hardware scheduling and bit 1 when it is on.
        let word = unsafe { core::ptr::read_unaligned((&raw const caps).cast::<u32>()) };
        Ok(HardwareScheduling {
            supported: word & 1 != 0,
            enabled: word & 2 != 0,
        })
    }
}

/// `STATUS_INVALID_PARAMETER`, reported when the kernel returns a class this enum lacks.
const STATUS_INVALID_PARAMETER: NTSTATUS = 0xC000_000D_u32 as NTSTATUS;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d11::D3d11;

    #[test]
    fn the_process_class_reads_back() {
        let kmt = Kmt::load().unwrap();
        // A test process runs in whatever class launched it; any valid class reads back.
        kmt.process_class().unwrap();
    }

    #[test]
    fn hardware_scheduling_is_reported_for_every_hardware_adapter() {
        let kmt = Kmt::load().unwrap();
        let d3d11 = D3d11::load().unwrap();
        for (_, info) in d3d11
            .adapters()
            .unwrap()
            .iter()
            .filter(|(_, info)| !info.software)
        {
            let hags = kmt.hardware_scheduling(info.luid).unwrap();
            assert!(hags.supported || !hags.enabled, "{}: {hags:?}", info.name());
        }
    }
}
