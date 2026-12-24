//! The Vulkan runtime: one compute queue on one physical device, at global priority HIGH where
//! the driver permits it (D10, D231), and on NVIDIA at a raised occupancy priority within our own
//! work.
//!
//! Every object holds the device. A batch records into a command buffer of its own, with a
//! memory barrier before every operation, so each sees the complete results of the ones before
//! it, in its batch and the earlier ones, as on the CUDA stream. Submitting signals the device's
//! timeline semaphore, which waiting and polling read.
//!
//! Vulkan forbids destroying what in-flight work uses, so dropping a buffer, a kernel or a
//! pending result first waits for the work submitted so far.

use core::ffi::{c_char, c_void};
use core::fmt;
use core::time::Duration;
use std::io::Cursor;
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use vp9e_kernels::{Kernel, KernelParams, param_bytes};

use crate::{DeviceInfo, Error, Gpu, GpuBuffer, Memory, TextureFormat, Vendor, fits, texture_rows};

impl From<vk::Result> for Error {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

/// The push-constant bytes every pipeline takes: the least every device offers, and more than
/// any kernel's parameters need.
const PUSH_CONSTANTS: u32 = 128;
/// Timestamps one batch can record.
const MAX_TIMESTAMPS: u32 = 64;

/// `VK_NV_compute_occupancy_priority`, which ash does not declare yet.
const OCCUPANCY_EXTENSION: &core::ffi::CStr = c"VK_NV_compute_occupancy_priority";
const OCCUPANCY_PARAMETERS: vk::StructureType = vk::StructureType::from_raw(1_000_645_000);
const OCCUPANCY_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_645_001);
/// `VK_COMPUTE_OCCUPANCY_PRIORITY_HIGH_NV`.
const OCCUPANCY_HIGH: f32 = 0.75;

#[repr(C)]
struct OccupancyFeatures {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    compute_occupancy_priority: vk::Bool32,
}

#[repr(C)]
struct OccupancyParameters {
    s_type: vk::StructureType,
    p_next: *const c_void,
    occupancy_priority: f32,
    occupancy_throttling: f32,
}

type SetOccupancyPriority =
    unsafe extern "system" fn(vk::CommandBuffer, *const OccupancyParameters);

/// The Vulkan loader and an instance on it, destroyed once no device needs it.
struct Instance {
    // Keeps the loader library open for as long as the instance lives.
    _entry: ash::Entry,
    instance: ash::Instance,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: every device holds the instance, so all are gone by now.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// The Vulkan loader and an instance on it.
#[derive(Clone)]
pub struct VulkanInstance {
    instance: Arc<Instance>,
}

impl fmt::Debug for VulkanInstance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanInstance")
            .field("handle", &self.instance.instance.handle())
            .finish()
    }
}

impl VulkanInstance {
    /// Opens the system's Vulkan loader, from System32 only, and creates a Vulkan 1.3 instance.
    /// A loader that finds no driver gives [`Error::NoDevice`].
    pub fn new() -> Result<Self, Error> {
        let path = vp9e_sys::system_library_path("vulkan-1.dll").ok_or(Error::VulkanMissing)?;
        // SAFETY: loading the system's Vulkan loader runs only its own initialization.
        let entry = unsafe { ash::Entry::load_from(path) }.map_err(|_| Error::VulkanMissing)?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"vp9e")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the create info and everything it points to outlive the call.
        let instance = match unsafe { entry.create_instance(&info, None) } {
            Ok(instance) => instance,
            Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) => return Err(Error::NoDevice),
            Err(e) => return Err(e.into()),
        };
        Ok(Self {
            instance: Arc::new(Instance {
                _entry: entry,
                instance,
            }),
        })
    }

    /// Every physical device the loader reports, in its order.
    pub fn physical_devices(&self) -> Result<Vec<vk::PhysicalDevice>, Error> {
        // SAFETY: the instance is live.
        Ok(unsafe { self.instance.instance.enumerate_physical_devices() }?)
    }

    /// The name and LUID `physical` reports.
    pub fn device_info(&self, physical: vk::PhysicalDevice) -> DeviceInfo {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: `physical` came from this instance; the chain is core in Vulkan 1.1.
        unsafe {
            self.instance
                .instance
                .get_physical_device_properties2(physical, &mut properties);
        }
        let name = properties
            .properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let luid = (id.device_luid_valid == vk::TRUE).then_some(id.device_luid);
        DeviceInfo { name, luid }
    }

    /// Opens `physical` with one compute queue: a compute-only family where the device has one,
    /// which runs beside graphics work, and any compute family otherwise. On Intel's Arc A-series,
    /// whose engines take turns, the graphics family.
    pub fn open(&self, physical: vk::PhysicalDevice) -> Result<VulkanDevice, Error> {
        Device::open(&self.instance, physical).map(|device| VulkanDevice {
            device: Arc::new(device),
        })
    }
}

/// The queue, used by one thread at a time, and the timeline value of the last submission.
#[derive(Debug)]
struct Queue {
    queue: vk::Queue,
    submitted: u64,
}

/// A logical device with one compute queue, destroyed once nothing holds it.
struct Device {
    /// Destroyed after the device.
    _instance: Arc<Instance>,
    device: ash::Device,
    family: u32,
    queue: Mutex<Queue>,
    /// Counts submissions: each signals the next value.
    timeline: vk::Semaphore,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Nanoseconds per timestamp tick, and the bits of a timestamp that count: none if the
    /// queue has no timestamps.
    tick_ns: f64,
    timestamp_mask: u64,
    occupancy: Option<SetOccupancyPriority>,
    priority: vk::QueueGlobalPriorityKHR,
    name: String,
    vendor: Vendor,
    /// Commands that batches handed back once their work was done, for the next ones.
    free: Mutex<Vec<Commands>>,
    /// The Win32 interop commands, if the device has both extensions.
    win32: Option<Win32>,
    /// The most threads a workgroup may have in 32-lane subgroups, if pipelines require them.
    lanes_32: Option<u32>,
}

/// The commands that open Direct3D 11 textures and fences.
struct Win32 {
    memory: ash::khr::external_memory_win32::Device,
    semaphore: ash::khr::external_semaphore_win32::Device,
}

// SAFETY: the handles may be used from any thread; the queue, which may not be used by two at
// once, is behind a mutex, and command pools belong to one batch at a time.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        let free = core::mem::take(self.free.get_mut().unwrap_or_else(PoisonError::into_inner));
        // SAFETY: every buffer, kernel, batch and pending result holds the device, so none is
        // left, and no work is pending once the device is idle; destroying a pool frees its
        // buffer.
        unsafe {
            let _ = self.device.device_wait_idle();
            for commands in &free {
                self.device.destroy_query_pool(commands.queries, None);
                self.device.destroy_command_pool(commands.pool, None);
            }
            self.device.destroy_semaphore(self.timeline, None);
            self.device.destroy_device(None);
        }
    }
}

/// Whether the GPU never runs its compute engine beside its graphics engine, by its PCI IDs:
/// Intel's Arc A-series and the Flex cards of the same generation (DG2). The firmware gives the two
/// turns, to work around the hardware (Linux commit 1e88da4f6d89), and on an Arc A380 under Windows
/// a busy graphics engine keeps its turn for about 64 ms, whatever the compute queue's priority.
/// Compute on the graphics engine waits a few milliseconds instead (D323).
const fn engines_take_turns(vendor_id: u32, device_id: u32) -> bool {
    vendor_id == 0x8086 && matches!(device_id, 0x5690..=0x56c2)
}

impl Device {
    fn open(instance: &Arc<Instance>, physical: vk::PhysicalDevice) -> Result<Self, Error> {
        let vk = &instance.instance;
        // SAFETY: `physical` came from this instance.
        let properties = unsafe { vk.get_physical_device_properties(physical) };
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let vendor = Vendor::from_pci(properties.vendor_id);
        if properties.api_version < vk::API_VERSION_1_3 {
            return Err(Error::NoDevice);
        }
        // SAFETY: as above.
        let extensions = unsafe { vk.enumerate_device_extension_properties(physical) }?;
        let has = |wanted: &core::ffi::CStr| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(wanted))
        };
        let global_priority = [
            ash::khr::global_priority::NAME,
            ash::ext::global_priority::NAME,
        ]
        .into_iter()
        .find(|&name| has(name));

        // The queue family, and the global priorities it lists.
        // SAFETY: as above.
        let count = unsafe { vk.get_physical_device_queue_family_properties2_len(physical) };
        let mut listed = vec![vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); count];
        let mut families: Vec<_> = listed
            .iter_mut()
            .map(|p| {
                let family = vk::QueueFamilyProperties2::default();
                if global_priority.is_some() {
                    family.push_next(p)
                } else {
                    family
                }
            })
            .collect();
        // SAFETY: as above; the slice has the length the driver reported.
        unsafe { vk.get_physical_device_queue_family_properties2(physical, &mut families) };
        let flags: Vec<_> = families
            .iter()
            .map(|f| {
                (
                    f.queue_family_properties.queue_flags,
                    f.queue_family_properties.timestamp_valid_bits,
                )
            })
            .collect();
        drop(families);
        let compute_with = |graphics: bool| {
            flags.iter().position(|(f, _)| {
                f.contains(vk::QueueFlags::COMPUTE)
                    && f.contains(vk::QueueFlags::GRAPHICS) == graphics
            })
        };
        let graphics = engines_take_turns(properties.vendor_id, properties.device_id);
        let index = compute_with(graphics)
            .or_else(|| compute_with(!graphics))
            .ok_or(Error::NoDevice)?;
        let family = u32::try_from(index).map_err(|_| Error::NoDevice)?;
        let timestamp_bits = flags[index].1;
        // HIGH where the family lists it, then the default, MEDIUM, which needs no request: a
        // level the family lists may still be refused (NVIDIA grants HIGH only to a process whose
        // GPU scheduling class is HIGH or REALTIME). Never REALTIME: beside a game-like graphics
        // load, AMD's realtime compute queue ran the encoder at 2 to 2.5 times its idle time where
        // a HIGH one kept it at idle's (D231), and on NVIDIA under the REALTIME class a HIGH queue
        // did as well as a realtime one (D232).
        let high = vk::QueueGlobalPriorityKHR::HIGH;
        let lists_high = global_priority.is_some() && {
            let listed = &listed[index];
            let count = usize::try_from(listed.priority_count).unwrap_or(0);
            listed
                .priorities
                .get(..count)
                .unwrap_or(&[])
                .contains(&high)
        };
        let mut tries = Vec::new();
        if lists_high {
            tries.push(Some(high));
        }
        tries.push(None);

        // NVIDIA's occupancy priority, if the driver offers it.
        let mut occupancy_features = OccupancyFeatures {
            s_type: OCCUPANCY_FEATURES,
            p_next: core::ptr::null_mut(),
            compute_occupancy_priority: vk::FALSE,
        };
        if has(OCCUPANCY_EXTENSION) {
            let mut features = vk::PhysicalDeviceFeatures2 {
                p_next: (&raw mut occupancy_features).cast(),
                ..Default::default()
            };
            // SAFETY: the chain holds one structure of an extension the device supports.
            unsafe { vk.get_physical_device_features2(physical, &mut features) };
        }
        let occupancy = occupancy_features.compute_occupancy_priority == vk::TRUE;
        let interop = has(ash::khr::external_memory_win32::NAME)
            && has(ash::khr::external_semaphore_win32::NAME);

        // 32-lane subgroups, where the default is wider and compute may require 32: AMD runs
        // workgroups of 64 threads and more as 64-lane waves otherwise, and 32-lane ones cut a
        // P frame's time by up to 9% (D175).
        let mut subgroups11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut subgroups13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut chain = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroups11)
            .push_next(&mut subgroups13);
        // SAFETY: as above; the chain is core in Vulkan 1.3, which the device has.
        unsafe { vk.get_physical_device_properties2(physical, &mut chain) };
        let lanes_32 = (subgroups11.subgroup_size > 32
            && subgroups13.min_subgroup_size <= 32
            && subgroups13
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE))
        .then(|| {
            subgroups13
                .max_compute_workgroup_subgroups
                .saturating_mul(32)
        });

        let mut device = None;
        for priority in tries {
            let created = Self::create(
                vk,
                physical,
                family,
                global_priority,
                priority,
                occupancy,
                interop,
                lanes_32.is_some(),
            );
            match created {
                Ok(created) => {
                    device = Some((created, priority));
                    break;
                }
                Err(
                    vk::Result::ERROR_NOT_PERMITTED_KHR | vk::Result::ERROR_INITIALIZATION_FAILED,
                ) if priority.is_some() => {}
                Err(result) => return Err(result.into()),
            }
        }
        let (device, priority) = device.ok_or(Error::NoDevice)?;

        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the device is live and the create info outlives the call.
        let timeline = match unsafe { device.create_semaphore(&info, None) } {
            Ok(timeline) => timeline,
            Err(result) => {
                // SAFETY: nothing else was created on the device.
                unsafe { device.destroy_device(None) };
                return Err(result.into());
            }
        };
        // SAFETY: queue 0 of `family` was requested.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: `physical` came from this instance.
        let memory = unsafe { vk.get_physical_device_memory_properties(physical) };
        let win32 = interop.then(|| Win32 {
            memory: ash::khr::external_memory_win32::Device::new(vk, &device),
            semaphore: ash::khr::external_semaphore_win32::Device::new(vk, &device),
        });
        let occupancy = if occupancy {
            // SAFETY: the extension is enabled; the pointer is the command's, cast to its type.
            unsafe {
                vk.get_device_proc_addr(
                    device.handle(),
                    c"vkCmdSetComputeOccupancyPriorityNV".as_ptr(),
                )
                .map(|f| {
                    core::mem::transmute::<unsafe extern "system" fn(), SetOccupancyPriority>(f)
                })
            }
        } else {
            None
        };
        Ok(Self {
            _instance: Arc::clone(instance),
            device,
            family,
            queue: Mutex::new(Queue {
                queue,
                submitted: 0,
            }),
            timeline,
            memory,
            tick_ns: f64::from(properties.limits.timestamp_period),
            timestamp_mask: u64::MAX >> (64 - timestamp_bits.min(64)),
            occupancy,
            priority: priority.unwrap_or(vk::QueueGlobalPriorityKHR::MEDIUM),
            name,
            vendor,
            free: Mutex::new(Vec::new()),
            win32,
            lanes_32,
        })
    }

    /// A new command pool and a command buffer from it.
    fn new_commands(&self) -> Result<Commands, Error> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.family);
        // SAFETY: the device is live.
        let pool = unsafe { self.device.create_command_pool(&info, None) }?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is new, and this thread's alone.
        let buffer = unsafe { self.device.allocate_command_buffers(&allocate) }
            .ok()
            .and_then(|buffers| buffers.first().copied());
        let Some(buffer) = buffer else {
            // SAFETY: the pool was created above, holds nothing in use, and is destroyed once.
            unsafe { self.device.destroy_command_pool(pool, None) };
            return Err(Error::NoDevice);
        };
        Ok(Commands {
            pool,
            buffer,
            queries: vk::QueryPool::null(),
            timestamps: 0,
        })
    }

    /// Takes back a batch's commands, whose work is done or was never submitted.
    fn give_commands(&self, commands: Commands) {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        free.push(commands);
    }

    /// Creates the device with the features the kernels and this runtime use, its compute queue
    /// at `priority` if one is asked for, the Win32 interop extensions if `interop`, and
    /// subgroup size control if `lanes_32`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the device, its queue and the optional features each take one"
    )]
    fn create(
        vk: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
        global_priority: Option<&core::ffi::CStr>,
        priority: Option<vk::QueueGlobalPriorityKHR>,
        occupancy: bool,
        interop: bool,
        lanes_32: bool,
    ) -> Result<ash::Device, vk::Result> {
        let priorities = [1.0_f32];
        let mut global = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
            .global_priority(priority.unwrap_or(vk::QueueGlobalPriorityKHR::MEDIUM));
        let mut queue = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        if priority.is_some() {
            queue = queue.push_next(&mut global);
        }
        let mut extensions: Vec<*const c_char> = Vec::new();
        if let (Some(name), Some(_)) = (global_priority, priority) {
            extensions.push(name.as_ptr());
        }
        let mut occupancy_features = OccupancyFeatures {
            s_type: OCCUPANCY_FEATURES,
            p_next: core::ptr::null_mut(),
            compute_occupancy_priority: vk::TRUE,
        };
        if occupancy {
            extensions.push(OCCUPANCY_EXTENSION.as_ptr());
        }
        if interop {
            extensions.push(ash::khr::external_memory_win32::NAME.as_ptr());
            extensions.push(ash::khr::external_semaphore_win32::NAME.as_ptr());
        }
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .subgroup_size_control(lanes_32);
        if occupancy {
            features13.p_next = (&raw mut occupancy_features).cast();
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(core::slice::from_ref(&queue))
            .enabled_extension_names(&extensions)
            .enabled_features(&features)
            .push_next(&mut features12)
            .push_next(&mut features13);
        // SAFETY: the create info and its chain outlive the call.
        unsafe { vk.create_device(physical, &info, None) }
    }

    /// Waits for everything submitted so far.
    fn wait_submitted(&self) -> Result<(), vk::Result> {
        let value = self
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .submitted;
        self.wait_for(value, u64::MAX)
    }

    /// Waits up to `timeout_ns` for the timeline to reach `value`.
    fn wait_for(&self, value: u64, timeout_ns: u64) -> Result<(), vk::Result> {
        let semaphores = [self.timeline];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the semaphore is this device's.
        unsafe { self.device.wait_semaphores(&info, timeout_ns) }
    }

    /// Picks a memory type for `requirements`: one with all of `required`, preferring one with
    /// all of `preferred` and none of `avoided`.
    fn memory_type(
        &self,
        requirements: &vk::MemoryRequirements,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        avoided: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let count = usize::try_from(self.memory.memory_type_count).unwrap_or(0);
        let types = self.memory.memory_types.get(..count).unwrap_or(&[]);
        let fits = |i: usize, t: &vk::MemoryType| {
            requirements.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(required)
        };
        let score = |t: &vk::MemoryType| {
            u8::from(t.property_flags.contains(preferred))
                + u8::from(!t.property_flags.intersects(avoided))
        };
        types
            .iter()
            .enumerate()
            .filter(|&(i, t)| fits(i, t))
            .max_by_key(|&(i, t)| (score(t), core::cmp::Reverse(i)))
            .and_then(|(i, _)| u32::try_from(i).ok())
    }
}

/// A Vulkan device, ready to run vp9e's kernels.
#[derive(Clone)]
pub struct VulkanDevice {
    device: Arc<Device>,
}

impl fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanDevice")
            .field("name", &self.device.name)
            .field("priority", &self.device.priority)
            .finish_non_exhaustive()
    }
}

impl VulkanDevice {
    /// The global priority its queue got: HIGH where the driver permits it, else the default.
    pub fn priority(&self) -> &'static str {
        match self.device.priority {
            vk::QueueGlobalPriorityKHR::REALTIME => "realtime",
            vk::QueueGlobalPriorityKHR::HIGH => "high",
            vk::QueueGlobalPriorityKHR::LOW => "low",
            _ => "medium",
        }
    }

    /// Whether its batches run at NVIDIA's raised occupancy priority.
    pub fn occupancy_priority(&self) -> bool {
        self.device.occupancy.is_some()
    }
}

/// Device memory or host memory, freed on drop.
pub struct VulkanBuffer {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The host mapping of host memory; null for device memory.
    mapped: *mut u8,
    size: usize,
    address: u64,
}

// SAFETY: the buffer owns its allocation; the mapping is used only for copies the caller
// sequences against GPU work, as `GpuBuffer` requires.
unsafe impl Send for VulkanBuffer {}
// SAFETY: as above; `&self` methods only copy through the pointer.
unsafe impl Sync for VulkanBuffer {}

impl fmt::Debug for VulkanBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanBuffer")
            .field("buffer", &self.buffer)
            .field("size", &self.size)
            .field("memory", &self.memory())
            .finish_non_exhaustive()
    }
}

impl GpuBuffer for VulkanBuffer {
    fn size(&self) -> usize {
        self.size
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn memory(&self) -> Memory {
        if self.mapped.is_null() {
            Memory::Device
        } else {
            Memory::Host
        }
    }

    fn write(&self, offset: usize, data: &[u8]) -> Result<(), Error> {
        if self.mapped.is_null() {
            return Err(Error::NotHostMemory);
        }
        if !fits(offset, data.len(), self.size) {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the range lies inside the mapping (checked above), which is coherent and not
        // used by GPU work in flight (the trait's contract).
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.add(offset), data.len());
        };
        Ok(())
    }

    fn read(&self, offset: usize, out: &mut [u8]) -> Result<(), Error> {
        if self.mapped.is_null() {
            return Err(Error::NotHostMemory);
        }
        if !fits(offset, out.len(), self.size) {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: as in `write`, in the other direction.
        unsafe {
            core::ptr::copy_nonoverlapping(self.mapped.add(offset), out.as_mut_ptr(), out.len());
        };
        Ok(())
    }

    unsafe fn host_bytes(&self, offset: usize, len: usize) -> Result<&[u8], Error> {
        if self.mapped.is_null() {
            return Err(Error::NotHostMemory);
        }
        if !fits(offset, len, self.size) {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the range lies inside the coherent mapping (checked above), which lives as long
        // as `self`, and nothing writes it while the slice lives (the caller's contract).
        Ok(unsafe { core::slice::from_raw_parts(self.mapped.add(offset), len) })
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        let _ = self.device.wait_submitted();
        // SAFETY: the handles came from `alloc` and are destroyed once, after the work that may
        // use them; null handles are ignored, and freeing the memory unmaps it.
        unsafe {
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

/// A compute pipeline for one kernel.
pub struct VulkanKernel {
    device: Arc<Device>,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    group: [u32; 3],
}

impl fmt::Debug for VulkanKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanKernel")
            .field("pipeline", &self.pipeline)
            .field("group", &self.group)
            .finish_non_exhaustive()
    }
}

impl Drop for VulkanKernel {
    fn drop(&mut self) {
        let _ = self.device.wait_submitted();
        // SAFETY: the handles came from `load` and are destroyed once, after the work that may
        // use them; null handles are ignored.
        unsafe {
            let device = &self.device.device;
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

/// A command pool, a command buffer from it, and the timestamp queries it records into. The
/// device keeps them from batch to batch, and destroys them with itself.
#[derive(Debug)]
struct Commands {
    pool: vk::CommandPool,
    buffer: vk::CommandBuffer,
    /// Null until a batch first records a timestamp.
    queries: vk::QueryPool,
    timestamps: u32,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// Work being recorded. Nothing runs until it is submitted.
#[derive(Debug)]
pub struct VulkanBatch {
    device: Arc<Device>,
    /// Taken by `submit`.
    commands: Option<Commands>,
    /// The fence value the batch waits for, and the one it signals, with its submission.
    wait: Option<(vk::Semaphore, u64)>,
    signal: Option<(vk::Semaphore, u64)>,
}

/// A Direct3D 11 texture imported into the device: an image bound to the texture's memory.
pub struct VulkanTexture {
    device: Arc<Device>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: TextureFormat,
    width: u32,
    height: u32,
}

impl fmt::Debug for VulkanTexture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanTexture")
            .field("format", &self.format)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl Drop for VulkanTexture {
    fn drop(&mut self) {
        let _ = self.device.wait_submitted();
        // SAFETY: the handles came from `import_texture` and are destroyed once, after the work
        // that may use them; null handles are ignored.
        unsafe {
            self.device.device.destroy_image(self.image, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

/// A Direct3D 11 fence imported into the device as a timeline semaphore.
pub struct VulkanFence {
    device: Arc<Device>,
    semaphore: vk::Semaphore,
}

impl fmt::Debug for VulkanFence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanFence").finish_non_exhaustive()
    }
}

impl Drop for VulkanFence {
    fn drop(&mut self) {
        let _ = self.device.wait_submitted();
        // SAFETY: the semaphore came from `import_fence` and is destroyed once, after the work
        // that may use it; a null one is ignored.
        unsafe { self.device.device.destroy_semaphore(self.semaphore, None) };
    }
}

/// The barrier that hands a Direct3D 11 texture's image between the APIs: from the external
/// queue family before a copy (`acquire`), back to it after (`!acquire`). Images shared with
/// Direct3D 11 stay in the general layout, the one APIs without layouts expect.
fn handover(image: vk::Image, family: u32, acquire: bool) -> vk::ImageMemoryBarrier2<'static> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let barrier = vk::ImageMemoryBarrier2::default()
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(range);
    if acquire {
        barrier
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(family)
    } else {
        barrier
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_queue_family_index(family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
    }
}

impl VulkanBatch {
    fn commands(&mut self) -> Result<&mut Commands, Error> {
        self.commands.as_mut().ok_or(Error::OutOfBounds)
    }
}

impl Drop for VulkanBatch {
    fn drop(&mut self) {
        // Never submitted: nothing runs it.
        if let Some(commands) = self.commands.take() {
            self.device.give_commands(commands);
        }
    }
}

/// Submitted work, done once the timeline reaches its value.
#[derive(Debug)]
pub struct VulkanPending {
    device: Arc<Device>,
    /// Some while the pending result lives.
    commands: Option<Commands>,
    value: u64,
}

impl Drop for VulkanPending {
    fn drop(&mut self) {
        // The command buffer and its queries may be reused only once the work is done.
        let _ = self.device.wait_for(self.value, u64::MAX);
        if let Some(commands) = self.commands.take() {
            self.device.give_commands(commands);
        }
    }
}

impl VulkanDevice {
    /// Every operation waits for all writes of the ones before it, a batch's first for those of the
    /// batches submitted before: the queue starts batches in order, but nothing else keeps one's
    /// work from overlapping the next one's.
    ///
    /// The operations are dispatches, buffer copies and fills, and copies from textures, so the
    /// barrier names the compute and transfer stages and their reads and writes: every command
    /// and all memory cost the RTX 5060 about 4.1 us a dependent dispatch, these about 1.2 (D63).
    /// It names `SHADER_WRITE` and `SHADER_READ`, not their equals for storage buffers: the Arc
    /// A380's driver makes no writes available for `SHADER_STORAGE_WRITE`.
    fn barrier(&self, commands: &Commands) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let stages = S::COMPUTE_SHADER | S::ALL_TRANSFER;
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(stages)
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_stage_mask(stages)
            .dst_access_mask(
                A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE,
            );
        let barriers = [barrier];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the command buffer is recording, on this device.
        unsafe {
            self.device
                .device
                .cmd_pipeline_barrier2(commands.buffer, &dependency);
        };
    }
}

impl Gpu for VulkanDevice {
    type Buffer = VulkanBuffer;
    type Kernel = VulkanKernel;
    type Batch = VulkanBatch;
    type Pending = VulkanPending;
    type Texture = VulkanTexture;
    type Fence = VulkanFence;

    fn name(&self) -> &str {
        &self.device.name
    }

    fn vendor(&self) -> Vendor {
        self.device.vendor
    }

    fn caches_host_memory(&self) -> bool {
        true
    }

    /// Device memory is device-local, out of the host's reach where the GPU has memory of its
    /// own. Host memory is host-visible and coherent, preferably cached for the host's reads and
    /// in system memory, as pinned memory is under CUDA.
    fn alloc(&self, bytes: usize, memory: Memory) -> Result<VulkanBuffer, Error> {
        let size = bytes.max(4);
        let device = &self.device.device;
        let info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is live.
        let buffer = unsafe { device.create_buffer(&info, None) }?;
        let mut owned = VulkanBuffer {
            device: Arc::clone(&self.device),
            buffer,
            memory: vk::DeviceMemory::null(),
            mapped: core::ptr::null_mut(),
            size,
            address: 0,
        };
        // SAFETY: the buffer is live.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        use vk::MemoryPropertyFlags as F;
        let index = match memory {
            Memory::Device => {
                self.device
                    .memory_type(&requirements, F::DEVICE_LOCAL, F::empty(), F::HOST_VISIBLE)
            }
            Memory::Host => self.device.memory_type(
                &requirements,
                F::HOST_VISIBLE | F::HOST_COHERENT,
                F::HOST_CACHED,
                F::DEVICE_LOCAL,
            ),
        }
        .ok_or(Error::NoMemoryType)?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index)
            .push_next(&mut flags);
        // SAFETY: the allocate info and its chain outlive the call.
        owned.memory = unsafe { device.allocate_memory(&allocate, None) }?;
        // SAFETY: the memory satisfies the buffer's requirements.
        unsafe { device.bind_buffer_memory(buffer, owned.memory, 0) }?;
        if memory == Memory::Host {
            // SAFETY: the memory is host-visible and not yet mapped.
            owned.mapped = unsafe {
                device.map_memory(owned.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            }?
            .cast();
        }
        let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is bound and was created for device addresses.
        owned.address = unsafe { device.get_buffer_device_address(&address) };
        Ok(owned)
    }

    fn load(&self, kernel: &Kernel) -> Result<VulkanKernel, Error> {
        let device = &self.device.device;
        let words = ash::util::read_spv(&mut Cursor::new(kernel.spirv))
            .map_err(|_| Error::InvalidKernel)?;
        let mut owned = VulkanKernel {
            device: Arc::clone(&self.device),
            module: vk::ShaderModule::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            group: kernel.group,
        };
        let module = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the code is whole SPIR-V words.
        owned.module = unsafe { device.create_shader_module(&module, None) }?;
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(PUSH_CONSTANTS);
        let layout = vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(core::slice::from_ref(&range));
        // SAFETY: the create info outlives the call.
        owned.layout = unsafe { device.create_pipeline_layout(&layout, None) }?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(owned.module)
            .name(kernel.name);
        let mut lanes = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(32);
        let threads: u32 = kernel.group.iter().product();
        let stage = match self.device.lanes_32 {
            Some(most) if threads <= most => stage.push_next(&mut lanes),
            _ => stage,
        };
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(owned.layout);
        // SAFETY: the create info outlives the call.
        let pipelines =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
                .map_err(|(_, result)| result)?;
        owned.pipeline = pipelines.first().copied().ok_or(Error::InvalidKernel)?;
        Ok(owned)
    }

    fn batch(&self) -> Result<VulkanBatch, Error> {
        let device = &self.device.device;
        let reused = {
            let mut free = self
                .device
                .free
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            free.pop()
        };
        let commands = match reused {
            Some(commands) => commands,
            None => self.device.new_commands()?,
        };
        // From here on the commands are the batch's, handed back if it fails.
        let mut batch = VulkanBatch {
            device: Arc::clone(&self.device),
            commands: Some(commands),
            wait: None,
            signal: None,
        };
        let commands = batch.commands()?;
        commands.timestamps = 0;
        // SAFETY: the pool's earlier work, if any, is done (its pending result waited for it
        // before handing it back), so its buffer may be reset and recorded again.
        unsafe { device.reset_command_pool(commands.pool, vk::CommandPoolResetFlags::empty()) }?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a reset command buffer, recorded by this batch alone.
        unsafe { device.begin_command_buffer(commands.buffer, &begin) }?;
        if commands.queries != vk::QueryPool::null() {
            // SAFETY: the command buffer is recording; the reset precedes every write.
            unsafe {
                device.cmd_reset_query_pool(commands.buffer, commands.queries, 0, MAX_TIMESTAMPS)
            };
        }
        if let Some(set_occupancy) = self.device.occupancy {
            let parameters = OccupancyParameters {
                s_type: OCCUPANCY_PARAMETERS,
                p_next: core::ptr::null(),
                occupancy_priority: OCCUPANCY_HIGH,
                occupancy_throttling: 0.0,
            };
            // SAFETY: the extension and its feature are enabled; the command buffer is
            // recording on a compute queue.
            unsafe { set_occupancy(commands.buffer, &parameters) };
        }
        Ok(batch)
    }

    fn copy(
        &self,
        batch: &mut VulkanBatch,
        from: &VulkanBuffer,
        from_offset: usize,
        to: &VulkanBuffer,
        to_offset: usize,
        bytes: usize,
    ) -> Result<(), Error> {
        if !fits(from_offset, bytes, from.size) || !fits(to_offset, bytes, to.size) {
            return Err(Error::OutOfBounds);
        }
        if bytes == 0 {
            return Ok(());
        }
        let commands = batch.commands()?;
        self.barrier(commands);
        let region = vk::BufferCopy::default()
            .src_offset(from_offset as u64)
            .dst_offset(to_offset as u64)
            .size(bytes as u64);
        // SAFETY: both ranges lie inside their buffers (checked above), and the command buffer
        // is recording.
        unsafe {
            self.device
                .device
                .cmd_copy_buffer(commands.buffer, from.buffer, to.buffer, &[region]);
        };
        Ok(())
    }

    fn fill(
        &self,
        batch: &mut VulkanBatch,
        buffer: &VulkanBuffer,
        offset: usize,
        bytes: usize,
        value: u32,
    ) -> Result<(), Error> {
        if !offset.is_multiple_of(4) || !bytes.is_multiple_of(4) {
            return Err(Error::Unaligned);
        }
        if !fits(offset, bytes, buffer.size) {
            return Err(Error::OutOfBounds);
        }
        if bytes == 0 {
            return Ok(());
        }
        let commands = batch.commands()?;
        self.barrier(commands);
        // SAFETY: the range lies inside the buffer and is word-aligned (checked above), and the
        // command buffer is recording.
        unsafe {
            self.device.device.cmd_fill_buffer(
                commands.buffer,
                buffer.buffer,
                offset as u64,
                bytes as u64,
                value,
            );
        };
        Ok(())
    }

    fn dispatch<P: KernelParams>(
        &self,
        batch: &mut VulkanBatch,
        kernel: &VulkanKernel,
        groups: [u32; 3],
        params: &P,
    ) -> Result<(), Error> {
        let bytes = param_bytes(params);
        if bytes.len() > PUSH_CONSTANTS as usize {
            return Err(Error::InvalidKernel);
        }
        let commands = batch.commands()?;
        self.barrier(commands);
        let device = &self.device.device;
        let cb = commands.buffer;
        // SAFETY: the pipeline takes up to `PUSH_CONSTANTS` bytes of push constants (checked
        // above), and the command buffer is recording.
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            device.cmd_push_constants(cb, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            device.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        };
        Ok(())
    }

    fn timestamp(&self, batch: &mut VulkanBatch) -> Result<(), Error> {
        let commands = batch.commands()?;
        let device = &self.device.device;
        if self.device.timestamp_mask == 0 {
            return Err(Error::NoDevice);
        }
        if commands.queries == vk::QueryPool::null() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(MAX_TIMESTAMPS);
            // SAFETY: the device is live.
            commands.queries = unsafe { device.create_query_pool(&info, None) }?;
            // SAFETY: the command buffer is recording; the reset precedes every write.
            unsafe {
                device.cmd_reset_query_pool(commands.buffer, commands.queries, 0, MAX_TIMESTAMPS)
            };
        }
        if commands.timestamps == MAX_TIMESTAMPS {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the query was reset above and is written once; the write waits for every
        // command before it to finish.
        unsafe {
            device.cmd_write_timestamp2(
                commands.buffer,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                commands.queries,
                commands.timestamps,
            );
        };
        commands.timestamps += 1;
        Ok(())
    }

    fn submit(&self, mut batch: VulkanBatch) -> Result<VulkanPending, Error> {
        let (wait, signal) = (batch.wait.take(), batch.signal.take());
        let commands = batch.commands()?;
        let device = &self.device.device;
        // The host must see every write once the work is done.
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ);
        let barriers = [barrier];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        // SAFETY: the command buffer is recording, and ends here.
        unsafe {
            device.cmd_pipeline_barrier2(commands.buffer, &dependency);
            device.end_command_buffer(commands.buffer)?;
        }
        let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(commands.buffer)];
        let mut queue = self
            .device
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let value = queue.submitted + 1;
        // The ownership handovers of shared textures wait for the fence at every stage.
        let fence = |(semaphore, value): (vk::Semaphore, u64)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        };
        let waits = wait.map(fence);
        let own = fence((self.device.timeline, value));
        let signals = [own, signal.map_or(own, fence)];
        let signals = signals
            .get(..1 + usize::from(signal.is_some()))
            .unwrap_or_default();
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(waits.as_slice())
            .command_buffer_infos(&buffers)
            .signal_semaphore_infos(signals);
        // SAFETY: the queue is held by this thread alone; the command buffer is complete and
        // outlives the work (`VulkanPending` waits before handing it back).
        unsafe { device.queue_submit2(queue.queue, &[submit], vk::Fence::null()) }?;
        queue.submitted = value;
        Ok(VulkanPending {
            device: Arc::clone(&self.device),
            commands: batch.commands.take(),
            value,
        })
    }

    fn wait(&self, pending: &VulkanPending) -> Result<(), Error> {
        Ok(self.device.wait_for(pending.value, u64::MAX)?)
    }

    unsafe fn import_texture(
        &self,
        handle: *mut c_void,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<VulkanTexture, Error> {
        let win32 = self.device.win32.as_ref().ok_or(Error::Unsupported)?;
        let device = &self.device.device;
        let kind = vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE;
        // ash spells a Win32 handle as an integer.
        let handle = handle as vk::HANDLE;
        let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(kind);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(match format {
                TextureFormat::Bgra8 => vk::Format::B8G8R8A8_UNORM,
                TextureFormat::Rgb10a2 => vk::Format::A2B10G10R10_UNORM_PACK32,
                TextureFormat::Rgba16f => vk::Format::R16G16B16A16_SFLOAT,
            })
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external);
        // SAFETY: the device is live and the create info outlives the call.
        let image = unsafe { device.create_image(&info, None) }?;
        // From here on the image is the texture's, destroyed on any error.
        let mut texture = VulkanTexture {
            device: Arc::clone(&self.device),
            image,
            memory: vk::DeviceMemory::null(),
            format,
            width,
            height,
        };
        // SAFETY: the image is live.
        let mut requirements = unsafe { device.get_image_memory_requirements(image) };
        let mut properties = vk::MemoryWin32HandlePropertiesKHR::default();
        // SAFETY: the handle is a D3D11 texture's (the caller's contract).
        unsafe {
            win32
                .memory
                .get_memory_win32_handle_properties(kind, handle, &mut properties)
        }?;
        requirements.memory_type_bits &= properties.memory_type_bits;
        use vk::MemoryPropertyFlags as F;
        let index = self
            .device
            .memory_type(&requirements, F::empty(), F::DEVICE_LOCAL, F::empty())
            .ok_or(Error::NoMemoryType)?;
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(kind)
            .handle(handle);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        // The size is the OS's for a D3D11 texture, whatever is asked.
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        // SAFETY: the allocate info and its chain outlive the call; the import does not take
        // the handle over.
        texture.memory = unsafe { device.allocate_memory(&allocate, None) }?;
        // SAFETY: the memory is the image's own.
        unsafe { device.bind_image_memory(image, texture.memory, 0) }?;
        Ok(texture)
    }

    fn copy_texture(
        &self,
        batch: &mut VulkanBatch,
        texture: &VulkanTexture,
        buffer: &VulkanBuffer,
        offset: usize,
        pitch: usize,
    ) -> Result<(), Error> {
        let format = texture.format;
        let (_, rows) = texture_rows(
            format,
            texture.width,
            texture.height,
            offset,
            pitch,
            buffer.size,
        )?;
        let count = |n: usize| u32::try_from(n).map_err(|_| Error::OutOfBounds);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset as u64)
            .buffer_row_length(count(pitch / format.texel_bytes())?)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: texture.width,
                height: count(rows)?,
                depth: 1,
            });
        let family = self.device.family;
        let commands = batch.commands()?;
        self.barrier(commands);
        let device = &self.device.device;
        let acquire = [handover(texture.image, family, true)];
        let release = [handover(texture.image, family, false)];
        // SAFETY: the command buffer is recording; the image is the texture's, in the general
        // layout, and the region lies inside it and the buffer (checked above).
        unsafe {
            device.cmd_pipeline_barrier2(
                commands.buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&acquire),
            );
            device.cmd_copy_image_to_buffer(
                commands.buffer,
                texture.image,
                vk::ImageLayout::GENERAL,
                buffer.buffer,
                &[region],
            );
            device.cmd_pipeline_barrier2(
                commands.buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&release),
            );
        }
        Ok(())
    }

    unsafe fn import_fence(&self, handle: *mut c_void) -> Result<VulkanFence, Error> {
        let win32 = self.device.win32.as_ref().ok_or(Error::Unsupported)?;
        // ash spells a Win32 handle as an integer.
        let handle = handle as vk::HANDLE;
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the device is live and the create info outlives the call.
        let semaphore = unsafe { self.device.device.create_semaphore(&info, None) }?;
        let fence = VulkanFence {
            device: Arc::clone(&self.device),
            semaphore,
        };
        // A D3D11 fence imports by the D3D12 fence's handle type, which it shares.
        let import = vk::ImportSemaphoreWin32HandleInfoKHR::default()
            .semaphore(semaphore)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D11_FENCE)
            .handle(handle);
        // SAFETY: the handle is a D3D11 fence's (the caller's contract); the import does not take
        // it over.
        unsafe { win32.semaphore.import_semaphore_win32_handle(&import) }?;
        Ok(fence)
    }

    fn wait_fence(
        &self,
        batch: &mut VulkanBatch,
        fence: &VulkanFence,
        value: u64,
    ) -> Result<(), Error> {
        if batch.wait.is_some() {
            return Err(Error::Unsupported);
        }
        batch.wait = Some((fence.semaphore, value));
        Ok(())
    }

    fn signal_fence(
        &self,
        batch: &mut VulkanBatch,
        fence: &VulkanFence,
        value: u64,
    ) -> Result<(), Error> {
        if batch.signal.is_some() {
            return Err(Error::Unsupported);
        }
        batch.signal = Some((fence.semaphore, value));
        Ok(())
    }

    fn wait_timeout(&self, pending: &VulkanPending, timeout: Duration) -> Result<bool, Error> {
        let ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        match self.device.wait_for(pending.value, ns) {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn done(&self, pending: &VulkanPending) -> Result<bool, Error> {
        // SAFETY: the semaphore is this device's.
        let value = unsafe {
            self.device
                .device
                .get_semaphore_counter_value(self.device.timeline)
        }?;
        Ok(value >= pending.value)
    }

    fn timestamps(&self, pending: &VulkanPending, out: &mut [u64]) -> Result<usize, Error> {
        let Some(commands) = &pending.commands else {
            return Ok(0);
        };
        let count = usize::try_from(commands.timestamps).unwrap_or(0);
        if count == 0 {
            return Ok(0);
        }
        let ticks = out.get_mut(..count).ok_or(Error::OutOfBounds)?;
        // SAFETY: the queries were written by the submitted work; the call waits for them.
        unsafe {
            self.device.device.get_query_pool_results(
                commands.queries,
                0,
                ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }?;
        let mask = self.device.timestamp_mask;
        let first = ticks.first().copied().unwrap_or(0) & mask;
        for tick in ticks.iter_mut() {
            *tick = ticks_to_ns(
                (*tick & mask).wrapping_sub(first) & mask,
                self.device.tick_ns,
            );
        }
        Ok(count)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a nonnegative duration far below 2^53 ns"
)]
fn ticks_to_ns(ticks: u64, tick_ns: f64) -> u64 {
    (ticks as f64 * tick_ns).round().max(0.0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_take_turns_on_the_arc_a_series_alone() {
        // The first and the last ID of the generation, an A770, an A380 and a Flex 140.
        for id in [0x5690, 0x56a0, 0x56a5, 0x56c1, 0x56c2] {
            assert!(engines_take_turns(0x8086, id), "{id:#x}");
        }
        // An Arc B580, an Iris Xe Max, Alder Lake's and Meteor Lake's GPUs; another maker's.
        for id in [0xe20b, 0x4905, 0x46a6, 0x7d55] {
            assert!(!engines_take_turns(0x8086, id), "{id:#x}");
        }
        assert!(!engines_take_turns(0x1002, 0x56a5));
    }
}
