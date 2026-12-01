//! The Vulkan runtime: one compute queue on one physical device.

use core::fmt;
use std::io::Cursor;

use ash::vk;
use vp9e_kernels::{Kernel, KernelParams, param_bytes};

use crate::Error;

impl From<vk::Result> for Error {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

/// The Vulkan loader and an instance on it.
pub struct VulkanInstance {
    // Keeps the loader library open for as long as the instance lives.
    _entry: ash::Entry,
    instance: ash::Instance,
}

impl fmt::Debug for VulkanInstance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanInstance")
            .field("handle", &self.instance.handle())
            .finish()
    }
}

impl VulkanInstance {
    /// Opens the system's Vulkan loader, from System32 only, and creates a Vulkan 1.3 instance.
    pub fn new() -> Result<Self, Error> {
        let path = vp9e_sys::system_library_path("vulkan-1.dll").ok_or(Error::VulkanMissing)?;
        // SAFETY: loading the system's Vulkan loader runs only its own initialization.
        let entry = unsafe { ash::Entry::load_from(path) }.map_err(|_| Error::VulkanMissing)?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"vp9e")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the create info and everything it points to outlive the call.
        let instance = unsafe { entry.create_instance(&info, None) }?;
        Ok(Self {
            _entry: entry,
            instance,
        })
    }

    /// Every physical device the loader reports, in its order.
    pub fn physical_devices(&self) -> Result<Vec<vk::PhysicalDevice>, Error> {
        // SAFETY: the instance is live.
        Ok(unsafe { self.instance.enumerate_physical_devices() }?)
    }

    /// Opens `physical` with one compute queue: a compute-only family where the device has one,
    /// which runs beside graphics work, and any compute family otherwise.
    pub fn open(&self, physical: vk::PhysicalDevice) -> Result<VulkanDevice<'_>, Error> {
        VulkanDevice::open(self, physical)
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        // SAFETY: every device borrows the instance, so all are gone by now.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// A logical device with one compute queue.
pub struct VulkanDevice<'i> {
    // The device must not outlive the instance it was created on.
    _instance: core::marker::PhantomData<&'i VulkanInstance>,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    memory: vk::PhysicalDeviceMemoryProperties,
    name: String,
}

impl fmt::Debug for VulkanDevice<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanDevice")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl<'i> VulkanDevice<'i> {
    fn open(instance: &'i VulkanInstance, physical: vk::PhysicalDevice) -> Result<Self, Error> {
        let vk = &instance.instance;
        // SAFETY: `physical` came from this instance.
        let properties = unsafe { vk.get_physical_device_properties(physical) };
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if properties.api_version < vk::API_VERSION_1_3 {
            return Err(Error::NoDevice);
        }

        // SAFETY: as above.
        let families = unsafe { vk.get_physical_device_queue_family_properties(physical) };
        let compute_only = |f: &vk::QueueFamilyProperties| {
            f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        };
        let compute =
            |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let family = families
            .iter()
            .position(compute_only)
            .or_else(|| families.iter().position(compute))
            .and_then(|index| u32::try_from(index).ok())
            .ok_or(Error::NoDevice)?;

        let priorities = [1.0_f32];
        let queue = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let mut features12 =
            vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(core::slice::from_ref(&queue))
            .enabled_features(&features)
            .push_next(&mut features12);
        // SAFETY: the create info and its chain outlive the call.
        let device = unsafe { vk.create_device(physical, &info, None) }?;

        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: the device is live.
        let pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(result) => {
                // SAFETY: nothing else was created on the device.
                unsafe { device.destroy_device(None) };
                return Err(result.into());
            }
        };
        // SAFETY: queue 0 of `family` was requested above.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: `physical` came from this instance.
        let memory = unsafe { vk.get_physical_device_memory_properties(physical) };
        Ok(Self {
            _instance: core::marker::PhantomData,
            device,
            queue,
            pool,
            memory,
            name,
        })
    }

    /// The device's name, as the driver reports it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Allocates `bytes` of host-visible, coherent memory with a device address: the host writes
    /// and reads it directly, and kernels reach it through its address.
    pub fn alloc_host_visible(&self, bytes: u64) -> Result<VulkanBuffer<'_>, Error> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is live.
        let buffer = unsafe { self.device.create_buffer(&info, None) }?;
        let mut owned = VulkanBuffer {
            device: &self.device,
            buffer,
            memory: vk::DeviceMemory::null(),
            mapped: core::ptr::null_mut(),
            bytes,
            address: 0,
        };

        // SAFETY: the buffer is live.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let index = (0..self.memory.memory_type_count)
            .find(|&i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && self
                        .memory
                        .memory_types
                        .get(i as usize)
                        .is_some_and(|t| t.property_flags.contains(wanted))
            })
            .ok_or(Error::NoMemoryType)?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index)
            .push_next(&mut flags);
        // SAFETY: the allocate info and its chain outlive the call.
        owned.memory = unsafe { self.device.allocate_memory(&allocate, None) }?;
        // SAFETY: the memory satisfies the buffer's requirements.
        unsafe { self.device.bind_buffer_memory(buffer, owned.memory, 0) }?;
        // SAFETY: the memory is host-visible and not yet mapped.
        owned.mapped = unsafe {
            self.device
                .map_memory(owned.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }?
        .cast();
        let address = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is bound and was created for device addresses.
        owned.address = unsafe { self.device.get_buffer_device_address(&address) };
        Ok(owned)
    }

    /// Builds a compute pipeline for `kernel`, taking `P` as its push constants.
    pub fn load<P: KernelParams>(&self, kernel: &Kernel) -> Result<VulkanKernel<'_>, Error> {
        let words = ash::util::read_spv(&mut Cursor::new(kernel.spirv))
            .map_err(|_| Error::InvalidKernel)?;
        let mut owned = VulkanKernel {
            device: &self.device,
            module: vk::ShaderModule::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            group_size: kernel.group_size,
        };
        let module = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the code is whole SPIR-V words.
        owned.module = unsafe { self.device.create_shader_module(&module, None) }?;

        let size = u32::try_from(size_of::<P>()).map_err(|_| Error::InvalidKernel)?;
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size);
        let layout = vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(core::slice::from_ref(&range));
        // SAFETY: the create info outlives the call.
        owned.layout = unsafe { self.device.create_pipeline_layout(&layout, None) }?;

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(owned.module)
            .name(kernel.name);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(owned.layout);
        // SAFETY: the create info outlives the call.
        let pipelines = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        }
        .map_err(|(_, result)| result)?;
        owned.pipeline = pipelines.first().copied().ok_or(Error::InvalidKernel)?;
        Ok(owned)
    }

    /// Runs `groups` workgroups of `kernel` and waits for them; the host then sees every write.
    pub fn dispatch<P: KernelParams>(
        &self,
        kernel: &VulkanKernel<'_>,
        groups: u32,
        params: &P,
    ) -> Result<(), Error> {
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is live and used from one thread.
        let buffers = unsafe { self.device.allocate_command_buffers(&allocate) }?;
        let result = self.record_and_run(&buffers, kernel, groups, param_bytes(params));
        // SAFETY: the work has finished or never started; the buffers came from this pool.
        unsafe { self.device.free_command_buffers(self.pool, &buffers) };
        result
    }

    fn record_and_run(
        &self,
        buffers: &[vk::CommandBuffer],
        kernel: &VulkanKernel<'_>,
        groups: u32,
        params: &[u8],
    ) -> Result<(), Error> {
        let &[cb] = buffers else {
            return Err(Error::InvalidKernel);
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` is a fresh primary command buffer from this device's pool, recorded here
        // and submitted once; every handle it names is live until the fence below signals.
        unsafe {
            self.device.begin_command_buffer(cb, &begin)?;
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            self.device.cmd_push_constants(
                cb,
                kernel.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                params,
            );
            self.device.cmd_dispatch(cb, groups, 1, 1);
            // The shader's writes must reach the host before it reads the mapped memory.
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            self.device.end_command_buffer(cb)?;
        }
        // SAFETY: the device is live.
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }?;
        let submit = vk::SubmitInfo::default().command_buffers(buffers);
        // SAFETY: the queue is used from one thread; the fence is fresh and unsignaled.
        let result = unsafe { self.device.queue_submit(self.queue, &[submit], fence) }
            // SAFETY: the fence belongs to this submission.
            .and_then(|()| unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) });
        // SAFETY: the fence has signaled, or the submission failed and it never will be used.
        unsafe { self.device.destroy_fence(fence, None) };
        Ok(result?)
    }
}

impl Drop for VulkanDevice<'_> {
    fn drop(&mut self) {
        // SAFETY: every buffer and kernel borrows this device, so all are gone, and no work is
        // pending once the device is idle.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
        }
    }
}

/// A buffer in host-visible memory, mapped for its whole life.
pub struct VulkanBuffer<'d> {
    device: &'d ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    bytes: u64,
    address: u64,
}

impl fmt::Debug for VulkanBuffer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanBuffer")
            .field("buffer", &self.buffer)
            .field("bytes", &self.bytes)
            .field("address", &self.address)
            .finish_non_exhaustive()
    }
}

impl VulkanBuffer<'_> {
    /// The device address kernels take.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// Copies `data` to the start of the buffer.
    pub fn upload(&self, data: &[u8]) -> Result<(), Error> {
        if data.len() as u64 > self.bytes {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: the mapping covers `bytes`, the copy fits it, and no kernel is running on it.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped, data.len()) };
        Ok(())
    }

    /// Copies the start of the buffer into `data`.
    pub fn download(&self, data: &mut [u8]) -> Result<(), Error> {
        if data.len() as u64 > self.bytes {
            return Err(Error::OutOfBounds);
        }
        // SAFETY: as above, in the other direction.
        unsafe { core::ptr::copy_nonoverlapping(self.mapped, data.as_mut_ptr(), data.len()) };
        Ok(())
    }
}

impl Drop for VulkanBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the handles came from `alloc_host_visible`, are destroyed once, and no work on
        // them is pending (dispatch waits). Null handles are ignored.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A compute pipeline for one kernel.
pub struct VulkanKernel<'d> {
    device: &'d ash::Device,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    group_size: u32,
}

impl fmt::Debug for VulkanKernel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanKernel")
            .field("pipeline", &self.pipeline)
            .field("group_size", &self.group_size)
            .finish_non_exhaustive()
    }
}

impl VulkanKernel<'_> {
    /// The workgroup width the kernel declares.
    pub fn group_size(&self) -> u32 {
        self.group_size
    }
}

impl Drop for VulkanKernel<'_> {
    fn drop(&mut self) {
        // SAFETY: the handles came from `load` and are destroyed once; null handles are ignored.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_shader_module(self.module, None);
        }
    }
}
