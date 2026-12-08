//! Exact `VK_EXT_descriptor_heap` and `VK_KHR_shader_untyped_pointers` FFI bindings
//! matching `/usr/include/vulkan/vulkan_core.h` (Vulkan 1.4.363).

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{CStr, c_void};

use ash::vk;

pub const VK_EXT_DESCRIPTOR_HEAP_NAME: &CStr = c"VK_EXT_descriptor_heap";
pub const VK_KHR_SHADER_UNTYPED_POINTERS_NAME: &CStr = c"VK_KHR_shader_untyped_pointers";

pub const STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000135001);
pub const STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000135002);
pub const STRUCTURE_TYPE_BIND_HEAP_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000135003);
pub const STRUCTURE_TYPE_PUSH_DATA_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000135004);
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000135008);
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000135009);
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1000387000);

pub const BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT: vk::BufferUsageFlags =
    vk::BufferUsageFlags::from_raw(0x1000_0000);
pub const PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT: vk::PipelineCreateFlags2KHR =
    vk::PipelineCreateFlags2KHR::from_raw(0x0010_0000_0000);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAddressRangeEXT {
    pub address: *mut c_void,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAddressRangeConstEXT {
    pub address: *const c_void,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DeviceAddressRangeEXT {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageDescriptorInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub p_view: *const vk::ImageViewCreateInfo<'static>,
    pub layout: vk::ImageLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union ResourceDescriptorDataEXT {
    pub p_image: *const ImageDescriptorInfoEXT,
    pub p_address_range: *const DeviceAddressRangeEXT,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResourceDescriptorInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: vk::DescriptorType,
    pub data: ResourceDescriptorDataEXT,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BindHeapInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub heap_range: DeviceAddressRangeEXT,
    pub reserved_range_offset: vk::DeviceSize,
    pub reserved_range_size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PushDataInfoEXT {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub offset: u32,
    pub data: HostAddressRangeConstEXT,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceDescriptorHeapFeaturesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub descriptor_heap: vk::Bool32,
    pub descriptor_heap_capture_replay: vk::Bool32,
}

impl Default for PhysicalDeviceDescriptorHeapFeaturesEXT {
    fn default() -> Self {
        Self {
            s_type: STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT,
            p_next: std::ptr::null_mut(),
            descriptor_heap: vk::FALSE,
            descriptor_heap_capture_replay: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceShaderUntypedPointersFeaturesKHR {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_untyped_pointers: vk::Bool32,
}

impl Default for PhysicalDeviceShaderUntypedPointersFeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            shader_untyped_pointers: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PhysicalDeviceDescriptorHeapPropertiesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub sampler_heap_alignment: vk::DeviceSize,
    pub resource_heap_alignment: vk::DeviceSize,
    pub max_sampler_heap_size: vk::DeviceSize,
    pub max_resource_heap_size: vk::DeviceSize,
    pub min_sampler_heap_reserved_range: vk::DeviceSize,
    pub min_sampler_heap_reserved_range_with_embedded: vk::DeviceSize,
    pub min_resource_heap_reserved_range: vk::DeviceSize,
    pub sampler_descriptor_size: vk::DeviceSize,
    pub image_descriptor_size: vk::DeviceSize,
    pub buffer_descriptor_size: vk::DeviceSize,
    pub sampler_descriptor_alignment: vk::DeviceSize,
    pub image_descriptor_alignment: vk::DeviceSize,
    pub buffer_descriptor_alignment: vk::DeviceSize,
    pub max_push_data_size: vk::DeviceSize,
    pub image_capture_replay_opaque_data_size: usize,
    pub max_descriptor_heap_embedded_samplers: u32,
    pub sampler_ycbcr_conversion_count: u32,
    pub sparse_descriptor_heaps: vk::Bool32,
    pub protected_descriptor_heaps: vk::Bool32,
}

impl Default for PhysicalDeviceDescriptorHeapPropertiesEXT {
    fn default() -> Self {
        Self {
            s_type: STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT,
            p_next: std::ptr::null_mut(),
            sampler_heap_alignment: 0,
            resource_heap_alignment: 0,
            max_sampler_heap_size: 0,
            max_resource_heap_size: 0,
            min_sampler_heap_reserved_range: 0,
            min_sampler_heap_reserved_range_with_embedded: 0,
            min_resource_heap_reserved_range: 0,
            sampler_descriptor_size: 0,
            image_descriptor_size: 0,
            buffer_descriptor_size: 0,
            sampler_descriptor_alignment: 0,
            image_descriptor_alignment: 0,
            buffer_descriptor_alignment: 0,
            max_push_data_size: 0,
            image_capture_replay_opaque_data_size: 0,
            max_descriptor_heap_embedded_samplers: 0,
            sampler_ycbcr_conversion_count: 0,
            sparse_descriptor_heaps: vk::FALSE,
            protected_descriptor_heaps: vk::FALSE,
        }
    }
}

pub type PfnWriteSamplerDescriptorsEXT = unsafe extern "system" fn(
    device: vk::Device,
    sampler_count: u32,
    p_samplers: *const vk::SamplerCreateInfo<'static>,
    p_descriptors: *const HostAddressRangeEXT,
) -> vk::Result;

pub type PfnWriteResourceDescriptorsEXT = unsafe extern "system" fn(
    device: vk::Device,
    resource_count: u32,
    p_resources: *const ResourceDescriptorInfoEXT,
    p_descriptors: *const HostAddressRangeEXT,
) -> vk::Result;

pub type PfnCmdBindSamplerHeapEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    p_bind_info: *const BindHeapInfoEXT,
);

pub type PfnCmdBindResourceHeapEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    p_bind_info: *const BindHeapInfoEXT,
);

pub type PfnCmdPushDataEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    p_push_data_info: *const PushDataInfoEXT,
);

pub struct DescriptorHeapFn {
    pub write_sampler_descriptors: PfnWriteSamplerDescriptorsEXT,
    pub write_resource_descriptors: PfnWriteResourceDescriptorsEXT,
    pub cmd_bind_sampler_heap: PfnCmdBindSamplerHeapEXT,
    pub cmd_bind_resource_heap: PfnCmdBindResourceHeapEXT,
    pub cmd_push_data: PfnCmdPushDataEXT,
}

impl DescriptorHeapFn {
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Result<Self, String> {
        let get = |name: &CStr| -> Result<unsafe extern "system" fn(), String> {
            unsafe { instance.get_device_proc_addr(device, name.as_ptr()) }
                .ok_or_else(|| format!("missing Vulkan proc {}", name.to_string_lossy()))
        };
        unsafe {
            Ok(Self {
                write_sampler_descriptors: std::mem::transmute(get(
                    c"vkWriteSamplerDescriptorsEXT",
                )?),
                write_resource_descriptors: std::mem::transmute(get(
                    c"vkWriteResourceDescriptorsEXT",
                )?),
                cmd_bind_sampler_heap: std::mem::transmute(get(c"vkCmdBindSamplerHeapEXT")?),
                cmd_bind_resource_heap: std::mem::transmute(get(c"vkCmdBindResourceHeapEXT")?),
                cmd_push_data: std::mem::transmute(get(c"vkCmdPushDataEXT")?),
            })
        }
    }
}
