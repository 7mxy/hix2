//! Zero-SDK runtime Vulkan `DeviceHAL` backend (`vulkan-1.dll` / `libvulkan.so.1`).
//!
//! Loads the system Vulkan loader dynamically at runtime with zero compile-time
//! Vulkan SDK or ROCm dependency. Targets `hix2-kir` SPIR-V compute shaders
//! (`OpSDotKHR` / `VK_KHR_shader_integer_dot_product`, forced Wave32 via
//! `VK_KHR_subgroup_size_control`, 64-bit GPU VAs via
//! `VK_KHR_buffer_device_address`, optional `VK_KHR_cooperative_matrix`,
//! disk-persisted `VkPipelineCache`, batched per-layer `VkCommandBuffer`, and
//! dedicated `VK_QUEUE_TRANSFER_BIT` + `VK_KHR_timeline_semaphore` async DMA).

const std = @import("std");
const builtin = @import("builtin");
const hal = @import("hal.zig");
const util = @import("util").common;

const vk_callconv: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .winapi else .c;

// ---------------------------------------------------------------------------
// Vulkan 1.2 / 1.3 / KHR ABI definitions (zero compile-time SDK dependency).
// Verified against Khronos vulkan_core.h 1.4.363 (64-bit LP64 / LLP64).
// ---------------------------------------------------------------------------

pub const VkBool32 = u32;
pub const VkFlags = u32;
pub const VkDeviceSize = u64;
pub const VkDeviceAddress = u64;
pub const VkResult = i32;
pub const VkStructureType = u32;
pub const VkPhysicalDeviceType = u32;
pub const VkShaderStageFlags = VkFlags;
pub const VkQueueFlags = VkFlags;
pub const VkMemoryPropertyFlags = VkFlags;
pub const VkMemoryHeapFlags = VkFlags;
pub const VkBufferUsageFlags = VkFlags;
pub const VkBufferCreateFlags = VkFlags;
pub const VkMemoryAllocateFlags = VkFlags;
pub const VkMemoryMapFlags = VkFlags;
pub const VkInstanceCreateFlags = VkFlags;
pub const VkDeviceCreateFlags = VkFlags;
pub const VkDeviceQueueCreateFlags = VkFlags;
pub const VkShaderModuleCreateFlags = VkFlags;
pub const VkPipelineCacheCreateFlags = VkFlags;
pub const VkPipelineShaderStageCreateFlags = VkFlags;
pub const VkPipelineLayoutCreateFlags = VkFlags;
pub const VkPipelineCreateFlags = VkFlags;
pub const VkCommandPoolCreateFlags = VkFlags;
pub const VkCommandBufferUsageFlags = VkFlags;
pub const VkCommandBufferResetFlags = VkFlags;
pub const VkSemaphoreCreateFlags = VkFlags;
pub const VkSemaphoreWaitFlags = VkFlags;
pub const VkAccessFlags = VkFlags;
pub const VkPipelineStageFlags = VkFlags;
pub const VkDependencyFlags = VkFlags;
pub const VkSharingMode = u32;
pub const VkCommandBufferLevel = u32;
pub const VkPipelineBindPoint = u32;
pub const VkSemaphoreType = u32;

// Dispatchable handles (pointer-sized).
pub const VkInstance = ?*anyopaque;
pub const VkPhysicalDevice = ?*anyopaque;
pub const VkDevice = ?*anyopaque;
pub const VkQueue = ?*anyopaque;
pub const VkCommandBuffer = ?*anyopaque;

// Non-dispatchable handles (always 64-bit in Vulkan ABI).
pub const VkBuffer = u64;
pub const VkDeviceMemory = u64;
pub const VkShaderModule = u64;
pub const VkPipeline = u64;
pub const VkPipelineLayout = u64;
pub const VkPipelineCache = u64;
pub const VkDescriptorSetLayout = u64;
pub const VkCommandPool = u64;
pub const VkSemaphore = u64;
pub const VkFence = u64;
pub const VkAllocationCallbacks = anyopaque;
pub const VkSpecializationInfo = anyopaque;
pub const VkCommandBufferInheritanceInfo = anyopaque;
pub const VkBufferMemoryBarrier = anyopaque;
pub const VkImageMemoryBarrier = anyopaque;

pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_WHOLE_SIZE: VkDeviceSize = std.math.maxInt(u64);

pub const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const VK_UUID_SIZE: usize = 16;
pub const VK_MAX_MEMORY_TYPES: usize = 32;
pub const VK_MAX_MEMORY_HEAPS: usize = 16;
pub const VK_MAX_EXTENSION_NAME_SIZE: usize = 256;

pub const VK_SUCCESS: VkResult = 0;
pub const VK_NOT_READY: VkResult = 1;
pub const VK_TIMEOUT: VkResult = 2;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
pub const VK_ERROR_INITIALIZATION_FAILED: VkResult = -3;
pub const VK_ERROR_DEVICE_LOST: VkResult = -4;
pub const VK_ERROR_MEMORY_MAP_FAILED: VkResult = -5;
pub const VK_ERROR_EXTENSION_NOT_PRESENT: VkResult = -7;
pub const VK_ERROR_FEATURE_NOT_PRESENT: VkResult = -8;
pub const VK_ERROR_INCOMPATIBLE_DRIVER: VkResult = -9;
pub const VK_ERROR_TOO_MANY_OBJECTS: VkResult = -10;

pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: VkPhysicalDeviceType = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: VkPhysicalDeviceType = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: VkPhysicalDeviceType = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: VkPhysicalDeviceType = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: VkPhysicalDeviceType = 4;

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: VkStructureType = 9;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: VkStructureType = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: VkStructureType = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: VkStructureType = 17;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: VkStructureType = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: VkStructureType = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: VkStructureType = 30;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: VkStructureType = 46;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: VkStructureType = 49;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: VkStructureType = 51;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: VkStructureType = 53;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: VkStructureType = 1000059000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: VkStructureType = 1000059001;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: VkStructureType = 1000060000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: VkStructureType = 1000082000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: VkStructureType = 1000094000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: VkStructureType = 1000207000;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: VkStructureType = 1000207002;
pub const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1000207003;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: VkStructureType = 1000207004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO: VkStructureType = 1000207005;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: VkStructureType = 1000225000;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: VkStructureType = 1000225001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: VkStructureType = 1000225002;
pub const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: VkStructureType = 1000244001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: VkStructureType = 1000257000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: VkStructureType = 1000280000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: VkStructureType = 1000506000;

pub const VK_QUEUE_GRAPHICS_BIT: VkQueueFlags = 0x0000_0001;
pub const VK_QUEUE_COMPUTE_BIT: VkQueueFlags = 0x0000_0002;
pub const VK_QUEUE_TRANSFER_BIT: VkQueueFlags = 0x0000_0004;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkMemoryPropertyFlags = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkMemoryPropertyFlags = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkMemoryPropertyFlags = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkMemoryPropertyFlags = 0x0000_0008;
pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkMemoryHeapFlags = 0x0000_0001;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkBufferUsageFlags = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkBufferUsageFlags = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkBufferUsageFlags = 0x0000_0020;
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkBufferUsageFlags = 0x0002_0000;

pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkMemoryAllocateFlags = 0x0000_0002;
pub const VK_SHARING_MODE_EXCLUSIVE: VkSharingMode = 0;
pub const VK_SHARING_MODE_CONCURRENT: VkSharingMode = 1;
pub const VK_SHADER_STAGE_COMPUTE_BIT: VkShaderStageFlags = 0x0000_0020;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: VkPipelineBindPoint = 1;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkCommandPoolCreateFlags = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: VkCommandBufferLevel = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkCommandBufferUsageFlags = 0x0000_0001;
pub const VK_SEMAPHORE_TYPE_TIMELINE: VkSemaphoreType = 1;
pub const VK_PIPELINE_CACHE_HEADER_VERSION_ONE: u32 = 1;
pub const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: VkInstanceCreateFlags = 0x0000_0001;

pub const VK_ACCESS_SHADER_READ_BIT: VkAccessFlags = 0x0000_0020;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkAccessFlags = 0x0000_0040;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkAccessFlags = 0x0000_0800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkAccessFlags = 0x0000_1000;
pub const VK_ACCESS_MEMORY_READ_BIT: VkAccessFlags = 0x0000_8000;
pub const VK_ACCESS_MEMORY_WRITE_BIT: VkAccessFlags = 0x0001_0000;

pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkPipelineStageFlags = 0x0000_0001;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkPipelineStageFlags = 0x0000_0800;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkPipelineStageFlags = 0x0000_1000;
pub const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkPipelineStageFlags = 0x0000_2000;
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkPipelineStageFlags = 0x0001_0000;

pub const VK_EXT_BUFFER_DEVICE_ADDRESS: [:0]const u8 = "VK_KHR_buffer_device_address";
pub const VK_EXT_SUBGROUP_SIZE_CONTROL: [:0]const u8 = "VK_EXT_subgroup_size_control";
pub const VK_EXT_SHADER_FLOAT16_INT8: [:0]const u8 = "VK_KHR_shader_float16_int8";
pub const VK_EXT_SHADER_INTEGER_DOT_PRODUCT: [:0]const u8 = "VK_KHR_shader_integer_dot_product";
pub const VK_EXT_COOPERATIVE_MATRIX: [:0]const u8 = "VK_KHR_cooperative_matrix";
pub const VK_EXT_TIMELINE_SEMAPHORE: [:0]const u8 = "VK_KHR_timeline_semaphore";
pub const VK_EXT_MAINTENANCE_4: [:0]const u8 = "VK_KHR_maintenance4";
pub const VK_EXT_PORTABILITY_ENUMERATION: [:0]const u8 = "VK_KHR_portability_enumeration";
pub const VK_EXT_PORTABILITY_SUBSET: [:0]const u8 = "VK_KHR_portability_subset";

pub fn vkMakeApiVersion(variant: u32, major: u32, minor: u32, patch: u32) u32 {
    return (variant << 29) | (major << 22) | (minor << 12) | patch;
}

pub fn vkVersionMajor(version: u32) u32 {
    return (version >> 22) & 0x7f;
}

pub fn vkVersionMinor(version: u32) u32 {
    return (version >> 12) & 0x3ff;
}

pub const VK_API_VERSION_1_2: u32 = vkMakeApiVersion(0, 1, 2, 0);
pub const VK_API_VERSION_1_3: u32 = vkMakeApiVersion(0, 1, 3, 0);

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const FORCED_SUBGROUP_SIZE: u32 = 32;
pub const DEFAULT_PUSH_CONSTANT_BYTES: u32 = 128;
/// Minimum `maxPushConstantsSize` required to carry the largest `hix2` kernel
/// ABI argument structs (e.g. `Hix2Qwen4QsaPrepArgs` = 152 B,
/// `Hix2Qwen4GdnRecNormGateFwhtBankedArgs` = 224 B) directly in push constants.
pub const MIN_REQUIRED_PUSH_CONSTANT_BYTES: u32 = 256;
/// Minimum compute workgroup invocations (and X dimension) required to run
/// fixed 256-thread `hix2-kir` SPIR-V compute kernels (e.g. Qwen4 V5 quantizer).
pub const MIN_REQUIRED_WORKGROUP_INVOCATIONS: u32 = 256;

/// Wire layout matching `abi.Hix2BlitDesc` (32 bytes) without requiring `@cImport`.
pub const BlitDesc = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
    flags: u64,
};

pub fn isPushConstantSizeSupported(max_push_constants_size: u32) bool {
    return max_push_constants_size >= MIN_REQUIRED_PUSH_CONSTANT_BYTES;
}

pub fn isWorkgroupSizeSupported(max_invocations: u32, max_size: [3]u32) bool {
    return max_invocations >= MIN_REQUIRED_WORKGROUP_INVOCATIONS and max_size[0] >= MIN_REQUIRED_WORKGROUP_INVOCATIONS;
}

pub fn isWave32Supported(force_wave32: bool, min_subgroup_size: u32, max_subgroup_size: u32) bool {
    if (force_wave32) return true;
    return min_subgroup_size == FORCED_SUBGROUP_SIZE and max_subgroup_size == FORCED_SUBGROUP_SIZE;
}

pub fn packBlitDescsToSegs(descs: []const BlitDesc, out_segs: []hal.SdmaCopySeg) hal.Error!usize {
    if (out_segs.len < descs.len) return error.OutOfMemory;
    var n: usize = 0;
    for (descs) |d| {
        if (d.nbytes == 0) continue;
        if (d.nbytes > std.math.maxInt(usize)) return error.InvalidGpu;
        out_segs[n] = .{
            .dst_va = d.dst_va,
            .src_va = d.src_va,
            .nbytes = @intCast(d.nbytes),
        };
        n += 1;
    }
    return n;
}

pub fn recordQueueXferWait(prev_val: u64, new_val: u64) u64 {
    return @max(prev_val, new_val);
}

pub fn negotiatedApiVersion(instance_api_version: u32, device_api_version: u32) u32 {
    return @min(instance_api_version, device_api_version);
}

pub fn effectiveHostWaitNeeded(target: u64, host_val: i64) bool {
    return target == 0 and host_val != 0;
}

fn loadHostSignalVal(sig: *const hal.Signal) ?i64 {
    const hp = sig.host_ptr orelse return null;
    const ptr: *const i64 = @ptrCast(@alignCast(@volatileCast(hp)));
    return @atomicLoad(i64, ptr, .acquire);
}

fn waitHostSignalZero(hp: *volatile i64, timeout_ns: u64) hal.Error!void {
    const deadline = util.nowNs() +| timeout_ns;
    var spins: u32 = 0;
    while (@atomicLoad(i64, @as(*const i64, @volatileCast(hp)), .acquire) != 0) {
        if (util.nowNs() >= deadline) return error.Timeout;
        if (spins < 1024) {
            std.atomic.spinLoopHint();
            spins += 1;
        } else {
            util.nanosleepNs(50_000);
        }
    }
}

pub const VkApplicationInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = VK_API_VERSION_1_3,
};

pub const VkInstanceCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkInstanceCreateFlags = 0,
    pApplicationInfo: ?*const VkApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

pub const VkDeviceQueueCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkDeviceQueueCreateFlags = 0,
    queueFamilyIndex: u32 = 0,
    queueCount: u32 = 0,
    pQueuePriorities: ?[*]const f32 = null,
};

pub const VkPhysicalDeviceFeatures = extern struct {
    robustBufferAccess: VkBool32 = 0,
    fullDrawIndexUint32: VkBool32 = 0,
    imageCubeArray: VkBool32 = 0,
    independentBlend: VkBool32 = 0,
    geometryShader: VkBool32 = 0,
    tessellationShader: VkBool32 = 0,
    sampleRateShading: VkBool32 = 0,
    dualSrcBlend: VkBool32 = 0,
    logicOp: VkBool32 = 0,
    multiDrawIndirect: VkBool32 = 0,
    drawIndirectFirstInstance: VkBool32 = 0,
    depthClamp: VkBool32 = 0,
    depthBiasClamp: VkBool32 = 0,
    fillModeNonSolid: VkBool32 = 0,
    depthBounds: VkBool32 = 0,
    wideLines: VkBool32 = 0,
    largePoints: VkBool32 = 0,
    alphaToOne: VkBool32 = 0,
    multiViewport: VkBool32 = 0,
    samplerAnisotropy: VkBool32 = 0,
    textureCompressionETC2: VkBool32 = 0,
    textureCompressionASTC_LDR: VkBool32 = 0,
    textureCompressionBC: VkBool32 = 0,
    occlusionQueryPrecise: VkBool32 = 0,
    pipelineStatisticsQuery: VkBool32 = 0,
    vertexPipelineStoresAndAtomics: VkBool32 = 0,
    fragmentStoresAndAtomics: VkBool32 = 0,
    shaderTessellationAndGeometryPointSize: VkBool32 = 0,
    shaderImageGatherExtended: VkBool32 = 0,
    shaderStorageImageExtendedFormats: VkBool32 = 0,
    shaderStorageImageMultisample: VkBool32 = 0,
    shaderStorageImageReadWithoutFormat: VkBool32 = 0,
    shaderStorageImageWriteWithoutFormat: VkBool32 = 0,
    shaderUniformBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderSampledImageArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageImageArrayDynamicIndexing: VkBool32 = 0,
    shaderClipDistance: VkBool32 = 0,
    shaderCullDistance: VkBool32 = 0,
    shaderFloat64: VkBool32 = 0,
    shaderInt64: VkBool32 = 0,
    shaderInt16: VkBool32 = 0,
    shaderResourceResidency: VkBool32 = 0,
    shaderResourceMinLod: VkBool32 = 0,
    sparseBinding: VkBool32 = 0,
    sparseResidencyBuffer: VkBool32 = 0,
    sparseResidencyImage2D: VkBool32 = 0,
    sparseResidencyImage3D: VkBool32 = 0,
    sparseResidency2Samples: VkBool32 = 0,
    sparseResidency4Samples: VkBool32 = 0,
    sparseResidency8Samples: VkBool32 = 0,
    sparseResidency16Samples: VkBool32 = 0,
    sparseResidencyAliased: VkBool32 = 0,
    variableMultisampleRate: VkBool32 = 0,
    inheritedQueries: VkBool32 = 0,
};

pub const VkDeviceCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkDeviceCreateFlags = 0,
    queueCreateInfoCount: u32 = 0,
    pQueueCreateInfos: ?[*]const VkDeviceQueueCreateInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const VkPhysicalDeviceFeatures = null,
};

pub const VkPhysicalDeviceLimits = extern struct {
    maxImageDimension1D: u32,
    maxImageDimension2D: u32,
    maxImageDimension3D: u32,
    maxImageDimensionCube: u32,
    maxImageArrayLayers: u32,
    maxTexelBufferElements: u32,
    maxUniformBufferRange: u32,
    maxStorageBufferRange: u32,
    maxPushConstantsSize: u32,
    maxMemoryAllocationCount: u32,
    maxSamplerAllocationCount: u32,
    bufferImageGranularity: VkDeviceSize,
    sparseAddressSpaceSize: VkDeviceSize,
    maxBoundDescriptorSets: u32,
    maxPerStageDescriptorSamplers: u32,
    maxPerStageDescriptorUniformBuffers: u32,
    maxPerStageDescriptorStorageBuffers: u32,
    maxPerStageDescriptorSampledImages: u32,
    maxPerStageDescriptorStorageImages: u32,
    maxPerStageDescriptorInputAttachments: u32,
    maxPerStageResources: u32,
    maxDescriptorSetSamplers: u32,
    maxDescriptorSetUniformBuffers: u32,
    maxDescriptorSetUniformBuffersDynamic: u32,
    maxDescriptorSetStorageBuffers: u32,
    maxDescriptorSetStorageBuffersDynamic: u32,
    maxDescriptorSetSampledImages: u32,
    maxDescriptorSetStorageImages: u32,
    maxDescriptorSetInputAttachments: u32,
    maxVertexInputAttributes: u32,
    maxVertexInputBindings: u32,
    maxVertexInputAttributeOffset: u32,
    maxVertexInputBindingStride: u32,
    maxVertexOutputComponents: u32,
    maxTessellationGenerationLevel: u32,
    maxTessellationPatchSize: u32,
    maxTessellationControlPerVertexInputComponents: u32,
    maxTessellationControlPerVertexOutputComponents: u32,
    maxTessellationControlPerPatchOutputComponents: u32,
    maxTessellationControlTotalOutputComponents: u32,
    maxTessellationEvaluationInputComponents: u32,
    maxTessellationEvaluationOutputComponents: u32,
    maxGeometryShaderInvocations: u32,
    maxGeometryInputComponents: u32,
    maxGeometryOutputComponents: u32,
    maxGeometryOutputVertices: u32,
    maxGeometryTotalOutputComponents: u32,
    maxFragmentInputComponents: u32,
    maxFragmentOutputAttachments: u32,
    maxFragmentDualSrcAttachments: u32,
    maxFragmentCombinedOutputResources: u32,
    maxComputeSharedMemorySize: u32,
    maxComputeWorkGroupCount: [3]u32,
    maxComputeWorkGroupInvocations: u32,
    maxComputeWorkGroupSize: [3]u32,
    subPixelPrecisionBits: u32,
    subTexelPrecisionBits: u32,
    mipmapPrecisionBits: u32,
    maxDrawIndexedIndexValue: u32,
    maxDrawIndirectCount: u32,
    maxSamplerLodBias: f32,
    maxSamplerAnisotropy: f32,
    maxViewports: u32,
    maxViewportDimensions: [2]u32,
    viewportBoundsRange: [2]f32,
    viewportSubPixelBits: u32,
    minMemoryMapAlignment: usize,
    minTexelBufferOffsetAlignment: VkDeviceSize,
    minUniformBufferOffsetAlignment: VkDeviceSize,
    minStorageBufferOffsetAlignment: VkDeviceSize,
    minTexelOffset: i32,
    maxTexelOffset: u32,
    minTexelGatherOffset: i32,
    maxTexelGatherOffset: u32,
    minInterpolationOffset: f32,
    maxInterpolationOffset: f32,
    subPixelInterpolationOffsetBits: u32,
    maxFramebufferWidth: u32,
    maxFramebufferHeight: u32,
    maxFramebufferLayers: u32,
    framebufferColorSampleCounts: VkFlags,
    framebufferDepthSampleCounts: VkFlags,
    framebufferStencilSampleCounts: VkFlags,
    framebufferNoAttachmentsSampleCounts: VkFlags,
    maxColorAttachments: u32,
    sampledImageColorSampleCounts: VkFlags,
    sampledImageIntegerSampleCounts: VkFlags,
    sampledImageDepthSampleCounts: VkFlags,
    sampledImageStencilSampleCounts: VkFlags,
    storageImageSampleCounts: VkFlags,
    maxSampleMaskWords: u32,
    timestampComputeAndGraphics: VkBool32,
    timestampPeriod: f32,
    maxClipDistances: u32,
    maxCullDistances: u32,
    maxCombinedClipAndCullDistances: u32,
    discreteQueuePriorities: u32,
    pointSizeRange: [2]f32,
    lineWidthRange: [2]f32,
    pointSizeGranularity: f32,
    lineWidthGranularity: f32,
    strictLines: VkBool32,
    standardSampleLocations: VkBool32,
    optimalBufferCopyOffsetAlignment: VkDeviceSize,
    optimalBufferCopyRowPitchAlignment: VkDeviceSize,
    nonCoherentAtomSize: VkDeviceSize,
};

pub const VkPhysicalDeviceSparseProperties = extern struct {
    residencyStandard2DBlockShape: VkBool32,
    residencyStandard2DMultisampleBlockShape: VkBool32,
    residencyStandard3DBlockShape: VkBool32,
    residencyAlignedMipSize: VkBool32,
    residencyNonResidentStrict: VkBool32,
};

pub const VkPhysicalDeviceProperties = extern struct {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: VkPhysicalDeviceType,
    deviceName: [VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
    pipelineCacheUUID: [VK_UUID_SIZE]u8,
    limits: VkPhysicalDeviceLimits,
    sparseProperties: VkPhysicalDeviceSparseProperties,
};

pub const VkPhysicalDeviceProperties2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    pNext: ?*anyopaque = null,
    properties: VkPhysicalDeviceProperties = std.mem.zeroes(VkPhysicalDeviceProperties),
};

pub const VkPhysicalDeviceFeatures2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    pNext: ?*anyopaque = null,
    features: VkPhysicalDeviceFeatures = .{},
};

pub const VkPhysicalDeviceSubgroupProperties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    pNext: ?*anyopaque = null,
    subgroupSize: u32 = 0,
    supportedStages: VkShaderStageFlags = 0,
    supportedOperations: VkFlags = 0,
    quadOperationsInAllStages: VkBool32 = 0,
};

pub const VkPhysicalDeviceSubgroupSizeControlProperties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    pNext: ?*anyopaque = null,
    minSubgroupSize: u32 = 0,
    maxSubgroupSize: u32 = 0,
    maxComputeWorkgroupSubgroups: u32 = 0,
    requiredSubgroupSizeStages: VkShaderStageFlags = 0,
};

pub const VkPhysicalDeviceVulkan11Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    pNext: ?*anyopaque = null,
    storageBuffer16BitAccess: VkBool32 = 0,
    uniformAndStorageBuffer16BitAccess: VkBool32 = 0,
    storagePushConstant16: VkBool32 = 0,
    storageInputOutput16: VkBool32 = 0,
    multiview: VkBool32 = 0,
    multiviewGeometryShader: VkBool32 = 0,
    multiviewTessellationShader: VkBool32 = 0,
    variablePointersStorageBuffer: VkBool32 = 0,
    variablePointers: VkBool32 = 0,
    protectedMemory: VkBool32 = 0,
    samplerYcbcrConversion: VkBool32 = 0,
    shaderDrawParameters: VkBool32 = 0,
};

pub const VkPhysicalDeviceSubgroupSizeControlFeatures = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
    pNext: ?*anyopaque = null,
    subgroupSizeControl: VkBool32 = 0,
    computeFullSubgroups: VkBool32 = 0,
};

pub const VkPhysicalDeviceBufferDeviceAddressFeatures = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
    pNext: ?*anyopaque = null,
    bufferDeviceAddress: VkBool32 = 0,
    bufferDeviceAddressCaptureReplay: VkBool32 = 0,
    bufferDeviceAddressMultiDevice: VkBool32 = 0,
};

pub const VkPhysicalDeviceShaderFloat16Int8Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
    pNext: ?*anyopaque = null,
    shaderFloat16: VkBool32 = 0,
    shaderInt8: VkBool32 = 0,
};

pub const VkPhysicalDeviceTimelineSemaphoreFeatures = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
    pNext: ?*anyopaque = null,
    timelineSemaphore: VkBool32 = 0,
};

pub const VkPhysicalDeviceShaderIntegerDotProductFeatures = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    pNext: ?*anyopaque = null,
    shaderIntegerDotProduct: VkBool32 = 0,
};

pub const VkPhysicalDeviceCooperativeMatrixFeaturesKHR = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    pNext: ?*anyopaque = null,
    cooperativeMatrix: VkBool32 = 0,
    cooperativeMatrixRobustBufferAccess: VkBool32 = 0,
};

pub const VkPhysicalDeviceVulkan12Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    pNext: ?*anyopaque = null,
    samplerMirrorClampToEdge: VkBool32 = 0,
    drawIndirectCount: VkBool32 = 0,
    storageBuffer8BitAccess: VkBool32 = 0,
    uniformAndStorageBuffer8BitAccess: VkBool32 = 0,
    storagePushConstant8: VkBool32 = 0,
    shaderBufferInt64Atomics: VkBool32 = 0,
    shaderSharedInt64Atomics: VkBool32 = 0,
    shaderFloat16: VkBool32 = 0,
    shaderInt8: VkBool32 = 0,
    descriptorIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderSampledImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayNonUniformIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    descriptorBindingUniformBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingSampledImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUpdateUnusedWhilePending: VkBool32 = 0,
    descriptorBindingPartiallyBound: VkBool32 = 0,
    descriptorBindingVariableDescriptorCount: VkBool32 = 0,
    runtimeDescriptorArray: VkBool32 = 0,
    samplerFilterMinmax: VkBool32 = 0,
    scalarBlockLayout: VkBool32 = 0,
    imagelessFramebuffer: VkBool32 = 0,
    uniformBufferStandardLayout: VkBool32 = 0,
    shaderSubgroupExtendedTypes: VkBool32 = 0,
    separateDepthStencilLayouts: VkBool32 = 0,
    hostQueryReset: VkBool32 = 0,
    timelineSemaphore: VkBool32 = 0,
    bufferDeviceAddress: VkBool32 = 0,
    bufferDeviceAddressCaptureReplay: VkBool32 = 0,
    bufferDeviceAddressMultiDevice: VkBool32 = 0,
    vulkanMemoryModel: VkBool32 = 0,
    vulkanMemoryModelDeviceScope: VkBool32 = 0,
    vulkanMemoryModelAvailabilityVisibilityChains: VkBool32 = 0,
    shaderOutputViewportIndex: VkBool32 = 0,
    shaderOutputLayer: VkBool32 = 0,
    subgroupBroadcastDynamicId: VkBool32 = 0,
};

pub const VkPhysicalDeviceVulkan13Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    pNext: ?*anyopaque = null,
    robustImageAccess: VkBool32 = 0,
    inlineUniformBlock: VkBool32 = 0,
    descriptorBindingInlineUniformBlockUpdateAfterBind: VkBool32 = 0,
    pipelineCreationCacheControl: VkBool32 = 0,
    privateData: VkBool32 = 0,
    shaderDemoteToHelperInvocation: VkBool32 = 0,
    shaderTerminateInvocation: VkBool32 = 0,
    subgroupSizeControl: VkBool32 = 0,
    computeFullSubgroups: VkBool32 = 0,
    synchronization2: VkBool32 = 0,
    textureCompressionASTC_HDR: VkBool32 = 0,
    shaderZeroInitializeWorkgroupMemory: VkBool32 = 0,
    dynamicRendering: VkBool32 = 0,
    shaderIntegerDotProduct: VkBool32 = 0,
    maintenance4: VkBool32 = 0,
};

pub const VkMemoryType = extern struct {
    propertyFlags: VkMemoryPropertyFlags,
    heapIndex: u32,
};

pub const VkMemoryHeap = extern struct {
    size: VkDeviceSize,
    flags: VkMemoryHeapFlags,
};

pub const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32,
    memoryTypes: [VK_MAX_MEMORY_TYPES]VkMemoryType,
    memoryHeapCount: u32,
    memoryHeaps: [VK_MAX_MEMORY_HEAPS]VkMemoryHeap,
};

pub const VkExtent3D = extern struct {
    width: u32,
    height: u32,
    depth: u32,
};

pub const VkQueueFamilyProperties = extern struct {
    queueFlags: VkQueueFlags,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: VkExtent3D,
};

pub const VkExtensionProperties = extern struct {
    extensionName: [VK_MAX_EXTENSION_NAME_SIZE]u8,
    specVersion: u32,
};

pub const VkMemoryRequirements = extern struct {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memoryTypeBits: u32,
};

pub const VkBufferCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkBufferCreateFlags = 0,
    size: VkDeviceSize = 0,
    usage: VkBufferUsageFlags = 0,
    sharingMode: VkSharingMode = VK_SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
};

pub const VkMemoryAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: VkDeviceSize = 0,
    memoryTypeIndex: u32 = 0,
};

pub const VkMemoryAllocateFlagsInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkMemoryAllocateFlags = 0,
    deviceMask: u32 = 0,
};

pub const VkBufferDeviceAddressInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
    pNext: ?*const anyopaque = null,
    buffer: VkBuffer = VK_NULL_HANDLE,
};

pub const VkShaderModuleCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkShaderModuleCreateFlags = 0,
    codeSize: usize = 0,
    pCode: [*]const u32,
};

pub const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    requiredSubgroupSize: u32 = FORCED_SUBGROUP_SIZE,
};

pub const VkPipelineShaderStageCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkPipelineShaderStageCreateFlags = 0,
    stage: VkShaderStageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    module: VkShaderModule = VK_NULL_HANDLE,
    pName: [*:0]const u8 = "main",
    pSpecializationInfo: ?*const VkSpecializationInfo = null,
};

pub const VkPushConstantRange = extern struct {
    stageFlags: VkShaderStageFlags,
    offset: u32,
    size: u32,
};

pub const VkPipelineLayoutCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkPipelineLayoutCreateFlags = 0,
    setLayoutCount: u32 = 0,
    pSetLayouts: ?[*]const VkDescriptorSetLayout = null,
    pushConstantRangeCount: u32 = 0,
    pPushConstantRanges: ?[*]const VkPushConstantRange = null,
};

pub const VkComputePipelineCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkPipelineCreateFlags = 0,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout = VK_NULL_HANDLE,
    basePipelineHandle: VkPipeline = VK_NULL_HANDLE,
    basePipelineIndex: i32 = -1,
};

pub const VkPipelineCacheCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkPipelineCacheCreateFlags = 0,
    initialDataSize: usize = 0,
    pInitialData: ?*const anyopaque = null,
};

pub const VkPipelineCacheHeaderVersionOne = extern struct {
    headerSize: u32,
    headerVersion: u32,
    vendorID: u32,
    deviceID: u32,
    pipelineCacheUUID: [VK_UUID_SIZE]u8,
};

pub const VkCommandPoolCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkCommandPoolCreateFlags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    queueFamilyIndex: u32 = 0,
};

pub const VkCommandBufferAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: VkCommandPool = VK_NULL_HANDLE,
    level: VkCommandBufferLevel = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    commandBufferCount: u32 = 1,
};

pub const VkCommandBufferBeginInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkCommandBufferUsageFlags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    pInheritanceInfo: ?*const VkCommandBufferInheritanceInfo = null,
};

pub const VkBufferCopy = extern struct {
    srcOffset: VkDeviceSize,
    dstOffset: VkDeviceSize,
    size: VkDeviceSize,
};

pub const VkMemoryBarrier = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: VkAccessFlags = 0,
    dstAccessMask: VkAccessFlags = 0,
};

pub const VkSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?[*]const VkSemaphore = null,
    pWaitDstStageMask: ?[*]const VkPipelineStageFlags = null,
    commandBufferCount: u32 = 0,
    pCommandBuffers: ?[*]const VkCommandBuffer = null,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?[*]const VkSemaphore = null,
};

pub const VkSemaphoreCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkSemaphoreCreateFlags = 0,
};

pub const VkSemaphoreTypeCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    semaphoreType: VkSemaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    initialValue: u64 = 0,
};

pub const VkTimelineSemaphoreSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreValueCount: u32 = 0,
    pWaitSemaphoreValues: ?[*]const u64 = null,
    signalSemaphoreValueCount: u32 = 0,
    pSignalSemaphoreValues: ?[*]const u64 = null,
};

pub const VkSemaphoreWaitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkSemaphoreWaitFlags = 0,
    semaphoreCount: u32 = 0,
    pSemaphores: ?[*]const VkSemaphore = null,
    pValues: ?[*]const u64 = null,
};

pub const VkSemaphoreSignalInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
    pNext: ?*const anyopaque = null,
    semaphore: VkSemaphore = VK_NULL_HANDLE,
    value: u64 = 0,
};

// ---------------------------------------------------------------------------
// Function pointer types
// ---------------------------------------------------------------------------

const FnVoid = *const fn () callconv(vk_callconv) void;
const FnVkGetInstanceProcAddr = *const fn (instance: VkInstance, pName: [*:0]const u8) callconv(vk_callconv) ?FnVoid;
const FnVkGetDeviceProcAddr = *const fn (device: VkDevice, pName: [*:0]const u8) callconv(vk_callconv) ?FnVoid;
const FnVkCreateInstance = *const fn (pCreateInfo: *const VkInstanceCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pInstance: *VkInstance) callconv(vk_callconv) VkResult;
const FnVkDestroyInstance = *const fn (instance: VkInstance, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkEnumeratePhysicalDevices = *const fn (instance: VkInstance, pCount: *u32, pDevices: ?[*]VkPhysicalDevice) callconv(vk_callconv) VkResult;
const FnVkGetPhysicalDeviceProperties = *const fn (phys: VkPhysicalDevice, pProps: *VkPhysicalDeviceProperties) callconv(vk_callconv) void;
const FnVkGetPhysicalDeviceProperties2 = *const fn (phys: VkPhysicalDevice, pProps: *VkPhysicalDeviceProperties2) callconv(vk_callconv) void;
const FnVkGetPhysicalDeviceFeatures2 = *const fn (phys: VkPhysicalDevice, pFeatures: *VkPhysicalDeviceFeatures2) callconv(vk_callconv) void;
const FnVkGetPhysicalDeviceMemoryProperties = *const fn (phys: VkPhysicalDevice, pMemProps: *VkPhysicalDeviceMemoryProperties) callconv(vk_callconv) void;
const FnVkGetPhysicalDeviceQueueFamilyProperties = *const fn (phys: VkPhysicalDevice, pCount: *u32, pProps: ?[*]VkQueueFamilyProperties) callconv(vk_callconv) void;
const FnVkEnumerateDeviceExtensionProperties = *const fn (phys: VkPhysicalDevice, pLayerName: ?[*:0]const u8, pCount: *u32, pProps: ?[*]VkExtensionProperties) callconv(vk_callconv) VkResult;
const FnVkCreateDevice = *const fn (phys: VkPhysicalDevice, pCreateInfo: *const VkDeviceCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pDevice: *VkDevice) callconv(vk_callconv) VkResult;
const FnVkDestroyDevice = *const fn (device: VkDevice, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkGetDeviceQueue = *const fn (device: VkDevice, queueFamilyIndex: u32, queueIndex: u32, pQueue: *VkQueue) callconv(vk_callconv) void;
const FnVkDeviceWaitIdle = *const fn (device: VkDevice) callconv(vk_callconv) VkResult;
const FnVkCreateBuffer = *const fn (device: VkDevice, pCreateInfo: *const VkBufferCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pBuffer: *VkBuffer) callconv(vk_callconv) VkResult;
const FnVkDestroyBuffer = *const fn (device: VkDevice, buffer: VkBuffer, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkGetBufferMemoryRequirements = *const fn (device: VkDevice, buffer: VkBuffer, pReqs: *VkMemoryRequirements) callconv(vk_callconv) void;
const FnVkAllocateMemory = *const fn (device: VkDevice, pInfo: *const VkMemoryAllocateInfo, pAllocator: ?*const VkAllocationCallbacks, pMemory: *VkDeviceMemory) callconv(vk_callconv) VkResult;
const FnVkFreeMemory = *const fn (device: VkDevice, memory: VkDeviceMemory, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkBindBufferMemory = *const fn (device: VkDevice, buffer: VkBuffer, memory: VkDeviceMemory, offset: VkDeviceSize) callconv(vk_callconv) VkResult;
const FnVkMapMemory = *const fn (device: VkDevice, memory: VkDeviceMemory, offset: VkDeviceSize, size: VkDeviceSize, flags: VkMemoryMapFlags, ppData: *?*anyopaque) callconv(vk_callconv) VkResult;
const FnVkUnmapMemory = *const fn (device: VkDevice, memory: VkDeviceMemory) callconv(vk_callconv) void;
const FnVkGetBufferDeviceAddress = *const fn (device: VkDevice, pInfo: *const VkBufferDeviceAddressInfo) callconv(vk_callconv) VkDeviceAddress;
const FnVkCreateShaderModule = *const fn (device: VkDevice, pInfo: *const VkShaderModuleCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pModule: *VkShaderModule) callconv(vk_callconv) VkResult;
const FnVkDestroyShaderModule = *const fn (device: VkDevice, module: VkShaderModule, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkCreatePipelineCache = *const fn (device: VkDevice, pInfo: *const VkPipelineCacheCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pCache: *VkPipelineCache) callconv(vk_callconv) VkResult;
const FnVkDestroyPipelineCache = *const fn (device: VkDevice, cache: VkPipelineCache, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkGetPipelineCacheData = *const fn (device: VkDevice, cache: VkPipelineCache, pDataSize: *usize, pData: ?*anyopaque) callconv(vk_callconv) VkResult;
const FnVkCreatePipelineLayout = *const fn (device: VkDevice, pInfo: *const VkPipelineLayoutCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pLayout: *VkPipelineLayout) callconv(vk_callconv) VkResult;
const FnVkDestroyPipelineLayout = *const fn (device: VkDevice, layout: VkPipelineLayout, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkCreateComputePipelines = *const fn (device: VkDevice, cache: VkPipelineCache, count: u32, pInfos: [*]const VkComputePipelineCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pPipelines: [*]VkPipeline) callconv(vk_callconv) VkResult;
const FnVkDestroyPipeline = *const fn (device: VkDevice, pipeline: VkPipeline, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkCreateCommandPool = *const fn (device: VkDevice, pInfo: *const VkCommandPoolCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pPool: *VkCommandPool) callconv(vk_callconv) VkResult;
const FnVkDestroyCommandPool = *const fn (device: VkDevice, pool: VkCommandPool, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkAllocateCommandBuffers = *const fn (device: VkDevice, pInfo: *const VkCommandBufferAllocateInfo, pCmds: [*]VkCommandBuffer) callconv(vk_callconv) VkResult;
const FnVkFreeCommandBuffers = *const fn (device: VkDevice, pool: VkCommandPool, count: u32, pCmds: [*]const VkCommandBuffer) callconv(vk_callconv) void;
const FnVkResetCommandBuffer = *const fn (cmd: VkCommandBuffer, flags: VkCommandBufferResetFlags) callconv(vk_callconv) VkResult;
const FnVkBeginCommandBuffer = *const fn (cmd: VkCommandBuffer, pInfo: *const VkCommandBufferBeginInfo) callconv(vk_callconv) VkResult;
const FnVkEndCommandBuffer = *const fn (cmd: VkCommandBuffer) callconv(vk_callconv) VkResult;
const FnVkCmdBindPipeline = *const fn (cmd: VkCommandBuffer, bindPoint: VkPipelineBindPoint, pipeline: VkPipeline) callconv(vk_callconv) void;
const FnVkCmdPushConstants = *const fn (cmd: VkCommandBuffer, layout: VkPipelineLayout, stageFlags: VkShaderStageFlags, offset: u32, size: u32, pValues: *const anyopaque) callconv(vk_callconv) void;
const FnVkCmdDispatch = *const fn (cmd: VkCommandBuffer, x: u32, y: u32, z: u32) callconv(vk_callconv) void;
const FnVkCmdCopyBuffer = *const fn (cmd: VkCommandBuffer, src: VkBuffer, dst: VkBuffer, regionCount: u32, pRegions: [*]const VkBufferCopy) callconv(vk_callconv) void;
const FnVkCmdPipelineBarrier = *const fn (cmd: VkCommandBuffer, srcStage: VkPipelineStageFlags, dstStage: VkPipelineStageFlags, depFlags: VkDependencyFlags, memCount: u32, pMem: ?[*]const VkMemoryBarrier, bufCount: u32, pBuf: ?*const VkBufferMemoryBarrier, imgCount: u32, pImg: ?*const VkImageMemoryBarrier) callconv(vk_callconv) void;
const FnVkQueueSubmit = *const fn (queue: VkQueue, submitCount: u32, pSubmits: [*]const VkSubmitInfo, fence: VkFence) callconv(vk_callconv) VkResult;
const FnVkQueueWaitIdle = *const fn (queue: VkQueue) callconv(vk_callconv) VkResult;
const FnVkCreateSemaphore = *const fn (device: VkDevice, pInfo: *const VkSemaphoreCreateInfo, pAllocator: ?*const VkAllocationCallbacks, pSem: *VkSemaphore) callconv(vk_callconv) VkResult;
const FnVkDestroySemaphore = *const fn (device: VkDevice, sem: VkSemaphore, pAllocator: ?*const VkAllocationCallbacks) callconv(vk_callconv) void;
const FnVkGetSemaphoreCounterValue = *const fn (device: VkDevice, sem: VkSemaphore, pValue: *u64) callconv(vk_callconv) VkResult;
const FnVkWaitSemaphores = *const fn (device: VkDevice, pWaitInfo: *const VkSemaphoreWaitInfo, timeout: u64) callconv(vk_callconv) VkResult;
const FnVkSignalSemaphore = *const fn (device: VkDevice, pSignalInfo: *const VkSemaphoreSignalInfo) callconv(vk_callconv) VkResult;

const InstanceApi = struct {
    get_instance_proc_addr: FnVkGetInstanceProcAddr,
    get_device_proc_addr: FnVkGetDeviceProcAddr,
    create_instance: FnVkCreateInstance,
    destroy_instance: FnVkDestroyInstance,
    enumerate_physical_devices: FnVkEnumeratePhysicalDevices,
    get_physical_device_properties: FnVkGetPhysicalDeviceProperties,
    get_physical_device_properties2: ?FnVkGetPhysicalDeviceProperties2,
    get_physical_device_features2: ?FnVkGetPhysicalDeviceFeatures2,
    get_physical_device_memory_properties: FnVkGetPhysicalDeviceMemoryProperties,
    get_physical_device_queue_family_properties: FnVkGetPhysicalDeviceQueueFamilyProperties,
    enumerate_device_extension_properties: FnVkEnumerateDeviceExtensionProperties,
    create_device: FnVkCreateDevice,
};

const DeviceApi = struct {
    destroy_device: FnVkDestroyDevice,
    get_device_queue: FnVkGetDeviceQueue,
    device_wait_idle: FnVkDeviceWaitIdle,
    create_buffer: FnVkCreateBuffer,
    destroy_buffer: FnVkDestroyBuffer,
    get_buffer_memory_requirements: FnVkGetBufferMemoryRequirements,
    allocate_memory: FnVkAllocateMemory,
    free_memory: FnVkFreeMemory,
    bind_buffer_memory: FnVkBindBufferMemory,
    map_memory: FnVkMapMemory,
    unmap_memory: FnVkUnmapMemory,
    get_buffer_device_address: FnVkGetBufferDeviceAddress,
    create_shader_module: FnVkCreateShaderModule,
    destroy_shader_module: FnVkDestroyShaderModule,
    create_pipeline_cache: FnVkCreatePipelineCache,
    destroy_pipeline_cache: FnVkDestroyPipelineCache,
    get_pipeline_cache_data: FnVkGetPipelineCacheData,
    create_pipeline_layout: FnVkCreatePipelineLayout,
    destroy_pipeline_layout: FnVkDestroyPipelineLayout,
    create_compute_pipelines: FnVkCreateComputePipelines,
    destroy_pipeline: FnVkDestroyPipeline,
    create_command_pool: FnVkCreateCommandPool,
    destroy_command_pool: FnVkDestroyCommandPool,
    allocate_command_buffers: FnVkAllocateCommandBuffers,
    free_command_buffers: FnVkFreeCommandBuffers,
    reset_command_buffer: FnVkResetCommandBuffer,
    begin_command_buffer: FnVkBeginCommandBuffer,
    end_command_buffer: FnVkEndCommandBuffer,
    cmd_bind_pipeline: FnVkCmdBindPipeline,
    cmd_push_constants: FnVkCmdPushConstants,
    cmd_dispatch: FnVkCmdDispatch,
    cmd_copy_buffer: FnVkCmdCopyBuffer,
    cmd_pipeline_barrier: FnVkCmdPipelineBarrier,
    queue_submit: FnVkQueueSubmit,
    queue_wait_idle: FnVkQueueWaitIdle,
    create_semaphore: FnVkCreateSemaphore,
    destroy_semaphore: FnVkDestroySemaphore,
    get_semaphore_counter_value: FnVkGetSemaphoreCounterValue,
    wait_semaphores: FnVkWaitSemaphores,
    signal_semaphore: FnVkSignalSemaphore,
};

// ---------------------------------------------------------------------------
// Capabilities & pure selection/validation helpers (unit-testable CPU-only)
// ---------------------------------------------------------------------------

pub const VulkanCaps = struct {
    api_version: u32 = 0,
    driver_version: u32 = 0,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    device_type: VkPhysicalDeviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER,
    device_name_buf: [VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]u8 = @splat(0),
    device_name_len: usize = 0,
    pipeline_cache_uuid: [VK_UUID_SIZE]u8 = @splat(0),
    max_push_constants_size: u32 = DEFAULT_PUSH_CONSTANT_BYTES,
    max_compute_shared_mem_size: u32 = 32 * 1024,
    max_compute_workgroup_invocations: u32 = 1024,
    max_compute_workgroup_size: [3]u32 = .{ 1024, 1024, 64 },
    timestamp_period: f32 = 1.0,
    min_subgroup_size: u32 = FORCED_SUBGROUP_SIZE,
    max_subgroup_size: u32 = FORCED_SUBGROUP_SIZE,
    required_subgroup_size_stages: VkShaderStageFlags = 0,
    has_buffer_device_address: bool = false,
    has_shader_int64: bool = false,
    has_float16: bool = false,
    has_storage_buffer_16bit_access: bool = false,
    has_storage_push_constant_16: bool = false,
    has_int8: bool = false,
    has_scalar_block_layout: bool = false,
    has_vulkan_memory_model: bool = false,
    has_vulkan_memory_model_device_scope: bool = false,
    has_timeline_semaphore: bool = false,
    has_subgroup_size_control: bool = false,
    has_compute_full_subgroups: bool = false,
    has_integer_dot_product: bool = false,
    has_cooperative_matrix: bool = false,
    has_maintenance4: bool = false,
    force_wave32: bool = false,
    compute_queue_family: u32 = 0,
    transfer_queue_family: u32 = 0,
    has_dedicated_transfer_queue: bool = false,
    vram_bytes: u64 = 0,

    pub fn deviceName(self: *const VulkanCaps) []const u8 {
        return self.device_name_buf[0..self.device_name_len];
    }
};

pub const QueueFamilies = struct {
    compute: u32,
    transfer: u32,
    dedicated_transfer: bool,
};

/// Select compute and transfer queue families from `props`.
/// Prefers a compute-only queue family when present, and a dedicated transfer-only
/// family (`TRANSFER` without `COMPUTE` or `GRAPHICS`) for async DMA.
pub fn selectQueueFamilies(props: []const VkQueueFamilyProperties) ?QueueFamilies {
    var compute_idx: ?u32 = null;
    var compute_only_idx: ?u32 = null;
    var dedicated_xfer_idx: ?u32 = null;

    for (props, 0..) |p, i| {
        if (p.queueCount == 0) continue;
        const idx: u32 = @intCast(i);
        const has_g = (p.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
        const has_c = (p.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        const has_t = (p.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0;

        if (has_c) {
            if (compute_idx == null) compute_idx = idx;
            if (!has_g and compute_only_idx == null) compute_only_idx = idx;
        }
        if (has_t and !has_c and !has_g and dedicated_xfer_idx == null) {
            dedicated_xfer_idx = idx;
        }
    }

    const comp = compute_only_idx orelse compute_idx orelse return null;
    if (dedicated_xfer_idx) |tx| {
        return .{ .compute = comp, .transfer = tx, .dedicated_transfer = true };
    }
    return .{ .compute = comp, .transfer = comp, .dedicated_transfer = false };
}

pub fn deviceTypeRank(device_type: VkPhysicalDeviceType) u8 {
    return switch (device_type) {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 4,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 3,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 2,
        VK_PHYSICAL_DEVICE_TYPE_CPU => 1,
        else => 0,
    };
}

pub fn resolveSubgroupRange(ctrl_min: u32, ctrl_max: u32, core_size: u32) struct { min: u32, max: u32 } {
    if (ctrl_min > 0 and ctrl_max >= ctrl_min) {
        return .{ .min = ctrl_min, .max = ctrl_max };
    }
    if (core_size > 0) {
        return .{ .min = core_size, .max = core_size };
    }
    return .{ .min = 0, .max = 0 };
}

pub fn effectiveWaveSize(caps: *const VulkanCaps) u32 {
    if (caps.force_wave32) return FORCED_SUBGROUP_SIZE;
    if (caps.min_subgroup_size > 0) return caps.min_subgroup_size;
    return FORCED_SUBGROUP_SIZE;
}

pub fn shouldEmitBarrier(barrier_opt: bool, pending_ops: u32, needs_barrier: bool) bool {
    return barrier_opt and (pending_ops > 0 or needs_barrier);
}

pub fn canForceWave32(
    has_subgroup_size_control: bool,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    required_stages: VkShaderStageFlags,
) bool {
    if (!has_subgroup_size_control) return false;
    if ((required_stages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) return false;
    return min_subgroup_size <= FORCED_SUBGROUP_SIZE and FORCED_SUBGROUP_SIZE <= max_subgroup_size;
}

pub fn findMemoryTypeIndex(
    mem_props: *const VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    preferred: VkMemoryPropertyFlags,
    fallback: VkMemoryPropertyFlags,
    allow_any: bool,
) ?u32 {
    const count = @min(mem_props.memoryTypeCount, @as(u32, VK_MAX_MEMORY_TYPES));
    for (0..count) |i| {
        const bit = @as(u32, 1) << @intCast(i);
        if ((type_bits & bit) != 0 and (mem_props.memoryTypes[i].propertyFlags & preferred) == preferred) {
            return @intCast(i);
        }
    }
    for (0..count) |i| {
        const bit = @as(u32, 1) << @intCast(i);
        if ((type_bits & bit) != 0 and (mem_props.memoryTypes[i].propertyFlags & fallback) == fallback) {
            return @intCast(i);
        }
    }
    if (allow_any) {
        for (0..count) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) != 0) return @intCast(i);
        }
    }
    return null;
}

pub fn memPropertyTargets(kind: hal.MemKind) struct { preferred: VkMemoryPropertyFlags, fallback: VkMemoryPropertyFlags, allow_any: bool } {
    return switch (kind) {
        .device_cached, .device_uncached => .{
            .preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .fallback = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            .allow_any = true,
        },
        .host_pinned, .host_gpu_cached => .{
            .preferred = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            .fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            .allow_any = false,
        },
        .host_vram_bar => .{
            .preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            .fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            .allow_any = false,
        },
    };
}

pub fn deviceLocalHeapBytes(mem_props: *const VkPhysicalDeviceMemoryProperties) u64 {
    var total: u64 = 0;
    const count = @min(mem_props.memoryHeapCount, @as(u32, VK_MAX_MEMORY_HEAPS));
    for (0..count) |i| {
        if ((mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            total += mem_props.memoryHeaps[i].size;
        }
    }
    return total;
}

pub fn isValidSpirv(bytes: []const u8) bool {
    if (bytes.len < 20 or (bytes.len % 4) != 0) return false;
    const magic = std.mem.readInt(u32, bytes[0..4], .little);
    return magic == SPIRV_MAGIC;
}

pub fn maxSpirvVersionForVulkan(api_version: u32) u32 {
    if (api_version >= VK_API_VERSION_1_3) return 0x0001_0600; // SPIR-V 1.6
    if (api_version >= VK_API_VERSION_1_2) return 0x0001_0500; // SPIR-V 1.5
    if (api_version >= vkMakeApiVersion(0, 1, 1, 0)) return 0x0001_0300; // SPIR-V 1.3
    return 0x0001_0000; // SPIR-V 1.0
}

pub fn isSpirvVersionSupported(bytes: []const u8, api_version: u32) bool {
    if (!isValidSpirv(bytes)) return false;
    const spv_ver = std.mem.readInt(u32, bytes[4..8], .little);
    return spv_ver <= maxSpirvVersionForVulkan(api_version);
}

pub fn isValidPipelineCacheHeader(
    data: []const u8,
    vendor_id: u32,
    device_id: u32,
    uuid: [VK_UUID_SIZE]u8,
) bool {
    if (data.len < @sizeOf(VkPipelineCacheHeaderVersionOne)) return false;
    const header_size = std.mem.readInt(u32, data[0..4], .little);
    const header_ver = std.mem.readInt(u32, data[4..8], .little);
    const vid = std.mem.readInt(u32, data[8..12], .little);
    const did = std.mem.readInt(u32, data[12..16], .little);
    if (header_size < @sizeOf(VkPipelineCacheHeaderVersionOne)) return false;
    if (header_ver != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) return false;
    if (vid != vendor_id or did != device_id) return false;
    return std.mem.eql(u8, data[16 .. 16 + VK_UUID_SIZE], &uuid);
}

pub fn pipelineCacheFileName(
    buf: *[128]u8,
    vendor_id: u32,
    device_id: u32,
    driver_version: u32,
    uuid: [VK_UUID_SIZE]u8,
) ![]const u8 {
    return std.fmt.bufPrint(
        buf,
        "vk-{x:0>4}-{x:0>4}-{x:0>8}-{s}.bin",
        .{ vendor_id, device_id, driver_version, std.fmt.bytesToHex(uuid, .lower) },
    );
}

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ?[:0]const u8 {
    if (buf.len == 0) return null;
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch return null;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

pub fn resolvePipelineCachePath(buf: *[512]u8, filename: []const u8) ?[:0]const u8 {
    if (comptime builtin.os.tag == .windows) {
        if (std.c.getenv("LOCALAPPDATA")) |raw| {
            const base = std.mem.span(raw);
            if (base.len > 0) {
                return bufPrintZ(buf, "{s}\\hix2\\vulkan_pipeline_cache\\{s}", .{ base, filename });
            }
        }
        if (std.c.getenv("USERPROFILE")) |raw| {
            const base = std.mem.span(raw);
            if (base.len > 0) {
                return bufPrintZ(buf, "{s}\\.cache\\hix2\\vulkan_pipeline_cache\\{s}", .{ base, filename });
            }
        }
        return null;
    } else {
        if (std.c.getenv("XDG_CACHE_HOME")) |raw| {
            const base = std.mem.span(raw);
            if (base.len > 0) {
                return bufPrintZ(buf, "{s}/hix2/vulkan_pipeline_cache/{s}", .{ base, filename });
            }
        }
        if (std.c.getenv("HOME")) |raw| {
            const base = std.mem.span(raw);
            if (base.len > 0) {
                return bufPrintZ(buf, "{s}/.cache/hix2/vulkan_pipeline_cache/{s}", .{ base, filename });
            }
        }
        return null;
    }
}

pub const AllocEntry = struct {
    va: u64,
    size: u64,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    host_ptr: ?[*]u8,
    kind: hal.MemKind,
    dev_idx: u32,
};

pub const VaLookup = struct {
    buffer: VkBuffer,
    offset: VkDeviceSize,
};

pub fn resolveVaRange(entries: []const AllocEntry, va: u64, nbytes: u64) ?VaLookup {
    const end = std.math.add(u64, va, nbytes) catch return null;
    for (entries) |e| {
        const e_end = std.math.add(u64, e.va, e.size) catch continue;
        if (va >= e.va and end <= e_end) {
            return .{ .buffer = e.buffer, .offset = va - e.va };
        }
    }
    return null;
}

pub const AllocLookup = struct {
    entry: AllocEntry,
    offset: VkDeviceSize,
};

pub fn resolveAllocRange(entries: []const AllocEntry, va: u64, nbytes: u64) ?AllocLookup {
    const end = std.math.add(u64, va, nbytes) catch return null;
    for (entries) |e| {
        const e_end = std.math.add(u64, e.va, e.size) catch continue;
        if (va >= e.va and end <= e_end) {
            return .{ .entry = e, .offset = va - e.va };
        }
    }
    return null;
}

pub fn loaderCandidateNames() []const [:0]const u8 {
    return switch (builtin.os.tag) {
        .windows => &.{"vulkan-1.dll"},
        .macos => &.{ "libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib" },
        else => &.{ "libvulkan.so.1", "libvulkan.so" },
    };
}

// ---------------------------------------------------------------------------
// Runtime dynamic loader helpers
// ---------------------------------------------------------------------------

fn loadInstanceSym(comptime T: type, gipa: FnVkGetInstanceProcAddr, inst: VkInstance, name: [:0]const u8) hal.Error!T {
    const p = gipa(inst, name.ptr) orelse return error.VulkanUnavailable;
    return @ptrCast(p);
}

fn loadOptionalInstanceSym(comptime T: type, gipa: FnVkGetInstanceProcAddr, inst: VkInstance, name: [:0]const u8) ?T {
    const p = gipa(inst, name.ptr) orelse return null;
    return @ptrCast(p);
}

fn loadDeviceSym(comptime T: type, gdpa: FnVkGetDeviceProcAddr, dev: VkDevice, name: [:0]const u8) hal.Error!T {
    const p = gdpa(dev, name.ptr) orelse return error.VulkanUnavailable;
    return @ptrCast(p);
}

fn hasExtension(exts: []const VkExtensionProperties, name: [:0]const u8) bool {
    for (exts) |*e| {
        const s = std.mem.sliceTo(&e.extensionName, 0);
        if (std.mem.eql(u8, s, name)) return true;
    }
    return false;
}

const VulkanDynLib = if (builtin.os.tag == .windows) struct {
    handle: *anyopaque,

    const win = struct {
        extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
        extern "kernel32" fn GetProcAddress(hModule: *anyopaque, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
        extern "kernel32" fn FreeLibrary(hLibModule: *anyopaque) callconv(.winapi) c_int;
    };

    fn open(name: [:0]const u8) !VulkanDynLib {
        const h = win.LoadLibraryA(name.ptr) orelse return error.VulkanUnavailable;
        return .{ .handle = h };
    }

    fn lookup(self: *VulkanDynLib, comptime T: type, name: [:0]const u8) ?T {
        const p = win.GetProcAddress(self.handle, name.ptr) orelse return null;
        return @ptrCast(@alignCast(p));
    }

    fn close(self: *VulkanDynLib) void {
        _ = win.FreeLibrary(self.handle);
    }
} else std.DynLib;

fn openVulkanLoader() hal.Error!VulkanDynLib {
    for (loaderCandidateNames()) |name| {
        if (VulkanDynLib.open(name)) |lib| {
            return lib;
        } else |_| {}
    }
    return error.VulkanUnavailable;
}

fn loadInstanceApi(lib: *VulkanDynLib) hal.Error!InstanceApi {
    const gipa = lib.lookup(FnVkGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse return error.VulkanUnavailable;
    const create_instance = try loadInstanceSym(FnVkCreateInstance, gipa, null, "vkCreateInstance");
    return .{
        .get_instance_proc_addr = gipa,
        .get_device_proc_addr = undefined,
        .create_instance = create_instance,
        .destroy_instance = undefined,
        .enumerate_physical_devices = undefined,
        .get_physical_device_properties = undefined,
        .get_physical_device_properties2 = null,
        .get_physical_device_features2 = null,
        .get_physical_device_memory_properties = undefined,
        .get_physical_device_queue_family_properties = undefined,
        .enumerate_device_extension_properties = undefined,
        .create_device = undefined,
    };
}

fn resolveInstanceProcs(api: *InstanceApi, inst: VkInstance) hal.Error!void {
    const gipa = api.get_instance_proc_addr;
    api.get_device_proc_addr = try loadInstanceSym(FnVkGetDeviceProcAddr, gipa, inst, "vkGetDeviceProcAddr");
    api.destroy_instance = try loadInstanceSym(FnVkDestroyInstance, gipa, inst, "vkDestroyInstance");
    api.enumerate_physical_devices = try loadInstanceSym(FnVkEnumeratePhysicalDevices, gipa, inst, "vkEnumeratePhysicalDevices");
    api.get_physical_device_properties = try loadInstanceSym(FnVkGetPhysicalDeviceProperties, gipa, inst, "vkGetPhysicalDeviceProperties");
    api.get_physical_device_properties2 = loadOptionalInstanceSym(FnVkGetPhysicalDeviceProperties2, gipa, inst, "vkGetPhysicalDeviceProperties2");
    api.get_physical_device_features2 = loadOptionalInstanceSym(FnVkGetPhysicalDeviceFeatures2, gipa, inst, "vkGetPhysicalDeviceFeatures2");
    api.get_physical_device_memory_properties = try loadInstanceSym(FnVkGetPhysicalDeviceMemoryProperties, gipa, inst, "vkGetPhysicalDeviceMemoryProperties");
    api.get_physical_device_queue_family_properties = try loadInstanceSym(FnVkGetPhysicalDeviceQueueFamilyProperties, gipa, inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    api.enumerate_device_extension_properties = try loadInstanceSym(FnVkEnumerateDeviceExtensionProperties, gipa, inst, "vkEnumerateDeviceExtensionProperties");
    api.create_device = try loadInstanceSym(FnVkCreateDevice, gipa, inst, "vkCreateDevice");
}

fn loadDeviceApi(gdpa: FnVkGetDeviceProcAddr, dev: VkDevice) hal.Error!DeviceApi {
    return .{
        .destroy_device = try loadDeviceSym(FnVkDestroyDevice, gdpa, dev, "vkDestroyDevice"),
        .get_device_queue = try loadDeviceSym(FnVkGetDeviceQueue, gdpa, dev, "vkGetDeviceQueue"),
        .device_wait_idle = try loadDeviceSym(FnVkDeviceWaitIdle, gdpa, dev, "vkDeviceWaitIdle"),
        .create_buffer = try loadDeviceSym(FnVkCreateBuffer, gdpa, dev, "vkCreateBuffer"),
        .destroy_buffer = try loadDeviceSym(FnVkDestroyBuffer, gdpa, dev, "vkDestroyBuffer"),
        .get_buffer_memory_requirements = try loadDeviceSym(FnVkGetBufferMemoryRequirements, gdpa, dev, "vkGetBufferMemoryRequirements"),
        .allocate_memory = try loadDeviceSym(FnVkAllocateMemory, gdpa, dev, "vkAllocateMemory"),
        .free_memory = try loadDeviceSym(FnVkFreeMemory, gdpa, dev, "vkFreeMemory"),
        .bind_buffer_memory = try loadDeviceSym(FnVkBindBufferMemory, gdpa, dev, "vkBindBufferMemory"),
        .map_memory = try loadDeviceSym(FnVkMapMemory, gdpa, dev, "vkMapMemory"),
        .unmap_memory = try loadDeviceSym(FnVkUnmapMemory, gdpa, dev, "vkUnmapMemory"),
        .get_buffer_device_address = try loadDeviceSym(FnVkGetBufferDeviceAddress, gdpa, dev, "vkGetBufferDeviceAddress"),
        .create_shader_module = try loadDeviceSym(FnVkCreateShaderModule, gdpa, dev, "vkCreateShaderModule"),
        .destroy_shader_module = try loadDeviceSym(FnVkDestroyShaderModule, gdpa, dev, "vkDestroyShaderModule"),
        .create_pipeline_cache = try loadDeviceSym(FnVkCreatePipelineCache, gdpa, dev, "vkCreatePipelineCache"),
        .destroy_pipeline_cache = try loadDeviceSym(FnVkDestroyPipelineCache, gdpa, dev, "vkDestroyPipelineCache"),
        .get_pipeline_cache_data = try loadDeviceSym(FnVkGetPipelineCacheData, gdpa, dev, "vkGetPipelineCacheData"),
        .create_pipeline_layout = try loadDeviceSym(FnVkCreatePipelineLayout, gdpa, dev, "vkCreatePipelineLayout"),
        .destroy_pipeline_layout = try loadDeviceSym(FnVkDestroyPipelineLayout, gdpa, dev, "vkDestroyPipelineLayout"),
        .create_compute_pipelines = try loadDeviceSym(FnVkCreateComputePipelines, gdpa, dev, "vkCreateComputePipelines"),
        .destroy_pipeline = try loadDeviceSym(FnVkDestroyPipeline, gdpa, dev, "vkDestroyPipeline"),
        .create_command_pool = try loadDeviceSym(FnVkCreateCommandPool, gdpa, dev, "vkCreateCommandPool"),
        .destroy_command_pool = try loadDeviceSym(FnVkDestroyCommandPool, gdpa, dev, "vkDestroyCommandPool"),
        .allocate_command_buffers = try loadDeviceSym(FnVkAllocateCommandBuffers, gdpa, dev, "vkAllocateCommandBuffers"),
        .free_command_buffers = try loadDeviceSym(FnVkFreeCommandBuffers, gdpa, dev, "vkFreeCommandBuffers"),
        .reset_command_buffer = try loadDeviceSym(FnVkResetCommandBuffer, gdpa, dev, "vkResetCommandBuffer"),
        .begin_command_buffer = try loadDeviceSym(FnVkBeginCommandBuffer, gdpa, dev, "vkBeginCommandBuffer"),
        .end_command_buffer = try loadDeviceSym(FnVkEndCommandBuffer, gdpa, dev, "vkEndCommandBuffer"),
        .cmd_bind_pipeline = try loadDeviceSym(FnVkCmdBindPipeline, gdpa, dev, "vkCmdBindPipeline"),
        .cmd_push_constants = try loadDeviceSym(FnVkCmdPushConstants, gdpa, dev, "vkCmdPushConstants"),
        .cmd_dispatch = try loadDeviceSym(FnVkCmdDispatch, gdpa, dev, "vkCmdDispatch"),
        .cmd_copy_buffer = try loadDeviceSym(FnVkCmdCopyBuffer, gdpa, dev, "vkCmdCopyBuffer"),
        .cmd_pipeline_barrier = try loadDeviceSym(FnVkCmdPipelineBarrier, gdpa, dev, "vkCmdPipelineBarrier"),
        .queue_submit = try loadDeviceSym(FnVkQueueSubmit, gdpa, dev, "vkQueueSubmit"),
        .queue_wait_idle = try loadDeviceSym(FnVkQueueWaitIdle, gdpa, dev, "vkQueueWaitIdle"),
        .create_semaphore = try loadDeviceSym(FnVkCreateSemaphore, gdpa, dev, "vkCreateSemaphore"),
        .destroy_semaphore = try loadDeviceSym(FnVkDestroySemaphore, gdpa, dev, "vkDestroySemaphore"),
        .get_semaphore_counter_value = try loadDeviceSym(FnVkGetSemaphoreCounterValue, gdpa, dev, "vkGetSemaphoreCounterValue"),
        .wait_semaphores = try loadDeviceSym(FnVkWaitSemaphores, gdpa, dev, "vkWaitSemaphores"),
        .signal_semaphore = try loadDeviceSym(FnVkSignalSemaphore, gdpa, dev, "vkSignalSemaphore"),
    };
}

// ---------------------------------------------------------------------------
// Per-device / queue / signal runtime state
// ---------------------------------------------------------------------------

const SignalBox = struct {
    dev_idx: u32,
    sem: VkSemaphore,
    target: u64 = 0,
    host_state: i64 = 0,
};

const QueueState = struct {
    active: bool = false,
    dev_idx: u32 = 0,
    family_idx: u32 = 0,
    vk_queue: VkQueue = null,
    cmd_pool: VkCommandPool = VK_NULL_HANDLE,
    cmd_buf: VkCommandBuffer = null,
    cmd_bufs: [COMPUTE_CMD_RING]VkCommandBuffer = @splat(null),
    cmd_vals: [COMPUTE_CMD_RING]u64 = @splat(0),
    active_slot: usize = 0,
    cmd_next_slot: usize = 0,
    recording: bool = false,
    pending_ops: u32 = 0,
    needs_barrier: bool = false,
    timeline_sem: VkSemaphore = VK_NULL_HANDLE,
    last_submitted_val: u64 = 0,
    pending_xfer_wait_val: u64 = 0,
    capture_graph: ?*hal.AqlGraph = null,
};

const ModuleEntry = struct {
    dev_idx: u32,
    shader: VkShaderModule,
};

const PipelineEntry = struct {
    dev_idx: u32,
    mod_idx: usize,
    pipeline: VkPipeline,
    layout: VkPipelineLayout,
    name: []u8,
};

const TRANSFER_CMD_RING: usize = 4;
const COMPUTE_CMD_RING: usize = 4;

const DeviceState = struct {
    active: bool = false,
    phys: VkPhysicalDevice = null,
    dev: VkDevice = null,
    api: DeviceApi = undefined,
    caps: VulkanCaps = .{},
    mem_props: VkPhysicalDeviceMemoryProperties = std.mem.zeroes(VkPhysicalDeviceMemoryProperties),
    compute_queue: VkQueue = null,
    transfer_queue: VkQueue = null,
    transfer_pool: VkCommandPool = VK_NULL_HANDLE,
    transfer_cmds: [TRANSFER_CMD_RING]VkCommandBuffer = @splat(null),
    transfer_vals: [TRANSFER_CMD_RING]u64 = @splat(0),
    transfer_timeline: VkSemaphore = VK_NULL_HANDLE,
    transfer_next_slot: usize = 0,
    transfer_next_val: u64 = 1,
    pipeline_cache: VkPipelineCache = VK_NULL_HANDLE,
    push_constant_size: u32 = DEFAULT_PUSH_CONSTANT_BYTES,
    allocs: std.ArrayList(AllocEntry) = .empty,
    modules: std.ArrayList(ModuleEntry) = .empty,
    pipelines: std.ArrayList(PipelineEntry) = .empty,
    signals: std.ArrayList(*SignalBox) = .empty,
};

pub const VulkanHal = struct {
    allocator: std.mem.Allocator,
    lib: VulkanDynLib,
    inst_api: InstanceApi,
    instance: VkInstance = null,
    instance_api_version: u32 = VK_API_VERSION_1_2,
    num_devs: u32 = 0,
    devs: [8]DeviceState = @splat(.{}),
    queues: std.ArrayList(QueueState) = .empty,
    mutex: util.FutexMutex = .{},

    const vtable: hal.DeviceHAL.VTable = .{
        .initDevices = initDevices,
        .deinit = deinitVtable,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
        .canAccessPeer = canAccessPeer,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .gpuInfo = gpuInfo,
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .isCapturingQueue = isCapturingQueue,
        .replayGraph = replayGraph,
        .resolveKernelName = resolveKernelName,
        .sdmaSupported = sdmaSupported,
        .submitSdmaCopyList = submitSdmaCopyList,
    };

    pub fn create(allocator: std.mem.Allocator) hal.Error!*VulkanHal {
        var lib = try openVulkanLoader();
        errdefer lib.close();
        const inst_api = try loadInstanceApi(&lib);

        const self = allocator.create(VulkanHal) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .lib = lib,
            .inst_api = inst_api,
        };
        return self;
    }

    pub fn halHandle(self: *VulkanHal) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    pub fn deviceCaps(self: *const VulkanHal, dev: u32) VulkanCaps {
        if (dev >= self.num_devs) return .{};
        return self.devs[dev].caps;
    }

    fn fromCtx(ctx: *anyopaque) *VulkanHal {
        return @ptrCast(@alignCast(ctx));
    }

    fn mapVkErr(res: VkResult) hal.Error {
        return switch (res) {
            VK_TIMEOUT => error.Timeout,
            VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_OUT_OF_DEVICE_MEMORY => error.OutOfMemory,
            VK_ERROR_INCOMPATIBLE_DRIVER, VK_ERROR_EXTENSION_NOT_PRESENT, VK_ERROR_FEATURE_NOT_PRESENT => error.VulkanUnavailable,
            else => error.HipError,
        };
    }

    fn ensureInstance(self: *VulkanHal) hal.Error!void {
        if (self.instance != null) return;

        var inst_exts: [1][*:0]const u8 = .{VK_EXT_PORTABILITY_ENUMERATION.ptr};
        const Attempt = struct { api_version: u32, portability: bool };
        const attempts: []const Attempt = if (comptime builtin.os.tag == .macos)
            &.{
                .{ .api_version = VK_API_VERSION_1_3, .portability = true },
                .{ .api_version = VK_API_VERSION_1_2, .portability = true },
                .{ .api_version = VK_API_VERSION_1_3, .portability = false },
                .{ .api_version = VK_API_VERSION_1_2, .portability = false },
            }
        else
            &.{
                .{ .api_version = VK_API_VERSION_1_3, .portability = false },
                .{ .api_version = VK_API_VERSION_1_2, .portability = false },
            };

        var inst: VkInstance = null;
        var negotiated_inst_ver: u32 = VK_API_VERSION_1_2;
        var res: VkResult = VK_ERROR_INITIALIZATION_FAILED;
        for (attempts) |a| {
            var app_info: VkApplicationInfo = .{
                .pApplicationName = "hix2",
                .applicationVersion = vkMakeApiVersion(0, 0, 1, 0),
                .pEngineName = "hix2-vulkan",
                .engineVersion = vkMakeApiVersion(0, 0, 1, 0),
                .apiVersion = a.api_version,
            };
            const ci: VkInstanceCreateInfo = .{
                .flags = if (a.portability) VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR else 0,
                .pApplicationInfo = &app_info,
                .enabledExtensionCount = if (a.portability) 1 else 0,
                .ppEnabledExtensionNames = if (a.portability) &inst_exts else null,
            };
            inst = null;
            res = self.inst_api.create_instance(&ci, null, &inst);
            if (res == VK_SUCCESS and inst != null) {
                negotiated_inst_ver = a.api_version;
                break;
            }
        }
        if (res != VK_SUCCESS or inst == null) return mapVkErr(res);
        self.instance = inst;
        self.instance_api_version = negotiated_inst_ver;
        errdefer {
            self.inst_api.destroy_instance(inst, null);
            self.instance = null;
        }
        try resolveInstanceProcs(&self.inst_api, inst);
    }

    fn probeAndCreateDevice(self: *VulkanHal, dev_idx: u32, phys: VkPhysicalDevice) hal.Error!void {
        var props: VkPhysicalDeviceProperties = std.mem.zeroes(VkPhysicalDeviceProperties);
        self.inst_api.get_physical_device_properties(phys, &props);

        var mem_props: VkPhysicalDeviceMemoryProperties = std.mem.zeroes(VkPhysicalDeviceMemoryProperties);
        self.inst_api.get_physical_device_memory_properties(phys, &mem_props);

        var qf_count: u32 = 0;
        self.inst_api.get_physical_device_queue_family_properties(phys, &qf_count, null);
        if (qf_count == 0) return error.InvalidGpu;
        const qfs = self.allocator.alloc(VkQueueFamilyProperties, qf_count) catch return error.OutOfMemory;
        defer self.allocator.free(qfs);
        self.inst_api.get_physical_device_queue_family_properties(phys, &qf_count, qfs.ptr);
        const qsel = selectQueueFamilies(qfs[0..qf_count]) orelse return error.InvalidGpu;

        var ext_count: u32 = 0;
        _ = self.inst_api.enumerate_device_extension_properties(phys, null, &ext_count, null);
        const exts = self.allocator.alloc(VkExtensionProperties, ext_count) catch return error.OutOfMemory;
        defer self.allocator.free(exts);
        if (ext_count > 0) {
            _ = self.inst_api.enumerate_device_extension_properties(phys, null, &ext_count, exts.ptr);
        }
        const ext_slice = exts[0..ext_count];

        const effective_api = negotiatedApiVersion(self.instance_api_version, props.apiVersion);
        if (effective_api < VK_API_VERSION_1_2) return error.VulkanUnavailable;
        const is_vk13 = effective_api >= VK_API_VERSION_1_3;
        const is_vk12 = effective_api >= VK_API_VERSION_1_2;

        var caps: VulkanCaps = .{
            .api_version = effective_api,
            .driver_version = props.driverVersion,
            .vendor_id = props.vendorID,
            .device_id = props.deviceID,
            .device_type = props.deviceType,
            .pipeline_cache_uuid = props.pipelineCacheUUID,
            .max_push_constants_size = props.limits.maxPushConstantsSize,
            .max_compute_shared_mem_size = props.limits.maxComputeSharedMemorySize,
            .max_compute_workgroup_invocations = props.limits.maxComputeWorkGroupInvocations,
            .max_compute_workgroup_size = props.limits.maxComputeWorkGroupSize,
            .timestamp_period = props.limits.timestampPeriod,
            .compute_queue_family = qsel.compute,
            .transfer_queue_family = qsel.transfer,
            .has_dedicated_transfer_queue = qsel.dedicated_transfer,
            .vram_bytes = deviceLocalHeapBytes(&mem_props),
        };
        const name_slice = std.mem.sliceTo(&props.deviceName, 0);
        caps.device_name_len = @min(name_slice.len, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
        @memcpy(caps.device_name_buf[0..caps.device_name_len], name_slice[0..caps.device_name_len]);

        // Query feature & subgroup properties chains (core Vulkan 1.1 subgroup size + optional size control).
        var sg_props: VkPhysicalDeviceSubgroupSizeControlProperties = .{};
        var sub_props: VkPhysicalDeviceSubgroupProperties = .{ .pNext = &sg_props };
        var props2: VkPhysicalDeviceProperties2 = .{ .pNext = &sub_props };
        if (self.inst_api.get_physical_device_properties2) |gp2| {
            gp2(phys, &props2);
            const sg_range = resolveSubgroupRange(sg_props.minSubgroupSize, sg_props.maxSubgroupSize, sub_props.subgroupSize);
            caps.min_subgroup_size = sg_range.min;
            caps.max_subgroup_size = sg_range.max;
            caps.required_subgroup_size_stages = sg_props.requiredSubgroupSizeStages;
        } else {
            caps.min_subgroup_size = 0;
            caps.max_subgroup_size = 0;
        }

        const has_coopmat_ext = hasExtension(ext_slice, VK_EXT_COOPERATIVE_MATRIX);
        var coop_feat: VkPhysicalDeviceCooperativeMatrixFeaturesKHR = .{};
        var v11_feat: VkPhysicalDeviceVulkan11Features = .{};
        var v12_feat: VkPhysicalDeviceVulkan12Features = .{};
        var v13_feat: VkPhysicalDeviceVulkan13Features = .{};
        var bda_feat: VkPhysicalDeviceBufferDeviceAddressFeatures = .{};
        var f16i8_feat: VkPhysicalDeviceShaderFloat16Int8Features = .{};
        var ts_feat: VkPhysicalDeviceTimelineSemaphoreFeatures = .{};
        var sg_feat: VkPhysicalDeviceSubgroupSizeControlFeatures = .{};
        var dot4_feat: VkPhysicalDeviceShaderIntegerDotProductFeatures = .{};
        var feat2: VkPhysicalDeviceFeatures2 = .{};

        const tail_coop: ?*anyopaque = if (has_coopmat_ext) &coop_feat else null;
        if (is_vk13) {
            v13_feat.pNext = tail_coop;
            v12_feat.pNext = &v13_feat;
            v11_feat.pNext = &v12_feat;
            feat2.pNext = &v11_feat;
        } else if (is_vk12) {
            dot4_feat.pNext = tail_coop;
            sg_feat.pNext = &dot4_feat;
            v12_feat.pNext = &sg_feat;
            v11_feat.pNext = &v12_feat;
            feat2.pNext = &v11_feat;
        } else {
            dot4_feat.pNext = tail_coop;
            sg_feat.pNext = &dot4_feat;
            ts_feat.pNext = &sg_feat;
            f16i8_feat.pNext = &ts_feat;
            bda_feat.pNext = &f16i8_feat;
            feat2.pNext = &bda_feat;
        }
        if (self.inst_api.get_physical_device_features2) |gf2| {
            gf2(phys, &feat2);
        }

        if (is_vk12) {
            caps.has_storage_buffer_16bit_access = v11_feat.storageBuffer16BitAccess == VK_TRUE;
            caps.has_storage_push_constant_16 = v11_feat.storagePushConstant16 == VK_TRUE;
            caps.has_buffer_device_address = v12_feat.bufferDeviceAddress == VK_TRUE;
            caps.has_float16 = v12_feat.shaderFloat16 == VK_TRUE;
            caps.has_int8 = v12_feat.shaderInt8 == VK_TRUE;
            caps.has_scalar_block_layout = v12_feat.scalarBlockLayout == VK_TRUE;
            caps.has_timeline_semaphore = v12_feat.timelineSemaphore == VK_TRUE;
            caps.has_vulkan_memory_model = v12_feat.vulkanMemoryModel == VK_TRUE;
            caps.has_vulkan_memory_model_device_scope = v12_feat.vulkanMemoryModelDeviceScope == VK_TRUE;
        } else {
            caps.has_buffer_device_address = bda_feat.bufferDeviceAddress == VK_TRUE;
            caps.has_float16 = f16i8_feat.shaderFloat16 == VK_TRUE;
            caps.has_int8 = f16i8_feat.shaderInt8 == VK_TRUE;
            caps.has_timeline_semaphore = ts_feat.timelineSemaphore == VK_TRUE;
        }
        if (is_vk13) {
            caps.has_subgroup_size_control = v13_feat.subgroupSizeControl == VK_TRUE;
            caps.has_compute_full_subgroups = v13_feat.computeFullSubgroups == VK_TRUE;
            caps.has_integer_dot_product = v13_feat.shaderIntegerDotProduct == VK_TRUE;
            caps.has_maintenance4 = v13_feat.maintenance4 == VK_TRUE;
        } else {
            caps.has_subgroup_size_control = sg_feat.subgroupSizeControl == VK_TRUE;
            caps.has_compute_full_subgroups = sg_feat.computeFullSubgroups == VK_TRUE;
            caps.has_integer_dot_product = dot4_feat.shaderIntegerDotProduct == VK_TRUE;
            caps.has_maintenance4 = hasExtension(ext_slice, VK_EXT_MAINTENANCE_4);
        }
        caps.has_shader_int64 = feat2.features.shaderInt64 == VK_TRUE;
        caps.has_cooperative_matrix = has_coopmat_ext and coop_feat.cooperativeMatrix == VK_TRUE;
        caps.force_wave32 = canForceWave32(
            caps.has_subgroup_size_control,
            caps.min_subgroup_size,
            caps.max_subgroup_size,
            caps.required_subgroup_size_stages,
        );

        if (!caps.has_buffer_device_address or
            !caps.has_shader_int64 or
            !caps.has_timeline_semaphore or
            !caps.has_float16 or
            !caps.has_storage_buffer_16bit_access or
            !caps.has_storage_push_constant_16 or
            !caps.has_int8 or
            !isWave32Supported(caps.force_wave32, caps.min_subgroup_size, caps.max_subgroup_size) or
            !isWorkgroupSizeSupported(caps.max_compute_workgroup_invocations, caps.max_compute_workgroup_size) or
            !isPushConstantSizeSupported(caps.max_push_constants_size))
        {
            return error.VulkanUnavailable;
        }

        // Build enabled extension list (only request non-core extensions).
        var enabled_exts: [9][*:0]const u8 = undefined;
        var ext_n: u32 = 0;
        if (!is_vk12) {
            if (hasExtension(ext_slice, VK_EXT_BUFFER_DEVICE_ADDRESS)) {
                enabled_exts[ext_n] = VK_EXT_BUFFER_DEVICE_ADDRESS.ptr;
                ext_n += 1;
            }
            if (hasExtension(ext_slice, VK_EXT_SHADER_FLOAT16_INT8)) {
                enabled_exts[ext_n] = VK_EXT_SHADER_FLOAT16_INT8.ptr;
                ext_n += 1;
            }
            if (hasExtension(ext_slice, VK_EXT_TIMELINE_SEMAPHORE)) {
                enabled_exts[ext_n] = VK_EXT_TIMELINE_SEMAPHORE.ptr;
                ext_n += 1;
            }
        }
        if (!is_vk13) {
            if (caps.has_subgroup_size_control and hasExtension(ext_slice, VK_EXT_SUBGROUP_SIZE_CONTROL)) {
                enabled_exts[ext_n] = VK_EXT_SUBGROUP_SIZE_CONTROL.ptr;
                ext_n += 1;
            }
            if (caps.has_integer_dot_product and hasExtension(ext_slice, VK_EXT_SHADER_INTEGER_DOT_PRODUCT)) {
                enabled_exts[ext_n] = VK_EXT_SHADER_INTEGER_DOT_PRODUCT.ptr;
                ext_n += 1;
            }
            if (caps.has_maintenance4) {
                enabled_exts[ext_n] = VK_EXT_MAINTENANCE_4.ptr;
                ext_n += 1;
            }
        }
        if (caps.has_cooperative_matrix) {
            enabled_exts[ext_n] = VK_EXT_COOPERATIVE_MATRIX.ptr;
            ext_n += 1;
        }
        if (hasExtension(ext_slice, VK_EXT_PORTABILITY_SUBSET)) {
            enabled_exts[ext_n] = VK_EXT_PORTABILITY_SUBSET.ptr;
            ext_n += 1;
        }

        var enabled_core: VkPhysicalDeviceFeatures = .{};
        if (feat2.features.shaderInt64 == VK_TRUE) enabled_core.shaderInt64 = VK_TRUE;
        if (feat2.features.shaderInt16 == VK_TRUE) enabled_core.shaderInt16 = VK_TRUE;

        var en_coop: VkPhysicalDeviceCooperativeMatrixFeaturesKHR = .{ .cooperativeMatrix = if (caps.has_cooperative_matrix) VK_TRUE else VK_FALSE };
        var en_v11: VkPhysicalDeviceVulkan11Features = .{
            .storageBuffer16BitAccess = VK_TRUE,
            .storagePushConstant16 = VK_TRUE,
        };
        var en_v12: VkPhysicalDeviceVulkan12Features = .{
            .shaderFloat16 = VK_TRUE,
            .shaderInt8 = VK_TRUE,
            .scalarBlockLayout = if (caps.has_scalar_block_layout) VK_TRUE else VK_FALSE,
            .timelineSemaphore = VK_TRUE,
            .bufferDeviceAddress = VK_TRUE,
            .vulkanMemoryModel = if (caps.has_vulkan_memory_model) VK_TRUE else VK_FALSE,
            .vulkanMemoryModelDeviceScope = if (caps.has_vulkan_memory_model_device_scope) VK_TRUE else VK_FALSE,
        };
        var en_v13: VkPhysicalDeviceVulkan13Features = .{
            .subgroupSizeControl = if (caps.has_subgroup_size_control) VK_TRUE else VK_FALSE,
            .computeFullSubgroups = if (caps.has_compute_full_subgroups) VK_TRUE else VK_FALSE,
            .shaderIntegerDotProduct = if (caps.has_integer_dot_product) VK_TRUE else VK_FALSE,
            .maintenance4 = if (caps.has_maintenance4) VK_TRUE else VK_FALSE,
        };
        var en_bda: VkPhysicalDeviceBufferDeviceAddressFeatures = .{ .bufferDeviceAddress = VK_TRUE };
        var en_f16i8: VkPhysicalDeviceShaderFloat16Int8Features = .{ .shaderFloat16 = VK_TRUE, .shaderInt8 = VK_TRUE };
        var en_ts: VkPhysicalDeviceTimelineSemaphoreFeatures = .{ .timelineSemaphore = VK_TRUE };
        var en_sg: VkPhysicalDeviceSubgroupSizeControlFeatures = .{
            .subgroupSizeControl = if (caps.has_subgroup_size_control) VK_TRUE else VK_FALSE,
            .computeFullSubgroups = if (caps.has_compute_full_subgroups) VK_TRUE else VK_FALSE,
        };
        var en_dot4: VkPhysicalDeviceShaderIntegerDotProductFeatures = .{
            .shaderIntegerDotProduct = if (caps.has_integer_dot_product) VK_TRUE else VK_FALSE,
        };
        var en_feat2: VkPhysicalDeviceFeatures2 = .{ .features = enabled_core };

        const en_coop_ptr: ?*anyopaque = if (caps.has_cooperative_matrix) &en_coop else null;
        if (is_vk13) {
            en_v13.pNext = en_coop_ptr;
            en_v12.pNext = &en_v13;
            en_v11.pNext = &en_v12;
            en_feat2.pNext = &en_v11;
        } else if (is_vk12) {
            en_dot4.pNext = en_coop_ptr;
            en_sg.pNext = &en_dot4;
            en_v12.pNext = &en_sg;
            en_v11.pNext = &en_v12;
            en_feat2.pNext = &en_v11;
        } else {
            en_dot4.pNext = en_coop_ptr;
            en_sg.pNext = &en_dot4;
            en_ts.pNext = &en_sg;
            en_f16i8.pNext = &en_ts;
            en_bda.pNext = &en_f16i8;
            en_feat2.pNext = &en_bda;
        }

        const prio: [1]f32 = .{1.0};
        var qcis: [2]VkDeviceQueueCreateInfo = undefined;
        var qci_count: u32 = 1;
        qcis[0] = .{
            .queueFamilyIndex = qsel.compute,
            .queueCount = 1,
            .pQueuePriorities = &prio,
        };
        if (qsel.dedicated_transfer) {
            qcis[1] = .{
                .queueFamilyIndex = qsel.transfer,
                .queueCount = 1,
                .pQueuePriorities = &prio,
            };
            qci_count = 2;
        }

        const dci: VkDeviceCreateInfo = .{
            .pNext = &en_feat2,
            .queueCreateInfoCount = qci_count,
            .pQueueCreateInfos = &qcis,
            .enabledExtensionCount = ext_n,
            .ppEnabledExtensionNames = if (ext_n > 0) &enabled_exts else null,
            .pEnabledFeatures = null,
        };

        var dev: VkDevice = null;
        const dres = self.inst_api.create_device(phys, &dci, null, &dev);
        if (dres != VK_SUCCESS or dev == null) return mapVkErr(dres);

        var dapi = loadDeviceApi(self.inst_api.get_device_proc_addr, dev) catch |err| {
            const destroy_opt = loadOptionalInstanceSym(FnVkDestroyDevice, self.inst_api.get_instance_proc_addr, self.instance, "vkDestroyDevice");
            if (destroy_opt) |d_fn| d_fn(dev, null);
            return err;
        };
        errdefer dapi.destroy_device(dev, null);

        var comp_q: VkQueue = null;
        dapi.get_device_queue(dev, qsel.compute, 0, &comp_q);
        var xfer_q: VkQueue = comp_q;
        if (qsel.dedicated_transfer) {
            dapi.get_device_queue(dev, qsel.transfer, 0, &xfer_q);
        }

        const pool_ci: VkCommandPoolCreateInfo = .{
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = qsel.transfer,
        };
        var xfer_pool: VkCommandPool = VK_NULL_HANDLE;
        const pres = dapi.create_command_pool(dev, &pool_ci, null, &xfer_pool);
        if (pres != VK_SUCCESS) return mapVkErr(pres);
        errdefer dapi.destroy_command_pool(dev, xfer_pool, null);

        const cb_ai: VkCommandBufferAllocateInfo = .{
            .commandPool = xfer_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = TRANSFER_CMD_RING,
        };
        var xfer_cmds: [TRANSFER_CMD_RING]VkCommandBuffer = @splat(null);
        const cres = dapi.allocate_command_buffers(dev, &cb_ai, &xfer_cmds);
        if (cres != VK_SUCCESS) return mapVkErr(cres);

        const ts_type_ci: VkSemaphoreTypeCreateInfo = .{
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        const ts_ci: VkSemaphoreCreateInfo = .{ .pNext = &ts_type_ci };
        var xfer_timeline: VkSemaphore = VK_NULL_HANDLE;
        const tres = dapi.create_semaphore(dev, &ts_ci, null, &xfer_timeline);
        if (tres != VK_SUCCESS) return mapVkErr(tres);
        errdefer dapi.destroy_semaphore(dev, xfer_timeline, null);

        // Load disk-persisted VkPipelineCache (best-effort; ignores missing/stale cache).
        var initial_cache: ?[]u8 = null;
        defer if (initial_cache) |buf| self.allocator.free(buf);
        var fname_buf: [128]u8 = undefined;
        var path_buf: [512]u8 = undefined;
        if (pipelineCacheFileName(&fname_buf, caps.vendor_id, caps.device_id, caps.driver_version, caps.pipeline_cache_uuid)) |fname| {
            if (resolvePipelineCachePath(&path_buf, fname)) |cache_path| {
                if (util.readFileMalloc(self.allocator, cache_path, 64 * 1024 * 1024)) |bytes| {
                    if (isValidPipelineCacheHeader(bytes, caps.vendor_id, caps.device_id, caps.pipeline_cache_uuid)) {
                        initial_cache = bytes;
                    } else {
                        self.allocator.free(bytes);
                    }
                } else |_| {}
            }
        } else |_| {}

        const pc_ci: VkPipelineCacheCreateInfo = .{
            .initialDataSize = if (initial_cache) |b| b.len else 0,
            .pInitialData = if (initial_cache) |b| b.ptr else null,
        };
        var pcache: VkPipelineCache = VK_NULL_HANDLE;
        const pcres = dapi.create_pipeline_cache(dev, &pc_ci, null, &pcache);
        if (pcres != VK_SUCCESS) pcache = VK_NULL_HANDLE;

        self.devs[dev_idx] = .{
            .active = true,
            .phys = phys,
            .dev = dev,
            .api = dapi,
            .caps = caps,
            .mem_props = mem_props,
            .compute_queue = comp_q,
            .transfer_queue = xfer_q,
            .transfer_pool = xfer_pool,
            .transfer_cmds = xfer_cmds,
            .transfer_timeline = xfer_timeline,
            .pipeline_cache = pcache,
            .push_constant_size = @min(caps.max_push_constants_size, MIN_REQUIRED_PUSH_CONSTANT_BYTES),
        };
    }

    fn savePipelineCache(self: *VulkanHal, ds: *DeviceState) void {
        if (ds.pipeline_cache == VK_NULL_HANDLE) return;
        var fname_buf: [128]u8 = undefined;
        var path_buf: [512]u8 = undefined;
        var tmp_buf: [544]u8 = undefined;
        const fname = pipelineCacheFileName(&fname_buf, ds.caps.vendor_id, ds.caps.device_id, ds.caps.driver_version, ds.caps.pipeline_cache_uuid) catch return;
        const cache_path = resolvePipelineCachePath(&path_buf, fname) orelse return;
        const tmp_path = bufPrintZ(&tmp_buf, "{s}.tmp.{d}", .{ cache_path, util.getPid() }) orelse return;

        var data_size: usize = 0;
        if (ds.api.get_pipeline_cache_data(ds.dev, ds.pipeline_cache, &data_size, null) != VK_SUCCESS or data_size == 0) return;
        const buf = self.allocator.alloc(u8, data_size) catch return;
        defer self.allocator.free(buf);
        if (ds.api.get_pipeline_cache_data(ds.dev, ds.pipeline_cache, &data_size, buf.ptr) != VK_SUCCESS) return;
        if (!isValidPipelineCacheHeader(buf[0..data_size], ds.caps.vendor_id, ds.caps.device_id, ds.caps.pipeline_cache_uuid)) return;

        util.ensureParentDirs(cache_path);
        const fd = util.openFd(tmp_path.ptr, .write_trunc, 0o600) catch return;
        var write_ok = false;
        defer {
            util.closeFd(fd);
            if (!write_ok) util.unlinkZ(tmp_path.ptr);
        }
        util.writeAllFd(fd, buf[0..data_size]) catch return;
        util.fsyncFd(fd) catch return;
        util.renameZ(tmp_path.ptr, cache_path.ptr) catch return;
        write_ok = true;
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        const self = fromCtx(ctx);
        try self.ensureInstance();

        var phys_count: u32 = 0;
        const cres = self.inst_api.enumerate_physical_devices(self.instance, &phys_count, null);
        if (cres != VK_SUCCESS or phys_count == 0) return error.VulkanUnavailable;

        const phys_list = self.allocator.alloc(VkPhysicalDevice, phys_count) catch return error.OutOfMemory;
        defer self.allocator.free(phys_list);
        const eres = self.inst_api.enumerate_physical_devices(self.instance, &phys_count, phys_list.ptr);
        if (eres != VK_SUCCESS or phys_count == 0) return error.VulkanUnavailable;

        // Sort physical devices by discrete > integrated > virtual > cpu > other.
        const Ranked = struct { phys: VkPhysicalDevice, rank: u8, orig: u32 };
        const ranked = self.allocator.alloc(Ranked, phys_count) catch return error.OutOfMemory;
        defer self.allocator.free(ranked);
        for (phys_list[0..phys_count], 0..) |p, i| {
            var props: VkPhysicalDeviceProperties = std.mem.zeroes(VkPhysicalDeviceProperties);
            self.inst_api.get_physical_device_properties(p, &props);
            ranked[i] = .{ .phys = p, .rank = deviceTypeRank(props.deviceType), .orig = @intCast(i) };
        }
        std.mem.sort(Ranked, ranked, {}, struct {
            fn lt(_: void, a: Ranked, b: Ranked) bool {
                if (a.rank != b.rank) return a.rank > b.rank;
                return a.orig < b.orig;
            }
        }.lt);

        var topo: hal.TopologyInfo = .{
            .backend = .vulkan,
            .num_gpus = 0,
            .gpus = @splat(.{
                .dev_idx = 0,
                .gpu_id = 0,
                .drm_render_minor = 0,
                .simd_count = 0,
                .gfx_target = hal.VULKAN_GFX_TARGET,
            }),
        };

        const want_count: usize = if (gpu_indices.len == 0) 1 else @min(gpu_indices.len, 8);
        for (0..want_count) |slot| {
            const pick_idx: usize = if (gpu_indices.len == 0) slot else gpu_indices[slot];
            if (pick_idx >= phys_count) return error.InvalidGpu;
            const phys = ranked[pick_idx].phys;
            try self.probeAndCreateDevice(@intCast(slot), phys);
            topo.gpus[slot] = self.buildGpuInfo(@intCast(slot));
            topo.num_gpus += 1;
        }
        self.num_devs = topo.num_gpus;
        return topo;
    }

    fn buildGpuInfo(self: *const VulkanHal, dev: u32) hal.GpuInfo {
        if (dev >= 8 or !self.devs[dev].active) {
            return .{ .dev_idx = dev, .gpu_id = dev, .drm_render_minor = 0, .simd_count = 0, .gfx_target = hal.VULKAN_GFX_TARGET };
        }
        const c = &self.devs[dev].caps;
        return .{
            .dev_idx = dev,
            .gpu_id = c.device_id,
            .drm_render_minor = 0,
            .simd_count = 0,
            .gfx_target = hal.VULKAN_GFX_TARGET,
            .location_id = dev,
            .vram_bytes = c.vram_bytes,
            .simd_per_cu = 0,
            .max_waves_per_simd = 0,
            .lds_size_bytes = c.max_compute_shared_mem_size,
            .wave_size = effectiveWaveSize(c),
        };
    }

    fn deinitVtable(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        for (self.queues.items) |*qs| {
            if (!qs.active) continue;
            const ds = &self.devs[qs.dev_idx];
            if (ds.active) {
                _ = ds.api.device_wait_idle(ds.dev);
                if (qs.timeline_sem != VK_NULL_HANDLE) ds.api.destroy_semaphore(ds.dev, qs.timeline_sem, null);
                if (qs.cmd_pool != VK_NULL_HANDLE) ds.api.destroy_command_pool(ds.dev, qs.cmd_pool, null);
            }
            qs.active = false;
        }
        self.queues.deinit(self.allocator);

        for (0..self.num_devs) |i| {
            const ds = &self.devs[i];
            if (!ds.active) continue;
            _ = ds.api.device_wait_idle(ds.dev);
            self.savePipelineCache(ds);
            for (ds.pipelines.items) |p| {
                ds.api.destroy_pipeline(ds.dev, p.pipeline, null);
                ds.api.destroy_pipeline_layout(ds.dev, p.layout, null);
                self.allocator.free(p.name);
            }
            ds.pipelines.deinit(self.allocator);
            for (ds.modules.items) |m| {
                ds.api.destroy_shader_module(ds.dev, m.shader, null);
            }
            ds.modules.deinit(self.allocator);
            for (ds.signals.items) |sb| {
                ds.api.destroy_semaphore(ds.dev, sb.sem, null);
                self.allocator.destroy(sb);
            }
            ds.signals.deinit(self.allocator);
            for (ds.allocs.items) |a| {
                if (a.host_ptr != null) ds.api.unmap_memory(ds.dev, a.memory);
                ds.api.destroy_buffer(ds.dev, a.buffer, null);
                ds.api.free_memory(ds.dev, a.memory, null);
            }
            ds.allocs.deinit(self.allocator);
            if (ds.pipeline_cache != VK_NULL_HANDLE) ds.api.destroy_pipeline_cache(ds.dev, ds.pipeline_cache, null);
            if (ds.transfer_timeline != VK_NULL_HANDLE) ds.api.destroy_semaphore(ds.dev, ds.transfer_timeline, null);
            if (ds.transfer_pool != VK_NULL_HANDLE) ds.api.destroy_command_pool(ds.dev, ds.transfer_pool, null);
            ds.api.destroy_device(ds.dev, null);
            ds.active = false;
        }
        if (self.instance != null) {
            self.inst_api.destroy_instance(self.instance, null);
            self.instance = null;
        }
        self.lib.close();
        self.allocator.destroy(self);
    }

    fn allocBufferRaw(ds: *DeviceState, bytes: usize, kind: hal.MemKind) hal.Error!AllocEntry {
        const size: VkDeviceSize = @max(@as(u64, bytes), 16);
        const qf_pair = [_]u32{ ds.caps.compute_queue_family, ds.caps.transfer_queue_family };
        const use_concurrent = ds.caps.has_dedicated_transfer_queue and
            ds.caps.compute_queue_family != ds.caps.transfer_queue_family;
        const bci: VkBufferCreateInfo = .{
            .size = size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = if (use_concurrent) VK_SHARING_MODE_CONCURRENT else VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = if (use_concurrent) 2 else 0,
            .pQueueFamilyIndices = if (use_concurrent) &qf_pair else null,
        };
        var buffer: VkBuffer = VK_NULL_HANDLE;
        const bres = ds.api.create_buffer(ds.dev, &bci, null, &buffer);
        if (bres != VK_SUCCESS) return mapVkErr(bres);
        errdefer ds.api.destroy_buffer(ds.dev, buffer, null);

        var reqs: VkMemoryRequirements = undefined;
        ds.api.get_buffer_memory_requirements(ds.dev, buffer, &reqs);
        const targets = memPropertyTargets(kind);
        const mem_idx = findMemoryTypeIndex(&ds.mem_props, reqs.memoryTypeBits, targets.preferred, targets.fallback, targets.allow_any) orelse return error.OutOfMemory;

        const flags_info: VkMemoryAllocateFlagsInfo = .{
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const alloc_info: VkMemoryAllocateInfo = .{
            .pNext = &flags_info,
            .allocationSize = reqs.size,
            .memoryTypeIndex = mem_idx,
        };
        var mem: VkDeviceMemory = VK_NULL_HANDLE;
        const ares = ds.api.allocate_memory(ds.dev, &alloc_info, null, &mem);
        if (ares != VK_SUCCESS) return mapVkErr(ares);
        errdefer ds.api.free_memory(ds.dev, mem, null);

        const bind_res = ds.api.bind_buffer_memory(ds.dev, buffer, mem, 0);
        if (bind_res != VK_SUCCESS) return mapVkErr(bind_res);

        var host_ptr: ?[*]u8 = null;
        if (kind == .host_pinned or kind == .host_gpu_cached or kind == .host_vram_bar) {
            var mapped: ?*anyopaque = null;
            const mres = ds.api.map_memory(ds.dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
            if (mres != VK_SUCCESS or mapped == null) return mapVkErr(mres);
            host_ptr = @ptrCast(mapped);
        }
        errdefer if (host_ptr != null) ds.api.unmap_memory(ds.dev, mem);

        const bda_info: VkBufferDeviceAddressInfo = .{ .buffer = buffer };
        const va = ds.api.get_buffer_device_address(ds.dev, &bda_info);
        if (va == 0) return error.HipError;

        return .{
            .va = va,
            .size = size,
            .buffer = buffer,
            .memory = mem,
            .host_ptr = host_ptr,
            .kind = kind,
            .dev_idx = 0,
        };
    }

    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or !self.devs[dev].active) return error.InvalidGpu;
        self.mutex.lock();
        defer self.mutex.unlock();

        const ds = &self.devs[dev];
        var entry = try allocBufferRaw(ds, bytes, kind);
        entry.dev_idx = dev;
        errdefer {
            if (entry.host_ptr != null) ds.api.unmap_memory(ds.dev, entry.memory);
            ds.api.destroy_buffer(ds.dev, entry.buffer, null);
            ds.api.free_memory(ds.dev, entry.memory, null);
        }
        ds.allocs.append(self.allocator, entry) catch return error.OutOfMemory;
        return .{
            .va = entry.va,
            .size = entry.size,
            .handle = entry.buffer,
            .host_ptr = entry.host_ptr,
            .kind = kind,
            .dev_idx = dev,
        };
    }

    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }

    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = fromCtx(ctx);
        if (buf.dev_idx >= self.num_devs or !self.devs[buf.dev_idx].active) return;
        self.mutex.lock();
        defer self.mutex.unlock();

        const ds = &self.devs[buf.dev_idx];
        for (ds.allocs.items, 0..) |a, i| {
            if (a.va == buf.va) {
                if (a.host_ptr != null) ds.api.unmap_memory(ds.dev, a.memory);
                ds.api.destroy_buffer(ds.dev, a.buffer, null);
                ds.api.free_memory(ds.dev, a.memory, null);
                _ = ds.allocs.swapRemove(i);
                return;
            }
        }
    }

    fn enablePeerAccess(_: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
        if (src_dev == dst_dev) return buf.va;
        return error.Unsupported;
    }

    fn canAccessPeer(_: *anyopaque, src_dev: u32, dst_dev: u32) bool {
        return src_dev == dst_dev;
    }

    fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or !self.devs[dev].active) return error.InvalidGpu;
        const ds = &self.devs[dev];
        if (!isSpirvVersionSupported(elf_bytes, ds.caps.api_version)) return error.InvalidElf;

        const aligned = self.allocator.alignedAlloc(u32, .@"4", elf_bytes.len / 4) catch return error.OutOfMemory;
        defer self.allocator.free(aligned);
        @memcpy(std.mem.sliceAsBytes(aligned), elf_bytes);

        const sci: VkShaderModuleCreateInfo = .{
            .codeSize = elf_bytes.len,
            .pCode = aligned.ptr,
        };
        var shader: VkShaderModule = VK_NULL_HANDLE;
        const res = ds.api.create_shader_module(ds.dev, &sci, null, &shader);
        if (res != VK_SUCCESS) return mapVkErr(res);
        errdefer ds.api.destroy_shader_module(ds.dev, shader, null);

        self.mutex.lock();
        defer self.mutex.unlock();
        const idx = ds.modules.items.len;
        ds.modules.append(self.allocator, .{ .dev_idx = dev, .shader = shader }) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = idx };
    }

    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const self = fromCtx(ctx);
        if (mod.dev_idx >= self.num_devs or !self.devs[mod.dev_idx].active) return error.InvalidGpu;
        self.mutex.lock();
        defer self.mutex.unlock();

        const ds = &self.devs[mod.dev_idx];
        if (mod.idx >= ds.modules.items.len) return error.InvalidElf;

        // Return cached pipeline if already created for (mod.idx, symbol).
        for (ds.pipelines.items, 0..) |p, i| {
            if (p.mod_idx == mod.idx and std.mem.eql(u8, p.name, symbol)) {
                return .{
                    .module_idx = mod.idx,
                    .symbol_ptr = i,
                    .kernarg_size = ds.push_constant_size,
                    .group_segment_size = ds.caps.max_compute_shared_mem_size,
                    .private_segment_size = 0,
                    .hidden_offset = null,
                    .wavefront_size = effectiveWaveSize(&ds.caps),
                };
            }
        }

        const pc_range: VkPushConstantRange = .{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = ds.push_constant_size,
        };
        const pl_ci: VkPipelineLayoutCreateInfo = .{
            .pushConstantRangeCount = if (ds.push_constant_size > 0) 1 else 0,
            .pPushConstantRanges = if (ds.push_constant_size > 0) @ptrCast(&pc_range) else null,
        };
        var layout: VkPipelineLayout = VK_NULL_HANDLE;
        const lres = ds.api.create_pipeline_layout(ds.dev, &pl_ci, null, &layout);
        if (lres != VK_SUCCESS) return mapVkErr(lres);
        errdefer ds.api.destroy_pipeline_layout(ds.dev, layout, null);

        var req_sg: VkPipelineShaderStageRequiredSubgroupSizeCreateInfo = .{
            .requiredSubgroupSize = FORCED_SUBGROUP_SIZE,
        };
        const stage: VkPipelineShaderStageCreateInfo = .{
            .pNext = if (ds.caps.force_wave32) &req_sg else null,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = ds.modules.items[mod.idx].shader,
            .pName = symbol.ptr,
        };
        const cp_ci: VkComputePipelineCreateInfo = .{
            .stage = stage,
            .layout = layout,
        };
        var pipeline: VkPipeline = VK_NULL_HANDLE;
        const pres = ds.api.create_compute_pipelines(ds.dev, ds.pipeline_cache, 1, @ptrCast(&cp_ci), null, @ptrCast(&pipeline));
        if (pres != VK_SUCCESS) return mapVkErr(pres);
        errdefer ds.api.destroy_pipeline(ds.dev, pipeline, null);

        const name_copy = self.allocator.dupe(u8, symbol) catch return error.OutOfMemory;
        errdefer self.allocator.free(name_copy);

        const pidx = ds.pipelines.items.len;
        ds.pipelines.append(self.allocator, .{
            .dev_idx = mod.dev_idx,
            .mod_idx = mod.idx,
            .pipeline = pipeline,
            .layout = layout,
            .name = name_copy,
        }) catch return error.OutOfMemory;

        return .{
            .module_idx = mod.idx,
            .symbol_ptr = pidx,
            .kernarg_size = ds.push_constant_size,
            .group_segment_size = ds.caps.max_compute_shared_mem_size,
            .private_segment_size = 0,
            .hidden_offset = null,
            .wavefront_size = effectiveWaveSize(&ds.caps),
        };
    }

    fn createTimelineSemaphore(ds: *DeviceState) hal.Error!VkSemaphore {
        const type_ci: VkSemaphoreTypeCreateInfo = .{
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        const ci: VkSemaphoreCreateInfo = .{ .pNext = &type_ci };
        var sem: VkSemaphore = VK_NULL_HANDLE;
        const res = ds.api.create_semaphore(ds.dev, &ci, null, &sem);
        if (res != VK_SUCCESS) return mapVkErr(res);
        return sem;
    }

    fn createQueue(ctx: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or !self.devs[dev].active) return error.InvalidGpu;
        const ds = &self.devs[dev];

        const pool_ci: VkCommandPoolCreateInfo = .{
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = ds.caps.compute_queue_family,
        };
        var pool: VkCommandPool = VK_NULL_HANDLE;
        const pres = ds.api.create_command_pool(ds.dev, &pool_ci, null, &pool);
        if (pres != VK_SUCCESS) return mapVkErr(pres);
        errdefer ds.api.destroy_command_pool(ds.dev, pool, null);

        const cb_ai: VkCommandBufferAllocateInfo = .{
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = COMPUTE_CMD_RING,
        };
        var cbs: [COMPUTE_CMD_RING]VkCommandBuffer = @splat(null);
        const cres = ds.api.allocate_command_buffers(ds.dev, &cb_ai, &cbs);
        if (cres != VK_SUCCESS) return mapVkErr(cres);

        const sem = try createTimelineSemaphore(ds);
        errdefer ds.api.destroy_semaphore(ds.dev, sem, null);

        self.mutex.lock();
        defer self.mutex.unlock();
        const idx = self.queues.items.len;
        self.queues.append(self.allocator, .{
            .active = true,
            .dev_idx = dev,
            .family_idx = ds.caps.compute_queue_family,
            .vk_queue = ds.compute_queue,
            .cmd_pool = pool,
            .cmd_buf = cbs[0],
            .cmd_bufs = cbs,
            .timeline_sem = sem,
        }) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = idx };
    }

    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (q.idx >= self.queues.items.len) return;
        const qs = &self.queues.items[q.idx];
        if (!qs.active) return;
        const ds = &self.devs[qs.dev_idx];
        if (ds.active) {
            _ = ds.api.queue_wait_idle(qs.vk_queue);
            if (qs.timeline_sem != VK_NULL_HANDLE) ds.api.destroy_semaphore(ds.dev, qs.timeline_sem, null);
            if (qs.cmd_pool != VK_NULL_HANDLE) ds.api.destroy_command_pool(ds.dev, qs.cmd_pool, null);
        }
        qs.active = false;
    }

    fn ensureRecording(ds: *DeviceState, qs: *QueueState) hal.Error!void {
        if (qs.recording) return;
        const slot = qs.cmd_next_slot % COMPUTE_CMD_RING;
        const prev_val = qs.cmd_vals[slot];
        if (prev_val > 0) {
            const wi: VkSemaphoreWaitInfo = .{
                .semaphoreCount = 1,
                .pSemaphores = @ptrCast(&qs.timeline_sem),
                .pValues = @ptrCast(&prev_val),
            };
            const wres = ds.api.wait_semaphores(ds.dev, &wi, hal.DEFAULT_WAIT_TIMEOUT_NS);
            if (wres != VK_SUCCESS) return mapVkErr(wres);
            qs.cmd_vals[slot] = 0;
        }
        const cb = qs.cmd_bufs[slot];
        const rres = ds.api.reset_command_buffer(cb, 0);
        if (rres != VK_SUCCESS) return mapVkErr(rres);
        const bi: VkCommandBufferBeginInfo = .{ .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        const bres = ds.api.begin_command_buffer(cb, &bi);
        if (bres != VK_SUCCESS) return mapVkErr(bres);
        qs.active_slot = slot;
        qs.cmd_buf = cb;
        qs.recording = true;
        qs.pending_ops = 0;
    }

    fn flushQueueLocked(allocator: std.mem.Allocator, ds: *DeviceState, qs: *QueueState, wait_sems: []const VkSemaphore, wait_vals: []const u64, wait_stages: []const VkPipelineStageFlags, signal: ?*hal.Signal) hal.Error!void {
        const next_val = qs.last_submitted_val + 1;
        var sig_sems: [2]VkSemaphore = undefined;
        var sig_vals: [2]u64 = undefined;
        var sig_count: u32 = 1;
        sig_sems[0] = qs.timeline_sem;
        sig_vals[0] = next_val;

        var sig_box_opt: ?*SignalBox = null;
        if (signal) |s| {
            const box = signalBox(s) orelse return error.InvalidGpu;
            sig_box_opt = box;
            sig_sems[1] = box.sem;
            sig_vals[1] = box.target + 1;
            sig_count = 2;
        }

        const xfer_wait_val = qs.pending_xfer_wait_val;
        const need_xfer_wait = xfer_wait_val > 0 and ds.transfer_timeline != VK_NULL_HANDLE;
        const extra_waits: usize = if (need_xfer_wait) 1 else 0;
        const total_waits = wait_sems.len + extra_waits;

        var stack_sems: [8]VkSemaphore = undefined;
        var stack_vals: [8]u64 = undefined;
        var stack_stages: [8]VkPipelineStageFlags = undefined;
        var heap_sems: ?[]VkSemaphore = null;
        var heap_vals: ?[]u64 = null;
        var heap_stages: ?[]VkPipelineStageFlags = null;
        defer {
            if (heap_sems) |b| allocator.free(b);
            if (heap_vals) |b| allocator.free(b);
            if (heap_stages) |b| allocator.free(b);
        }

        var eff_sems: []const VkSemaphore = wait_sems;
        var eff_vals: []const u64 = wait_vals;
        var eff_stages: []const VkPipelineStageFlags = wait_stages;
        if (need_xfer_wait) {
            var dst_sems: []VkSemaphore = undefined;
            var dst_vals: []u64 = undefined;
            var dst_stages: []VkPipelineStageFlags = undefined;
            if (total_waits <= stack_sems.len) {
                dst_sems = stack_sems[0..total_waits];
                dst_vals = stack_vals[0..total_waits];
                dst_stages = stack_stages[0..total_waits];
            } else {
                heap_sems = allocator.alloc(VkSemaphore, total_waits) catch return error.OutOfMemory;
                heap_vals = allocator.alloc(u64, total_waits) catch return error.OutOfMemory;
                heap_stages = allocator.alloc(VkPipelineStageFlags, total_waits) catch return error.OutOfMemory;
                dst_sems = heap_sems.?;
                dst_vals = heap_vals.?;
                dst_stages = heap_stages.?;
            }
            @memcpy(dst_sems[0..wait_sems.len], wait_sems);
            @memcpy(dst_vals[0..wait_vals.len], wait_vals);
            @memcpy(dst_stages[0..wait_stages.len], wait_stages);
            dst_sems[wait_sems.len] = ds.transfer_timeline;
            dst_vals[wait_vals.len] = xfer_wait_val;
            dst_stages[wait_stages.len] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            eff_sems = dst_sems;
            eff_vals = dst_vals;
            eff_stages = dst_stages;
        }

        const has_cmd = qs.recording;
        if (has_cmd) {
            const eres = ds.api.end_command_buffer(qs.cmd_buf);
            qs.recording = false;
            qs.pending_ops = 0;
            if (eres != VK_SUCCESS) return mapVkErr(eres);
        }

        const ts_si: VkTimelineSemaphoreSubmitInfo = .{
            .waitSemaphoreValueCount = @intCast(eff_vals.len),
            .pWaitSemaphoreValues = if (eff_vals.len > 0) eff_vals.ptr else null,
            .signalSemaphoreValueCount = sig_count,
            .pSignalSemaphoreValues = &sig_vals,
        };
        const si: VkSubmitInfo = .{
            .pNext = &ts_si,
            .waitSemaphoreCount = @intCast(eff_sems.len),
            .pWaitSemaphores = if (eff_sems.len > 0) eff_sems.ptr else null,
            .pWaitDstStageMask = if (eff_sems.len > 0) eff_stages.ptr else null,
            .commandBufferCount = if (has_cmd) 1 else 0,
            .pCommandBuffers = if (has_cmd) @ptrCast(&qs.cmd_buf) else null,
            .signalSemaphoreCount = sig_count,
            .pSignalSemaphores = &sig_sems,
        };
        const sres = ds.api.queue_submit(qs.vk_queue, 1, @ptrCast(&si), VK_NULL_HANDLE);
        if (sres != VK_SUCCESS) return mapVkErr(sres);
        if (sig_box_opt) |box| {
            box.target += 1;
            box.host_state = 1;
        }
        qs.last_submitted_val = next_val;
        if (need_xfer_wait) {
            qs.pending_xfer_wait_val = 0;
        }
        if (has_cmd) {
            qs.cmd_vals[qs.active_slot] = next_val;
            qs.cmd_next_slot +%= 1;
        }
    }

    fn signalBox(sig: *const hal.Signal) ?*SignalBox {
        const ptr = sig.hip_event orelse return null;
        return @ptrCast(@alignCast(ptr));
    }

    fn submitKernel(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitKernelEx(ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal, .{});
    }

    fn submitKernelEx(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();

        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
        const qs = &self.queues.items[q.idx];
        if (qs.capture_graph) |g| {
            const ka_len = kernarg_bytes.len;
            const ka_off = try g.allocKernarg(@max(ka_len, 64));
            const hp = g.kernarg_buf.host_ptr orelse return error.OutOfMemory;
            if (ka_len > 0) @memcpy(hp[ka_off..][0..ka_len], kernarg_bytes);
            g.last_ka_off = @intCast(ka_off);
            g.fallback_ops.append(g.allocator, .{ .kernel = .{
                .k = k,
                .grid = grid,
                .block = block,
                .lds_bytes = lds_bytes,
                .ka_off = @intCast(ka_off),
                .ka_len = @intCast(ka_len),
                .opts = opts,
            } }) catch return error.OutOfMemory;
            return;
        }

        const ds = &self.devs[qs.dev_idx];
        if (k.symbol_ptr >= ds.pipelines.items.len) return error.KernelNotFound;
        if (kernarg_bytes.len > ds.push_constant_size) return error.HipError;
        const pipe = &ds.pipelines.items[k.symbol_ptr];

        try ensureRecording(ds, qs);
        if (shouldEmitBarrier(opts.barrier, qs.pending_ops, qs.needs_barrier)) {
            const mb: VkMemoryBarrier = .{
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            ds.api.cmd_pipeline_barrier(
                qs.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                @ptrCast(&mb),
                0,
                null,
                0,
                null,
            );
            qs.needs_barrier = false;
        }

        ds.api.cmd_bind_pipeline(qs.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        if (kernarg_bytes.len > 0) {
            ds.api.cmd_push_constants(qs.cmd_buf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, @intCast(kernarg_bytes.len), kernarg_bytes.ptr);
        }
        ds.api.cmd_dispatch(qs.cmd_buf, grid[0], grid[1], grid[2]);
        qs.pending_ops += 1;
        qs.needs_barrier = true;

        if (signal != null or opts.flush_doorbell) {
            try flushQueueLocked(self.allocator, ds, qs, &.{}, &.{}, &.{}, signal);
        }
    }

    fn flushQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return;
        const qs = &self.queues.items[q.idx];
        if (!qs.recording) return;
        const ds = &self.devs[qs.dev_idx];
        flushQueueLocked(self.allocator, ds, qs, &.{}, &.{}, &.{}, null) catch {};
    }

    fn submitBarrier(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();

        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
        const qs = &self.queues.items[q.idx];
        if (qs.capture_graph) |g| {
            var dep_arr: [5]hal.Signal = undefined;
            const n: usize = @min(deps.len, 5);
            for (0..n) |i| dep_arr[i] = deps[i];
            g.fallback_ops.append(g.allocator, .{ .barrier = .{
                .dep_count = @intCast(n),
                .deps = dep_arr,
            } }) catch return error.OutOfMemory;
            return;
        }

        var has_host_dep = false;
        for (deps) |*d| {
            const target: u64 = if (signalBox(d)) |box| box.target else 0;
            if (loadHostSignalVal(d)) |hv| {
                if (effectiveHostWaitNeeded(target, hv)) {
                    has_host_dep = true;
                    break;
                }
            }
        }
        if (has_host_dep) {
            if (qs.recording) {
                try flushQueueLocked(self.allocator, &self.devs[qs.dev_idx], qs, &.{}, &.{}, &.{}, null);
            }
            // Release mutex while waiting on host-controlled readiness signals (e.g. PLE worker).
            self.mutex.unlock();
            var host_err: ?hal.Error = null;
            for (deps) |*d| {
                const target: u64 = if (signalBox(d)) |box| box.target else 0;
                if (loadHostSignalVal(d)) |hv| {
                    if (effectiveHostWaitNeeded(target, hv)) {
                        const hp: *volatile i64 = @ptrCast(@alignCast(@volatileCast(d.host_ptr.?)));
                        waitHostSignalZero(hp, hal.DEFAULT_WAIT_TIMEOUT_NS) catch |err| {
                            host_err = err;
                            break;
                        };
                    }
                }
            }
            self.mutex.lock();
            if (host_err) |err| return err;
            if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
            if (self.queues.items[q.idx].capture_graph != null) return error.InvalidGpu;
        }

        const qs_cur = &self.queues.items[q.idx];
        const ds = &self.devs[qs_cur.dev_idx];
        const wait_sems = self.allocator.alloc(VkSemaphore, deps.len) catch return error.OutOfMemory;
        defer self.allocator.free(wait_sems);
        const wait_vals = self.allocator.alloc(u64, deps.len) catch return error.OutOfMemory;
        defer self.allocator.free(wait_vals);
        const wait_stages = self.allocator.alloc(VkPipelineStageFlags, deps.len) catch return error.OutOfMemory;
        defer self.allocator.free(wait_stages);

        var wn: usize = 0;
        for (deps) |*d| {
            if (signalBox(d)) |box| {
                if (box.target > 0) {
                    wait_sems[wn] = box.sem;
                    wait_vals[wn] = box.target;
                    wait_stages[wn] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
                    wn += 1;
                }
            }
        }

        try ensureRecording(ds, qs_cur);
        const mb: VkMemoryBarrier = .{
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        ds.api.cmd_pipeline_barrier(
            qs_cur.cmd_buf,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0,
            1,
            @ptrCast(&mb),
            0,
            null,
            0,
            null,
        );
        qs_cur.needs_barrier = false;
        try flushQueueLocked(self.allocator, ds, qs_cur, wait_sems[0..wn], wait_vals[0..wn], wait_stages[0..wn], signal);
    }

    fn waitSignal(ctx: *anyopaque, q: hal.QueueHandle, sig: *hal.Signal, timeout_ns: u64) hal.Error!void {
        const self = fromCtx(ctx);
        const box = signalBox(sig) orelse return error.InvalidGpu;

        // Flush pending work on `q` before waiting on a timeline semaphore.
        flushQueue(ctx, q);

        const ds = &self.devs[box.dev_idx];
        if (!ds.active) return error.InvalidGpu;
        if (box.target == 0) {
            if (loadHostSignalVal(sig)) |hv| {
                if (effectiveHostWaitNeeded(0, hv)) {
                    const hp: *volatile i64 = @ptrCast(@alignCast(@volatileCast(sig.host_ptr.?)));
                    try waitHostSignalZero(hp, timeout_ns);
                }
            }
            return;
        }
        const wi: VkSemaphoreWaitInfo = .{
            .semaphoreCount = 1,
            .pSemaphores = @ptrCast(&box.sem),
            .pValues = @ptrCast(&box.target),
        };
        const res = ds.api.wait_semaphores(ds.dev, &wi, timeout_ns);
        if (res == VK_SUCCESS) {
            box.host_state = 0;
            return;
        }
        return mapVkErr(res);
    }

    fn pollSignal(ctx: *anyopaque, sig: *const hal.Signal) bool {
        const self = fromCtx(ctx);
        const box = signalBox(sig) orelse return false;
        const ds = &self.devs[box.dev_idx];
        if (!ds.active) return false;
        if (box.target == 0) {
            if (loadHostSignalVal(sig)) |hv| {
                return !effectiveHostWaitNeeded(0, hv);
            }
            return true;
        }
        var cur: u64 = 0;
        if (ds.api.get_semaphore_counter_value(ds.dev, box.sem, &cur) != VK_SUCCESS) return false;
        const done = cur >= box.target;
        if (done) box.host_state = 0;
        return done;
    }

    fn acquireTransferCmd(ds: *DeviceState) hal.Error!struct { cmd: VkCommandBuffer, slot: usize, val: u64 } {
        const slot = ds.transfer_next_slot % TRANSFER_CMD_RING;
        const prev_val = ds.transfer_vals[slot];
        if (prev_val > 0) {
            const wi: VkSemaphoreWaitInfo = .{
                .semaphoreCount = 1,
                .pSemaphores = @ptrCast(&ds.transfer_timeline),
                .pValues = @ptrCast(&prev_val),
            };
            const wres = ds.api.wait_semaphores(ds.dev, &wi, hal.DEFAULT_WAIT_TIMEOUT_NS);
            if (wres != VK_SUCCESS) return mapVkErr(wres);
            ds.transfer_vals[slot] = 0;
        }
        const cmd = ds.transfer_cmds[slot];
        const rres = ds.api.reset_command_buffer(cmd, 0);
        if (rres != VK_SUCCESS) return mapVkErr(rres);
        return .{ .cmd = cmd, .slot = slot, .val = ds.transfer_next_val };
    }

    fn collectDeviceComputeWaits(
        self: *VulkanHal,
        dev: u32,
        wait_sems: []VkSemaphore,
        wait_vals: []u64,
        wait_stages: []VkPipelineStageFlags,
    ) hal.Error!usize {
        const ds = &self.devs[dev];
        var wn: usize = 0;
        for (self.queues.items) |*qs| {
            if (!qs.active or qs.dev_idx != dev) continue;
            if (qs.recording) {
                try flushQueueLocked(self.allocator, ds, qs, &.{}, &.{}, &.{}, null);
            }
            if (qs.last_submitted_val > 0) {
                wait_sems[wn] = qs.timeline_sem;
                wait_vals[wn] = qs.last_submitted_val;
                wait_stages[wn] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                wn += 1;
            }
        }
        return wn;
    }

    fn submitCopyListInternal(
        self: *VulkanHal,
        dev: u32,
        segs: []const hal.SdmaCopySeg,
        wait_sigs: []const hal.Signal,
        extra_wait_sem: VkSemaphore,
        extra_wait_val: u64,
        order_after_device_compute: bool,
        done_sig: ?*hal.Signal,
    ) hal.Error!u64 {
        if (dev >= self.num_devs or !self.devs[dev].active) return error.InvalidGpu;
        const ds = &self.devs[dev];
        if (segs.len == 0 and done_sig == null) return 0;

        const regions = self.allocator.alloc(VkBufferCopy, segs.len) catch return error.OutOfMemory;
        defer self.allocator.free(regions);
        const src_bufs = self.allocator.alloc(VkBuffer, segs.len) catch return error.OutOfMemory;
        defer self.allocator.free(src_bufs);
        const dst_bufs = self.allocator.alloc(VkBuffer, segs.len) catch return error.OutOfMemory;
        defer self.allocator.free(dst_bufs);

        for (segs, 0..) |seg, i| {
            const s = resolveVaRange(ds.allocs.items, seg.src_va, seg.nbytes) orelse return error.InvalidGpu;
            const d = resolveVaRange(ds.allocs.items, seg.dst_va, seg.nbytes) orelse return error.InvalidGpu;
            src_bufs[i] = s.buffer;
            dst_bufs[i] = d.buffer;
            regions[i] = .{ .srcOffset = s.offset, .dstOffset = d.offset, .size = seg.nbytes };
        }

        const extra_count: usize = if (extra_wait_sem != VK_NULL_HANDLE and extra_wait_val > 0) 1 else 0;
        const dev_q_cap: usize = if (order_after_device_compute) self.queues.items.len else 0;
        const wait_cap = wait_sigs.len + extra_count + dev_q_cap;
        const wait_sems = self.allocator.alloc(VkSemaphore, wait_cap) catch return error.OutOfMemory;
        defer self.allocator.free(wait_sems);
        const wait_vals = self.allocator.alloc(u64, wait_cap) catch return error.OutOfMemory;
        defer self.allocator.free(wait_vals);
        const wait_stages = self.allocator.alloc(VkPipelineStageFlags, wait_cap) catch return error.OutOfMemory;
        defer self.allocator.free(wait_stages);

        var wn: usize = 0;
        if (order_after_device_compute) {
            wn = try self.collectDeviceComputeWaits(dev, wait_sems, wait_vals, wait_stages);
        } else if (extra_count == 1) {
            wait_sems[wn] = extra_wait_sem;
            wait_vals[wn] = extra_wait_val;
            wait_stages[wn] = VK_PIPELINE_STAGE_TRANSFER_BIT;
            wn += 1;
        }
        for (wait_sigs) |*ws| {
            if (signalBox(ws)) |box| {
                if (box.target > 0) {
                    wait_sems[wn] = box.sem;
                    wait_vals[wn] = box.target;
                    wait_stages[wn] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                    wn += 1;
                }
            }
        }

        const xfer = try acquireTransferCmd(ds);
        const bi: VkCommandBufferBeginInfo = .{ .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        const bres = ds.api.begin_command_buffer(xfer.cmd, &bi);
        if (bres != VK_SUCCESS) return mapVkErr(bres);

        for (0..segs.len) |i| {
            ds.api.cmd_copy_buffer(xfer.cmd, src_bufs[i], dst_bufs[i], 1, @ptrCast(&regions[i]));
        }
        const eres = ds.api.end_command_buffer(xfer.cmd);
        if (eres != VK_SUCCESS) return mapVkErr(eres);

        var sig_sems: [2]VkSemaphore = undefined;
        var sig_vals: [2]u64 = undefined;
        sig_sems[0] = ds.transfer_timeline;
        sig_vals[0] = xfer.val;
        var sig_count: u32 = 1;
        var done_box_opt: ?*SignalBox = null;
        if (done_sig) |ds_ptr| {
            const box = signalBox(ds_ptr) orelse return error.InvalidGpu;
            done_box_opt = box;
            sig_sems[1] = box.sem;
            sig_vals[1] = box.target + 1;
            sig_count = 2;
        }

        const ts_si: VkTimelineSemaphoreSubmitInfo = .{
            .waitSemaphoreValueCount = @intCast(wn),
            .pWaitSemaphoreValues = if (wn > 0) wait_vals.ptr else null,
            .signalSemaphoreValueCount = sig_count,
            .pSignalSemaphoreValues = &sig_vals,
        };
        const si: VkSubmitInfo = .{
            .pNext = &ts_si,
            .waitSemaphoreCount = @intCast(wn),
            .pWaitSemaphores = if (wn > 0) wait_sems.ptr else null,
            .pWaitDstStageMask = if (wn > 0) wait_stages.ptr else null,
            .commandBufferCount = 1,
            .pCommandBuffers = @ptrCast(&xfer.cmd),
            .signalSemaphoreCount = sig_count,
            .pSignalSemaphores = &sig_sems,
        };
        const sres = ds.api.queue_submit(ds.transfer_queue, 1, @ptrCast(&si), VK_NULL_HANDLE);
        if (sres != VK_SUCCESS) return mapVkErr(sres);
        if (done_box_opt) |box| {
            box.target += 1;
            box.host_state = 1;
        }
        ds.transfer_vals[xfer.slot] = xfer.val;
        ds.transfer_next_val += 1;
        ds.transfer_next_slot +%= 1;
        return xfer.val;
    }

    fn waitQueueIdleLocked(ds: *DeviceState, qs: *QueueState) hal.Error!void {
        if (qs.last_submitted_val > 0) {
            const wi: VkSemaphoreWaitInfo = .{
                .semaphoreCount = 1,
                .pSemaphores = @ptrCast(&qs.timeline_sem),
                .pValues = @ptrCast(&qs.last_submitted_val),
            };
            const wres = ds.api.wait_semaphores(ds.dev, &wi, hal.DEFAULT_WAIT_TIMEOUT_NS);
            if (wres != VK_SUCCESS) return mapVkErr(wres);
        }
        if (qs.pending_xfer_wait_val > 0 and ds.transfer_timeline != VK_NULL_HANDLE) {
            const wi: VkSemaphoreWaitInfo = .{
                .semaphoreCount = 1,
                .pSemaphores = @ptrCast(&ds.transfer_timeline),
                .pValues = @ptrCast(&qs.pending_xfer_wait_val),
            };
            const wres = ds.api.wait_semaphores(ds.dev, &wi, hal.DEFAULT_WAIT_TIMEOUT_NS);
            if (wres != VK_SUCCESS) return mapVkErr(wres);
            qs.pending_xfer_wait_val = 0;
        }
    }

    fn readDeviceBytesLocked(self: *VulkanHal, dev: u32, va: u64, dst: []u8) hal.Error!void {
        if (dst.len == 0) return;
        const ds = &self.devs[dev];
        const hit = resolveAllocRange(ds.allocs.items, va, dst.len) orelse return error.InvalidGpu;
        if (hit.entry.host_ptr) |hp| {
            @memcpy(dst, hp[@intCast(hit.offset)..][0..dst.len]);
            return;
        }
        const buf: hal.GpuBuf = .{
            .va = hit.entry.va,
            .size = hit.entry.size,
            .handle = hit.entry.buffer,
            .host_ptr = null,
            .kind = hit.entry.kind,
            .dev_idx = dev,
        };
        try self.copyViaStaging(buf, @intCast(hit.offset), dst, false);
    }

    fn submitCopyAsync(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();

        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
        const qs = &self.queues.items[q.idx];
        if (qs.capture_graph) |g| {
            g.fallback_ops.append(g.allocator, .{ .copy = .{
                .dst_va = dst_va,
                .src_va = src_va,
                .nbytes = nbytes,
            } }) catch return error.OutOfMemory;
            return;
        }
        const ds = &self.devs[qs.dev_idx];
        if (qs.recording) {
            try flushQueueLocked(self.allocator, ds, qs, &.{}, &.{}, &.{}, null);
        }
        const seg = [_]hal.SdmaCopySeg{.{ .dst_va = dst_va, .src_va = src_va, .nbytes = nbytes }};
        const xfer_val = try self.submitCopyListInternal(qs.dev_idx, &seg, &.{}, qs.timeline_sem, qs.last_submitted_val, false, signal);
        if (xfer_val > 0) {
            qs.pending_xfer_wait_val = recordQueueXferWait(qs.pending_xfer_wait_val, xfer_val);
            qs.needs_barrier = true;
        }
    }

    fn submitCopyBatchAsync(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();

        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
        const qs = &self.queues.items[q.idx];
        if (qs.capture_graph != null) return error.Unsupported;

        const ds = &self.devs[qs.dev_idx];
        if (qs.recording) {
            try flushQueueLocked(self.allocator, ds, qs, &.{}, &.{}, &.{}, null);
        }

        var count: u32 = max_descs;
        if (count_va != 0) {
            // Host must read the GPU-written count before building vkCmdCopyBuffer regions.
            try waitQueueIdleLocked(ds, qs);
            var dev_cnt: u32 = 0;
            try self.readDeviceBytesLocked(qs.dev_idx, count_va, std.mem.asBytes(&dev_cnt));
            count = @min(count, dev_cnt);
        }

        if (count == 0 or descs_va == 0) {
            if (signal != null) {
                const xfer_val = try self.submitCopyListInternal(qs.dev_idx, &.{}, &.{}, qs.timeline_sem, qs.last_submitted_val, false, signal);
                if (xfer_val > 0) {
                    qs.pending_xfer_wait_val = recordQueueXferWait(qs.pending_xfer_wait_val, xfer_val);
                    qs.needs_barrier = true;
                }
            }
            return;
        }

        const desc_bytes = std.math.mul(usize, count, @sizeOf(BlitDesc)) catch return error.OutOfMemory;
        const descs = self.allocator.alloc(BlitDesc, count) catch return error.OutOfMemory;
        defer self.allocator.free(descs);
        try self.readDeviceBytesLocked(qs.dev_idx, descs_va, std.mem.sliceAsBytes(descs)[0..desc_bytes]);

        const segs = self.allocator.alloc(hal.SdmaCopySeg, count) catch return error.OutOfMemory;
        defer self.allocator.free(segs);
        const seg_n = try packBlitDescsToSegs(descs, segs);

        if (seg_n == 0 and signal == null) return;
        const xfer_val = try self.submitCopyListInternal(qs.dev_idx, segs[0..seg_n], &.{}, qs.timeline_sem, qs.last_submitted_val, false, signal);
        if (xfer_val > 0) {
            qs.pending_xfer_wait_val = recordQueueXferWait(qs.pending_xfer_wait_val, xfer_val);
            qs.needs_barrier = true;
        }
    }

    fn copyViaStaging(self: *VulkanHal, buf: hal.GpuBuf, offset: usize, slice: []u8, to_device: bool) hal.Error!void {
        const ds = &self.devs[buf.dev_idx];
        if (offset + slice.len > buf.size) return error.InvalidGpu;
        const stage = try allocBufferRaw(ds, slice.len, .host_pinned);
        defer {
            if (stage.host_ptr != null) ds.api.unmap_memory(ds.dev, stage.memory);
            ds.api.destroy_buffer(ds.dev, stage.buffer, null);
            ds.api.free_memory(ds.dev, stage.memory, null);
        }
        const shp = stage.host_ptr orelse return error.OutOfMemory;
        if (to_device) @memcpy(shp[0..slice.len], slice);

        const target = resolveVaRange(ds.allocs.items, buf.va + offset, slice.len) orelse return error.InvalidGpu;

        // Flush pending compute queues on this device and wait on their timelines
        // so staging H2D/D2H copies cannot race with queued compute dispatches.
        const wait_cap = self.queues.items.len;
        const wait_sems = self.allocator.alloc(VkSemaphore, wait_cap) catch return error.OutOfMemory;
        defer self.allocator.free(wait_sems);
        const wait_vals = self.allocator.alloc(u64, wait_cap) catch return error.OutOfMemory;
        defer self.allocator.free(wait_vals);
        const wait_stages = self.allocator.alloc(VkPipelineStageFlags, wait_cap) catch return error.OutOfMemory;
        defer self.allocator.free(wait_stages);
        const wn = try self.collectDeviceComputeWaits(buf.dev_idx, wait_sems, wait_vals, wait_stages);

        const xfer = try acquireTransferCmd(ds);
        const bi: VkCommandBufferBeginInfo = .{ .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        if (ds.api.begin_command_buffer(xfer.cmd, &bi) != VK_SUCCESS) return error.HipError;
        const region: VkBufferCopy = if (to_device)
            .{ .srcOffset = 0, .dstOffset = target.offset, .size = slice.len }
        else
            .{ .srcOffset = target.offset, .dstOffset = 0, .size = slice.len };
        if (to_device) {
            ds.api.cmd_copy_buffer(xfer.cmd, stage.buffer, target.buffer, 1, @ptrCast(&region));
        } else {
            ds.api.cmd_copy_buffer(xfer.cmd, target.buffer, stage.buffer, 1, @ptrCast(&region));
        }
        if (ds.api.end_command_buffer(xfer.cmd) != VK_SUCCESS) return error.HipError;
        const ts_si: VkTimelineSemaphoreSubmitInfo = .{
            .waitSemaphoreValueCount = @intCast(wn),
            .pWaitSemaphoreValues = if (wn > 0) wait_vals.ptr else null,
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = @ptrCast(&xfer.val),
        };
        const si: VkSubmitInfo = .{
            .pNext = &ts_si,
            .waitSemaphoreCount = @intCast(wn),
            .pWaitSemaphores = if (wn > 0) wait_sems.ptr else null,
            .pWaitDstStageMask = if (wn > 0) wait_stages.ptr else null,
            .commandBufferCount = 1,
            .pCommandBuffers = @ptrCast(&xfer.cmd),
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = @ptrCast(&ds.transfer_timeline),
        };
        const sres = ds.api.queue_submit(ds.transfer_queue, 1, @ptrCast(&si), VK_NULL_HANDLE);
        if (sres != VK_SUCCESS) return mapVkErr(sres);
        ds.transfer_vals[xfer.slot] = xfer.val;
        ds.transfer_next_val += 1;
        ds.transfer_next_slot +%= 1;
        const wres = ds.api.queue_wait_idle(ds.transfer_queue);
        if (wres != VK_SUCCESS) return mapVkErr(wres);
        ds.transfer_vals[xfer.slot] = 0;
        if (to_device) {
            for (self.queues.items) |*qs| {
                if (qs.active and qs.dev_idx == buf.dev_idx) {
                    qs.needs_barrier = true;
                }
            }
        }
        if (!to_device) @memcpy(slice, shp[0..slice.len]);
    }

    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        const self = fromCtx(ctx);
        if (buf.dev_idx >= self.num_devs or !self.devs[buf.dev_idx].active) return error.InvalidGpu;
        if (src.len == 0) return;
        if (buf.host_ptr) |hp| {
            if (offset + src.len > buf.size) return error.InvalidGpu;
            @memcpy(hp[offset..][0..src.len], src);
            return;
        }
        self.mutex.lock();
        defer self.mutex.unlock();
        try self.copyViaStaging(buf, offset, @constCast(src), true);
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        const self = fromCtx(ctx);
        if (buf.dev_idx >= self.num_devs or !self.devs[buf.dev_idx].active) return error.InvalidGpu;
        if (dst.len == 0) return;
        if (buf.host_ptr) |hp| {
            if (offset + dst.len > buf.size) return error.InvalidGpu;
            @memcpy(dst, hp[offset..][0..dst.len]);
            return;
        }
        self.mutex.lock();
        defer self.mutex.unlock();
        try self.copyViaStaging(buf, offset, dst, false);
    }

    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or !self.devs[dev].active) return error.InvalidGpu;
        const ds = &self.devs[dev];
        const sem = try createTimelineSemaphore(ds);
        errdefer ds.api.destroy_semaphore(ds.dev, sem, null);

        const box = self.allocator.create(SignalBox) catch return error.OutOfMemory;
        errdefer self.allocator.destroy(box);
        box.* = .{ .dev_idx = dev, .sem = sem, .target = 0, .host_state = 0 };

        self.mutex.lock();
        defer self.mutex.unlock();
        ds.signals.append(self.allocator, box) catch return error.OutOfMemory;

        return .{
            .handle_va = @intFromPtr(box),
            .host_ptr = @ptrCast(&box.host_state),
            .hip_event = box,
        };
    }

    fn freeSignal(ctx: *anyopaque, dev: u32, sig: hal.Signal) void {
        const self = fromCtx(ctx);
        const box = signalBox(&sig) orelse return;
        if (dev >= self.num_devs or !self.devs[dev].active) return;
        self.mutex.lock();
        defer self.mutex.unlock();
        const ds = &self.devs[dev];
        for (ds.signals.items, 0..) |sb, i| {
            if (sb == box) {
                ds.api.destroy_semaphore(ds.dev, sb.sem, null);
                self.allocator.destroy(sb);
                _ = ds.signals.swapRemove(i);
                return;
            }
        }
    }

    fn simdCount(ctx: *anyopaque, dev: u32) u32 {
        return fromCtx(ctx).buildGpuInfo(dev).simd_count;
    }

    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return hal.VULKAN_GFX_TARGET;
    }

    fn gpuInfo(ctx: *anyopaque, dev: u32) hal.GpuInfo {
        return fromCtx(ctx).buildGpuInfo(dev);
    }

    fn beginGraphCapture(ctx: *anyopaque, q: hal.QueueHandle, graph: *hal.AqlGraph) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
        graph.reset();
        graph.uses_fallback_replay = true;
        self.queues.items[q.idx].capture_graph = graph;
    }

    fn endGraphCapture(ctx: *anyopaque, q: hal.QueueHandle) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (q.idx >= self.queues.items.len) return error.InvalidGpu;
        self.queues.items[q.idx].capture_graph = null;
    }

    fn isCapturingQueue(ctx: *anyopaque, q: hal.QueueHandle) bool {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (q.idx >= self.queues.items.len) return false;
        return self.queues.items[q.idx].capture_graph != null;
    }

    fn replayGraph(ctx: *anyopaque, q: hal.QueueHandle, graph: *const hal.AqlGraph, signal: ?*hal.Signal) hal.Error!void {
        const hp = graph.kernarg_buf.host_ptr orelse return error.InvalidGpu;
        const ops = graph.fallback_ops.items;
        if (ops.len == 0) {
            if (signal != null) try submitBarrier(ctx, q, &.{}, signal);
            return;
        }
        for (ops, 0..) |op, i| {
            const sig: ?*hal.Signal = if (i + 1 == ops.len) signal else null;
            switch (op) {
                .kernel => |ko| try submitKernelEx(ctx, q, ko.k, ko.grid, ko.block, ko.lds_bytes, hp[ko.ka_off..][0..ko.ka_len], sig, ko.opts),
                .barrier => |bo| try submitBarrier(ctx, q, bo.deps[0..bo.dep_count], sig),
                .copy => |co| try submitCopyAsync(ctx, q, co.dst_va, co.src_va, co.nbytes, sig),
            }
        }
    }

    fn resolveKernelName(ctx: *anyopaque, dev: u32, symbol_ptr: u64) []const u8 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or !self.devs[dev].active) return "";
        const ds = &self.devs[dev];
        if (symbol_ptr >= ds.pipelines.items.len) return "";
        return ds.pipelines.items[symbol_ptr].name;
    }

    fn sdmaSupported(ctx: *anyopaque, dev: u32, _: hal.SdmaLane) bool {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or !self.devs[dev].active) return false;
        return self.devs[dev].caps.has_dedicated_transfer_queue;
    }

    fn submitSdmaCopyList(
        ctx: *anyopaque,
        dev: u32,
        segs: []const hal.SdmaCopySeg,
        wait_sigs: []const hal.Signal,
        done_sig: ?*hal.Signal,
        _: hal.SdmaCopyOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        self.mutex.lock();
        defer self.mutex.unlock();
        _ = try self.submitCopyListInternal(dev, segs, wait_sigs, VK_NULL_HANDLE, 0, true, done_sig);
    }

    /// Loads and validates a combined `hix2-kir-vulkan-bundle/1` SPIR-V 1.6 module
    /// + JSON manifest into one `VkShaderModule` and per-kernel `VkComputePipeline`
    /// handles backed by `ds.pipeline_cache` and exact `push_const_range_bytes`.
    /// Caller must call `bundle.deinit()` before `self.halHandle().deinit()`.
    pub fn loadKirTier1Bundle(
        self: *VulkanHal,
        dev: u32,
        manifest_json: []const u8,
        spv_bytes: []const u8,
    ) !KirTier1Bundle {
        if (dev >= self.num_devs or !self.devs[dev].active) return error.InvalidGpu;

        var manifest = try parseKirBundleManifest(self.allocator, manifest_json);
        errdefer manifest.deinit(self.allocator);

        const ds = &self.devs[dev];
        try validateKirBundleForDevice(
            &manifest,
            spv_bytes,
            ds.caps.api_version,
            ds.caps.max_push_constants_size,
            ds.caps.max_compute_shared_mem_size,
        );

        const aligned = try self.allocator.alignedAlloc(u32, .@"4", spv_bytes.len / 4);
        defer self.allocator.free(aligned);
        @memcpy(std.mem.sliceAsBytes(aligned), spv_bytes);

        const sci: VkShaderModuleCreateInfo = .{
            .codeSize = spv_bytes.len,
            .pCode = aligned.ptr,
        };
        var shader_module: VkShaderModule = VK_NULL_HANDLE;
        const sres = ds.api.create_shader_module(ds.dev, &sci, null, &shader_module);
        if (sres != VK_SUCCESS) return mapVkErr(sres);
        errdefer ds.api.destroy_shader_module(ds.dev, shader_module, null);

        var pipelines = try self.allocator.alloc(KirBundlePipeline, manifest.entries.len);
        var built_count: usize = 0;
        errdefer {
            for (pipelines[0..built_count]) |p| {
                ds.api.destroy_pipeline(ds.dev, p.pipeline, null);
                ds.api.destroy_pipeline_layout(ds.dev, p.layout, null);
            }
            self.allocator.free(pipelines);
        }

        self.mutex.lock();
        defer self.mutex.unlock();

        for (manifest.entries, 0..) |entry, i| {
            const pc_range: VkPushConstantRange = .{
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .offset = 0,
                .size = entry.push_const_range_bytes,
            };
            const pl_ci: VkPipelineLayoutCreateInfo = .{
                .pushConstantRangeCount = if (entry.push_const_range_bytes > 0) 1 else 0,
                .pPushConstantRanges = if (entry.push_const_range_bytes > 0) @ptrCast(&pc_range) else null,
            };
            var layout: VkPipelineLayout = VK_NULL_HANDLE;
            const lres = ds.api.create_pipeline_layout(ds.dev, &pl_ci, null, &layout);
            if (lres != VK_SUCCESS) return mapVkErr(lres);
            errdefer ds.api.destroy_pipeline_layout(ds.dev, layout, null);

            var name_z_buf: [128]u8 = undefined;
            if (entry.name.len + 1 > name_z_buf.len) return error.InvalidKirManifest;
            @memcpy(name_z_buf[0..entry.name.len], entry.name);
            name_z_buf[entry.name.len] = 0;
            const name_z: [*:0]const u8 = @ptrCast(&name_z_buf[0]);

            var req_sg: VkPipelineShaderStageRequiredSubgroupSizeCreateInfo = .{
                .requiredSubgroupSize = FORCED_SUBGROUP_SIZE,
            };
            const stage: VkPipelineShaderStageCreateInfo = .{
                .pNext = if (ds.caps.force_wave32) &req_sg else null,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = shader_module,
                .pName = name_z,
            };
            const cp_ci: VkComputePipelineCreateInfo = .{
                .stage = stage,
                .layout = layout,
            };
            var pipeline: VkPipeline = VK_NULL_HANDLE;
            const pres = ds.api.create_compute_pipelines(ds.dev, ds.pipeline_cache, 1, @ptrCast(&cp_ci), null, @ptrCast(&pipeline));
            if (pres != VK_SUCCESS) return mapVkErr(pres);

            pipelines[i] = .{
                .name = entry.name,
                .pipeline = pipeline,
                .layout = layout,
                .block_threads = entry.block_threads,
                .lds_bytes = entry.lds_bytes,
                .bda_pointer_params = entry.bda_pointer_params,
                .scalar_params = entry.scalar_params,
                .push_const_bytes = entry.push_const_bytes,
                .push_const_range_bytes = entry.push_const_range_bytes,
            };
            built_count += 1;
        }

        return .{
            .vk = self,
            .dev = dev,
            .allocator = self.allocator,
            .manifest = manifest,
            .shader_module = shader_module,
            .pipelines = pipelines,
        };
    }

    /// Dispatches a compiled `KirBundlePipeline` using BDA `PushConstant` arguments.
    /// Zero-pads `push_const_bytes` up to `pipe.push_const_range_bytes` when needed,
    /// emits a compute memory barrier before and after dispatch, and flushes/signals
    /// when `done_sig` is non-null.
    pub fn dispatchKirKernel(
        self: *VulkanHal,
        q: hal.QueueHandle,
        pipe: *const KirBundlePipeline,
        grid: [3]u32,
        push_const_bytes: []const u8,
        done_sig: ?*hal.Signal,
    ) !void {
        if (pipe.pipeline == VK_NULL_HANDLE or pipe.layout == VK_NULL_HANDLE) return error.KernelNotFound;
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return error.InvalidKirDispatchGrid;
        if (push_const_bytes.len > pipe.push_const_range_bytes or pipe.push_const_range_bytes > 256) {
            return error.InvalidKirPushConstLayout;
        }

        self.mutex.lock();
        defer self.mutex.unlock();

        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].active) return error.InvalidGpu;
        const qs = &self.queues.items[q.idx];
        const ds = &self.devs[qs.dev_idx];
        if (pipe.push_const_range_bytes > ds.caps.max_push_constants_size) return error.KirPushConstTooLarge;

        try ensureRecording(ds, qs);
        if (shouldEmitBarrier(true, qs.pending_ops, qs.needs_barrier)) {
            const mb: VkMemoryBarrier = .{
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            ds.api.cmd_pipeline_barrier(
                qs.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                @ptrCast(&mb),
                0,
                null,
                0,
                null,
            );
            qs.needs_barrier = false;
        }

        var padded: [256]u8 = @splat(0);
        if (push_const_bytes.len > 0) @memcpy(padded[0..push_const_bytes.len], push_const_bytes);

        ds.api.cmd_bind_pipeline(qs.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        if (pipe.push_const_range_bytes > 0) {
            ds.api.cmd_push_constants(
                qs.cmd_buf,
                pipe.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                pipe.push_const_range_bytes,
                @ptrCast(&padded[0]),
            );
        }
        ds.api.cmd_dispatch(qs.cmd_buf, grid[0], grid[1], grid[2]);
        qs.pending_ops += 1;
        qs.needs_barrier = true;

        if (done_sig != null) {
            try flushQueueLocked(self.allocator, ds, qs, &.{}, &.{}, &.{}, done_sig);
        }
    }
};

// ---------------------------------------------------------------------------
// Zero-ROCm `hix2-kir` Tier 1 Vulkan bundle manifest & pipeline registry
// ---------------------------------------------------------------------------

pub const KIR_BUNDLE_FORMAT = "hix2-kir-vulkan-bundle/1";
pub const KIR_TIER1_EXPECTED_COUNT: usize = 43;

pub const KirBundleError = error{
    InvalidKirManifest,
    UnsupportedKirWaveSize,
    DuplicateKirKernelName,
    InvalidKirPushConstLayout,
    InvalidKirSpirv,
    KirPushConstTooLarge,
    KirSharedMemTooLarge,
};

pub const KirBundleEntry = struct {
    name: []u8,
    group: []u8,
    block_threads: u32,
    lds_bytes: u32,
    num_params: u32,
    bda_pointer_params: u32,
    scalar_params: u32,
    push_const_bytes: u32,
    push_const_range_bytes: u32,
};

pub const KirBundleManifest = struct {
    wave_size: u32,
    entries: []KirBundleEntry,

    pub fn deinit(self: *KirBundleManifest, allocator: std.mem.Allocator) void {
        for (self.entries) |e| {
            allocator.free(e.name);
            allocator.free(e.group);
        }
        allocator.free(self.entries);
        self.entries = &.{};
    }

    pub fn find(self: *const KirBundleManifest, name: []const u8) ?*const KirBundleEntry {
        for (self.entries) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }
};

pub const KirBundlePipeline = struct {
    name: []const u8,
    pipeline: VkPipeline,
    layout: VkPipelineLayout,
    block_threads: u32,
    lds_bytes: u32,
    bda_pointer_params: u32,
    scalar_params: u32,
    push_const_bytes: u32,
    push_const_range_bytes: u32,
};

pub const KirTier1Bundle = struct {
    vk: *VulkanHal,
    dev: u32,
    allocator: std.mem.Allocator,
    manifest: KirBundleManifest,
    shader_module: VkShaderModule,
    pipelines: []KirBundlePipeline,

    pub fn find(self: *const KirTier1Bundle, name: []const u8) ?*const KirBundlePipeline {
        for (self.pipelines) |*p| {
            if (std.mem.eql(u8, p.name, name)) return p;
        }
        return null;
    }

    pub fn verifyHandles(self: *const KirTier1Bundle) bool {
        if (self.shader_module == VK_NULL_HANDLE or self.pipelines.len == 0) return false;
        for (self.pipelines) |p| {
            if (p.pipeline == VK_NULL_HANDLE or p.layout == VK_NULL_HANDLE) return false;
        }
        return true;
    }

    pub fn deinit(self: *KirTier1Bundle) void {
        if (self.dev < self.vk.num_devs and self.vk.devs[self.dev].active) {
            const ds = &self.vk.devs[self.dev];
            self.vk.mutex.lock();
            for (self.pipelines) |p| {
                if (p.pipeline != VK_NULL_HANDLE) ds.api.destroy_pipeline(ds.dev, p.pipeline, null);
                if (p.layout != VK_NULL_HANDLE) ds.api.destroy_pipeline_layout(ds.dev, p.layout, null);
            }
            if (self.shader_module != VK_NULL_HANDLE) ds.api.destroy_shader_module(ds.dev, self.shader_module, null);
            self.vk.mutex.unlock();
        }
        self.allocator.free(self.pipelines);
        self.pipelines = &.{};
        self.shader_module = VK_NULL_HANDLE;
        self.manifest.deinit(self.allocator);
    }
};

fn isValidKirIdent(name: []const u8) bool {
    if (name.len == 0 or name.len >= 128) return false;
    for (name, 0..) |ch, i| {
        const is_alpha = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or ch == '_';
        const is_digit = ch >= '0' and ch <= '9';
        if (i == 0 and !is_alpha) return false;
        if (!is_alpha and !is_digit) return false;
    }
    return true;
}

fn jsonObjGetU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const val = obj.get(key) orelse return null;
    if (val != .integer) return null;
    if (val.integer < 0 or val.integer > std.math.maxInt(u32)) return null;
    return @intCast(val.integer);
}

fn jsonObjGetStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    if (val != .string) return null;
    return val.string;
}

/// Parses and strictly validates a `hix2-kir-vulkan-bundle/1` JSON manifest
/// emitted by `tools/kir/ir/vulkan_bundle.zig`.
pub fn parseKirBundleManifest(
    allocator: std.mem.Allocator,
    json_bytes: []const u8,
) (std.mem.Allocator.Error || KirBundleError)!KirBundleManifest {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidKirManifest,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidKirManifest;
    const root = parsed.value.object;

    const fmt = jsonObjGetStr(root, "format") orelse return error.InvalidKirManifest;
    if (!std.mem.eql(u8, fmt, KIR_BUNDLE_FORMAT)) return error.InvalidKirManifest;

    const wave_size = jsonObjGetU32(root, "wave_size") orelse return error.InvalidKirManifest;
    if (wave_size != FORCED_SUBGROUP_SIZE) return error.UnsupportedKirWaveSize;

    const kernel_count = jsonObjGetU32(root, "kernel_count") orelse return error.InvalidKirManifest;
    const kernels_val = root.get("kernels") orelse return error.InvalidKirManifest;
    if (kernels_val != .array) return error.InvalidKirManifest;
    const items = kernels_val.array.items;
    if (items.len == 0 or items.len != kernel_count) return error.InvalidKirManifest;

    var entries = try allocator.alloc(KirBundleEntry, items.len);
    var filled: usize = 0;
    errdefer {
        for (entries[0..filled]) |e| {
            allocator.free(e.name);
            allocator.free(e.group);
        }
        allocator.free(entries);
    }

    for (items, 0..) |item, i| {
        if (item != .object) return error.InvalidKirManifest;
        const obj = item.object;

        const name = jsonObjGetStr(obj, "name") orelse return error.InvalidKirManifest;
        const group = jsonObjGetStr(obj, "group") orelse return error.InvalidKirManifest;
        if (!isValidKirIdent(name) or group.len == 0) return error.InvalidKirManifest;

        for (entries[0..filled]) |prev| {
            if (std.mem.eql(u8, prev.name, name)) return error.DuplicateKirKernelName;
        }

        const block_threads = jsonObjGetU32(obj, "block_threads") orelse return error.InvalidKirManifest;
        if (block_threads == 0 or (block_threads % FORCED_SUBGROUP_SIZE) != 0) return error.UnsupportedKirWaveSize;

        const lds_bytes = jsonObjGetU32(obj, "lds_bytes") orelse return error.InvalidKirManifest;
        const num_params = jsonObjGetU32(obj, "num_params") orelse return error.InvalidKirManifest;
        const bda_ptr_params = jsonObjGetU32(obj, "bda_pointer_params") orelse return error.InvalidKirManifest;
        const scalar_params = jsonObjGetU32(obj, "scalar_params") orelse return error.InvalidKirManifest;
        const push_const_bytes = jsonObjGetU32(obj, "push_const_bytes") orelse return error.InvalidKirManifest;
        const push_const_range_bytes = jsonObjGetU32(obj, "push_const_range_bytes") orelse return error.InvalidKirManifest;

        // Enforce exact `emit_spirv.zig` BDA PushConstant accounting invariants.
        const sum_params = std.math.add(u32, bda_ptr_params, scalar_params) catch return error.InvalidKirPushConstLayout;
        if (num_params != sum_params) return error.InvalidKirPushConstLayout;
        const ptr_min = std.math.mul(u32, bda_ptr_params, 8) catch return error.InvalidKirPushConstLayout;
        const sc_min = std.math.mul(u32, scalar_params, 2) catch return error.InvalidKirPushConstLayout;
        const min_bytes = std.math.add(u32, ptr_min, sc_min) catch return error.InvalidKirPushConstLayout;
        if (push_const_bytes < min_bytes or push_const_bytes > std.math.maxInt(u32) - 3) return error.InvalidKirPushConstLayout;
        const aligned_pc = std.mem.alignForward(u32, push_const_bytes, 4);
        if (push_const_range_bytes != aligned_pc) return error.InvalidKirPushConstLayout;

        const name_dup = try allocator.dupe(u8, name);
        errdefer allocator.free(name_dup);
        const group_dup = try allocator.dupe(u8, group);
        entries[i] = .{
            .name = name_dup,
            .group = group_dup,
            .block_threads = block_threads,
            .lds_bytes = lds_bytes,
            .num_params = num_params,
            .bda_pointer_params = bda_ptr_params,
            .scalar_params = scalar_params,
            .push_const_bytes = push_const_bytes,
            .push_const_range_bytes = push_const_range_bytes,
        };
        filled += 1;
    }

    return .{ .wave_size = wave_size, .entries = entries };
}

/// Validates that a parsed `hix2-kir` bundle fits a target Vulkan device's limits.
pub fn validateKirBundleForDevice(
    manifest: *const KirBundleManifest,
    spv_bytes: []const u8,
    api_version: u32,
    max_push_constants_size: u32,
    max_compute_shared_mem_size: u32,
) KirBundleError!void {
    if (!isSpirvVersionSupported(spv_bytes, api_version)) return error.InvalidKirSpirv;
    for (manifest.entries) |e| {
        if (e.push_const_range_bytes > max_push_constants_size) return error.KirPushConstTooLarge;
        if (e.lds_bytes > max_compute_shared_mem_size) return error.KirSharedMemTooLarge;
    }
}

/// Standalone smoke helper for live Mesa RADV / Vulkan bring-up: creates a
/// `VulkanHal`, loads all pipelines described by `(manifest_json, spv_bytes)`,
/// verifies every pipeline/layout handle is non-null, and tears down cleanly.
/// Returns `error.VulkanUnavailable` cleanly on hosts without a Vulkan ICD.
pub fn runKirTier1BundleSmoke(
    allocator: std.mem.Allocator,
    manifest_json: []const u8,
    spv_bytes: []const u8,
) !usize {
    const vk = try VulkanHal.create(allocator);
    defer vk.halHandle().deinit();
    _ = try vk.halHandle().initDevices(&.{});
    var bundle = try vk.loadKirTier1Bundle(0, manifest_json, spv_bytes);
    defer bundle.deinit();
    if (!bundle.verifyHandles()) return error.InvalidKirSpirv;
    return bundle.pipelines.len;
}

// ---------------------------------------------------------------------------
// BDA `PushConstant` packer, dispatch grid helper & Tier 1 parity runner
// ---------------------------------------------------------------------------

pub const KirDispatchError = error{
    KirPushConstOverflow,
    InvalidKirDispatchGrid,
    KirParityMismatch,
};

/// Exact `emit_spirv.zig` BDA `PushConstant` byte packer (little-endian):
///   - pointers: align 8, size 8 (`u64` `PhysicalStorageBuffer` address)
///   - `.f16` scalars: align 2, size 2
///   - `.f32` / `.u32` / `.i32` scalars: align 4, size 4
pub const KirPushConstBuilder = struct {
    buf: [256]u8 = @splat(0),
    len: usize = 0,

    pub fn init() KirPushConstBuilder {
        return .{};
    }

    pub fn addPtr(self: *KirPushConstBuilder, va: u64) KirDispatchError!void {
        const off = std.mem.alignForward(usize, self.len, 8);
        if (off + 8 > self.buf.len) return error.KirPushConstOverflow;
        std.mem.writeInt(u64, self.buf[off..][0..8], va, .little);
        self.len = off + 8;
    }

    pub fn addF16Bits(self: *KirPushConstBuilder, bits: u16) KirDispatchError!void {
        const off = std.mem.alignForward(usize, self.len, 2);
        if (off + 2 > self.buf.len) return error.KirPushConstOverflow;
        std.mem.writeInt(u16, self.buf[off..][0..2], bits, .little);
        self.len = off + 2;
    }

    pub fn addU32(self: *KirPushConstBuilder, v: u32) KirDispatchError!void {
        const off = std.mem.alignForward(usize, self.len, 4);
        if (off + 4 > self.buf.len) return error.KirPushConstOverflow;
        std.mem.writeInt(u32, self.buf[off..][0..4], v, .little);
        self.len = off + 4;
    }

    pub fn addI32(self: *KirPushConstBuilder, v: i32) KirDispatchError!void {
        return self.addU32(@bitCast(v));
    }

    pub fn addF32(self: *KirPushConstBuilder, v: f32) KirDispatchError!void {
        return self.addU32(@bitCast(v));
    }

    /// Returns a 4-byte-aligned zero-padded slice ready for `vkCmdPushConstants`.
    pub fn slicePadded4(self: *const KirPushConstBuilder) KirDispatchError![]const u8 {
        const padded = std.mem.alignForward(usize, self.len, 4);
        if (padded > self.buf.len) return error.KirPushConstOverflow;
        return self.buf[0..padded];
    }
};

pub fn computeKirGrid(elems: u32, block_threads: u32) (KirBundleError || KirDispatchError)![3]u32 {
    if (block_threads == 0 or (block_threads % FORCED_SUBGROUP_SIZE) != 0) return error.UnsupportedKirWaveSize;
    if (elems == 0) return error.InvalidKirDispatchGrid;
    const gx = (elems - 1) / block_threads + 1;
    return .{ gx, 1, 1 };
}

pub fn f16BitsToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

pub fn cpuRefRmsNormF16(x: []const u16, w: []const u16, out: []u16, hidden: usize, eps: f32) void {
    std.debug.assert(hidden > 0 and x.len == out.len and w.len == hidden and (x.len % hidden) == 0);
    const rows = x.len / hidden;
    for (0..rows) |r| {
        const base = r * hidden;
        var sq: f32 = 0.0;
        for (0..hidden) |i| {
            const v = f16BitsToF32(x[base + i]);
            sq += v * v;
        }
        const inv_rms: f32 = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(hidden)) + eps);
        for (0..hidden) |i| {
            const y = (f16BitsToF32(x[base + i]) * inv_rms) * f16BitsToF32(w[i]);
            out[base + i] = f32ToF16Bits(y);
        }
    }
}

pub fn cpuRefSiluMulF16(gate: []const u16, up: []const u16, out: []u16) void {
    std.debug.assert(gate.len == up.len and up.len == out.len);
    for (gate, up, out) |gb, ub, *ob| {
        const g = f16BitsToF32(gb);
        const u = f16BitsToF32(ub);
        const silu = g / (1.0 + @exp(-g));
        ob.* = f32ToF16Bits(silu * u);
    }
}

pub fn cpuRefFwht128SignF16(x: []const u16, y: []u16, col_off: u32, seed: u32) void {
    const hash_mul: u32 = 2654435761;
    const inv_sqrt128: f32 = 0.08838834764831845;
    std.debug.assert(x.len == y.len and (x.len % 128) == 0);
    const num_tiles = x.len / 128;
    for (0..num_tiles) |t| {
        const base = t * 128;
        var tmp: [128]f32 = undefined;
        for (0..128) |j| {
            const g_col: u32 = col_off + @as(u32, @intCast(base + j));
            const h = (seed ^ g_col) *% hash_mul;
            const v = f16BitsToF32(x[base + j]);
            tmp[j] = if ((h & 0x8000_0000) != 0) -v else v;
        }
        var stride: usize = 1;
        while (stride < 128) : (stride <<= 1) {
            var i: usize = 0;
            while (i < 128) : (i += stride << 1) {
                for (0..stride) |k| {
                    const a = tmp[i + k];
                    const b = tmp[i + k + stride];
                    tmp[i + k] = a + b;
                    tmp[i + k + stride] = a - b;
                }
            }
        }
        for (0..128) |j| {
            y[base + j] = f32ToF16Bits(tmp[j] * inv_sqrt128);
        }
    }
}

pub fn cpuRefHi2V7Dot4GemvF16(
    w_i8x4: []const u32,
    x_i8x4: []const u32,
    w_scale: []const u16,
    x_scale: f32,
    out: []u16,
    n_out: usize,
    k_words: usize,
) void {
    std.debug.assert(w_i8x4.len == n_out * k_words and x_i8x4.len == k_words);
    std.debug.assert(w_scale.len == n_out and out.len == n_out);
    for (0..n_out) |row| {
        var acc: i32 = 0;
        const base = row * k_words;
        for (0..k_words) |k| {
            const ww = w_i8x4[base + k];
            const xw = x_i8x4[k];
            inline for (0..4) |bi| {
                const shift: u5 = @intCast(bi * 8);
                const wb: i8 = @bitCast(@as(u8, @truncate(ww >> shift)));
                const xb: i8 = @bitCast(@as(u8, @truncate(xw >> shift)));
                acc += @as(i32, wb) * @as(i32, xb);
            }
        }
        const sc = f16BitsToF32(w_scale[row]) * x_scale;
        out[row] = f32ToF16Bits(@as(f32, @floatFromInt(acc)) * sc);
    }
}

fn maxAbsErrF16(got: []const u16, ref: []const u16) f32 {
    var mx: f32 = 0.0;
    for (got, ref) |gb, rb| {
        const d = @abs(f16BitsToF32(gb) - f16BitsToF32(rb));
        if (d > mx) mx = d;
    }
    return mx;
}

pub const KirParitySummary = struct {
    checked_kernels: u32 = 0,
    rms_norm_max_err: f32 = 0.0,
    silu_mul_max_err: f32 = 0.0,
    fwht128_max_err: f32 = 0.0,
    dot4_gemv_max_err: f32 = 0.0,
};

/// Opt-in live Vulkan 1.3 dispatch parity runner for 4 core Tier 1 `hix2-kir` kernels:
/// `rms_norm_f16`, `silu_mul_f16`, `fwht128_sign_f16`, and `hi2_v7_dot4_gemv_f16`.
/// Returns `error.VulkanUnavailable` cleanly on hosts without a Vulkan ICD.
pub fn runKirTier1DispatchParity(
    allocator: std.mem.Allocator,
    manifest_json: []const u8,
    spv_bytes: []const u8,
    max_abs_tol: f32,
) !KirParitySummary {
    const vk = try VulkanHal.create(allocator);
    defer vk.halHandle().deinit();
    const h = vk.halHandle();
    _ = try h.initDevices(&.{});

    var bundle = try vk.loadKirTier1Bundle(0, manifest_json, spv_bytes);
    defer bundle.deinit();

    const q = try h.createQueue(0, .normal);
    defer h.destroyQueue(q);

    var summary: KirParitySummary = .{};

    // 1. rms_norm_f16 (2 rows x 128)
    {
        const pipe = bundle.find("rms_norm_f16") orelse return error.KernelNotFound;
        const hidden: u32 = 128;
        const n_rows: u32 = 2;
        const eps: f32 = 1.0e-5;
        var hx: [256]u16 = undefined;
        var hw: [128]u16 = undefined;
        var href: [256]u16 = undefined;
        var hgot: [256]u16 = undefined;
        for (0..256) |i| hx[i] = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.125);
        for (0..128) |i| hw[i] = f32ToF16Bits(0.75 + @as(f32, @floatFromInt(i % 7)) * 0.05);
        cpuRefRmsNormF16(&hx, &hw, &href, hidden, eps);

        const bx = try h.allocMem(0, @sizeOf(@TypeOf(hx)), .device_cached);
        defer h.freeMem(bx);
        const bw = try h.allocMem(0, @sizeOf(@TypeOf(hw)), .device_cached);
        defer h.freeMem(bw);
        const bo = try h.allocMem(0, @sizeOf(@TypeOf(hgot)), .device_cached);
        defer h.freeMem(bo);
        try h.copyH2D(bx, 0, std.mem.sliceAsBytes(&hx));
        try h.copyH2D(bw, 0, std.mem.sliceAsBytes(&hw));

        var pc = KirPushConstBuilder.init();
        try pc.addPtr(bx.va);
        try pc.addPtr(bw.va);
        try pc.addPtr(bo.va);
        try pc.addU32(hidden);
        try pc.addF32(eps);
        var sig = try h.allocSignal(0);
        defer h.freeSignal(0, sig);
        try vk.dispatchKirKernel(q, pipe, .{ n_rows, 1, 1 }, try pc.slicePadded4(), &sig);
        try h.waitSignal(q, &sig, 5_000_000_000);
        try h.copyD2H(std.mem.sliceAsBytes(&hgot), bo, 0);
        summary.rms_norm_max_err = maxAbsErrF16(&hgot, &href);
        if (summary.rms_norm_max_err > max_abs_tol) return error.KirParityMismatch;
        summary.checked_kernels += 1;
    }

    // 2. silu_mul_f16 (256 elems)
    {
        const pipe = bundle.find("silu_mul_f16") orelse return error.KernelNotFound;
        const n: u32 = 256;
        var hg: [256]u16 = undefined;
        var hu: [256]u16 = undefined;
        var href: [256]u16 = undefined;
        var hgot: [256]u16 = undefined;
        for (0..256) |i| {
            hg[i] = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.25);
            hu[i] = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.15);
        }
        cpuRefSiluMulF16(&hg, &hu, &href);

        const bg = try h.allocMem(0, @sizeOf(@TypeOf(hg)), .device_cached);
        defer h.freeMem(bg);
        const bu = try h.allocMem(0, @sizeOf(@TypeOf(hu)), .device_cached);
        defer h.freeMem(bu);
        const bo = try h.allocMem(0, @sizeOf(@TypeOf(hgot)), .device_cached);
        defer h.freeMem(bo);
        try h.copyH2D(bg, 0, std.mem.sliceAsBytes(&hg));
        try h.copyH2D(bu, 0, std.mem.sliceAsBytes(&hu));

        var pc = KirPushConstBuilder.init();
        try pc.addPtr(bg.va);
        try pc.addPtr(bu.va);
        try pc.addPtr(bo.va);
        try pc.addU32(n);
        var sig = try h.allocSignal(0);
        defer h.freeSignal(0, sig);
        try vk.dispatchKirKernel(q, pipe, try computeKirGrid(n, pipe.block_threads), try pc.slicePadded4(), &sig);
        try h.waitSignal(q, &sig, 5_000_000_000);
        try h.copyD2H(std.mem.sliceAsBytes(&hgot), bo, 0);
        summary.silu_mul_max_err = maxAbsErrF16(&hgot, &href);
        if (summary.silu_mul_max_err > max_abs_tol) return error.KirParityMismatch;
        summary.checked_kernels += 1;
    }

    // 3. fwht128_sign_f16 (2 tiles x 128)
    {
        const pipe = bundle.find("fwht128_sign_f16") orelse return error.KernelNotFound;
        const num_tiles: u32 = 2;
        const col_off: u32 = 16;
        const seed: u32 = 0x1234_5678;
        var hx: [256]u16 = undefined;
        var href: [256]u16 = undefined;
        var hgot: [256]u16 = undefined;
        for (0..256) |i| hx[i] = f32ToF16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.25);
        cpuRefFwht128SignF16(&hx, &href, col_off, seed);

        const bx = try h.allocMem(0, @sizeOf(@TypeOf(hx)), .device_cached);
        defer h.freeMem(bx);
        const by = try h.allocMem(0, @sizeOf(@TypeOf(hgot)), .device_cached);
        defer h.freeMem(by);
        try h.copyH2D(bx, 0, std.mem.sliceAsBytes(&hx));

        var pc = KirPushConstBuilder.init();
        try pc.addPtr(bx.va);
        try pc.addPtr(by.va);
        try pc.addU32(num_tiles);
        try pc.addU32(col_off);
        try pc.addU32(seed);
        var sig = try h.allocSignal(0);
        defer h.freeSignal(0, sig);
        try vk.dispatchKirKernel(q, pipe, .{ num_tiles, 1, 1 }, try pc.slicePadded4(), &sig);
        try h.waitSignal(q, &sig, 5_000_000_000);
        try h.copyD2H(std.mem.sliceAsBytes(&hgot), by, 0);
        summary.fwht128_max_err = maxAbsErrF16(&hgot, &href);
        if (summary.fwht128_max_err > max_abs_tol) return error.KirParityMismatch;
        summary.checked_kernels += 1;
    }

    // 4. hi2_v7_dot4_gemv_f16 (4 rows x 32 u32 words = 128 INT8 elems)
    {
        const pipe = bundle.find("hi2_v7_dot4_gemv_f16") orelse return error.KernelNotFound;
        const n_out: u32 = 4;
        const k_words: u32 = 32;
        var hw: [128]u32 = undefined;
        var hx: [32]u32 = undefined;
        var hws: [4]u16 = undefined;
        const hxs = [1]f32{0.03125};
        var href: [4]u16 = undefined;
        var hgot: [4]u16 = undefined;
        for (0..128) |i| {
            const b0: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 13)) - 6)));
            const b1: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + 3) % 11)) - 5)));
            const b2: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + 7) % 9)) - 4)));
            const b3: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + 1) % 7)) - 3)));
            hw[i] = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
        }
        for (0..32) |i| {
            const b0: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i % 9)) - 4)));
            const b1: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + 2) % 7)) - 3)));
            const b2: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + 4) % 11)) - 5)));
            const b3: u8 = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + 5) % 13)) - 6)));
            hx[i] = @as(u32, b0) | (@as(u32, b1) << 8) | (@as(u32, b2) << 16) | (@as(u32, b3) << 24);
        }
        for (0..4) |i| hws[i] = f32ToF16Bits(0.25 + @as(f32, @floatFromInt(i)) * 0.125);
        cpuRefHi2V7Dot4GemvF16(&hw, &hx, &hws, hxs[0], &href, n_out, k_words);

        const bw = try h.allocMem(0, @sizeOf(@TypeOf(hw)), .device_cached);
        defer h.freeMem(bw);
        const bx = try h.allocMem(0, @sizeOf(@TypeOf(hx)), .device_cached);
        defer h.freeMem(bx);
        const bws = try h.allocMem(0, @sizeOf(@TypeOf(hws)), .device_cached);
        defer h.freeMem(bws);
        const bxs = try h.allocMem(0, @sizeOf(@TypeOf(hxs)), .device_cached);
        defer h.freeMem(bxs);
        const bo = try h.allocMem(0, @sizeOf(@TypeOf(hgot)), .device_cached);
        defer h.freeMem(bo);
        try h.copyH2D(bw, 0, std.mem.sliceAsBytes(&hw));
        try h.copyH2D(bx, 0, std.mem.sliceAsBytes(&hx));
        try h.copyH2D(bws, 0, std.mem.sliceAsBytes(&hws));
        try h.copyH2D(bxs, 0, std.mem.sliceAsBytes(&hxs));

        var pc = KirPushConstBuilder.init();
        try pc.addPtr(bw.va);
        try pc.addPtr(bx.va);
        try pc.addPtr(bws.va);
        try pc.addPtr(bxs.va);
        try pc.addPtr(bo.va);
        try pc.addU32(k_words);
        try pc.addU32(n_out);
        var sig = try h.allocSignal(0);
        defer h.freeSignal(0, sig);
        try vk.dispatchKirKernel(q, pipe, .{ n_out, 1, 1 }, try pc.slicePadded4(), &sig);
        try h.waitSignal(q, &sig, 5_000_000_000);
        try h.copyD2H(std.mem.sliceAsBytes(&hgot), bo, 0);
        summary.dot4_gemv_max_err = maxAbsErrF16(&hgot, &href);
        if (summary.dot4_gemv_max_err > max_abs_tol) return error.KirParityMismatch;
        summary.checked_kernels += 1;
    }

    return summary;
}

// ---------------------------------------------------------------------------
// ABI & CPU-only unit tests (zero ICD / GPU required)
// ---------------------------------------------------------------------------

test "Vulkan 64-bit struct ABI sizes and offsets match Khronos vulkan_core.h" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(VkApplicationInfo));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(VkInstanceCreateInfo));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(VkDeviceQueueCreateInfo));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(VkDeviceCreateInfo));
    try std.testing.expectEqual(@as(usize, 504), @sizeOf(VkPhysicalDeviceLimits));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(VkPhysicalDeviceSparseProperties));
    try std.testing.expectEqual(@as(usize, 824), @sizeOf(VkPhysicalDeviceProperties));
    try std.testing.expectEqual(@as(usize, 296), @offsetOf(VkPhysicalDeviceProperties, "limits"));
    try std.testing.expectEqual(@as(usize, 276), @offsetOf(VkPhysicalDeviceProperties, "pipelineCacheUUID"));
    try std.testing.expectEqual(@as(usize, 800), @offsetOf(VkPhysicalDeviceProperties, "sparseProperties"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(VkPhysicalDeviceLimits, "maxPushConstantsSize"));
    try std.testing.expectEqual(@as(usize, 216), @offsetOf(VkPhysicalDeviceLimits, "maxComputeSharedMemorySize"));
    try std.testing.expectEqual(@as(usize, 232), @offsetOf(VkPhysicalDeviceLimits, "maxComputeWorkGroupInvocations"));
    try std.testing.expectEqual(@as(usize, 424), @offsetOf(VkPhysicalDeviceLimits, "timestampPeriod"));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(VkMemoryType));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(VkMemoryHeap));
    try std.testing.expectEqual(@as(usize, 520), @sizeOf(VkPhysicalDeviceMemoryProperties));
    try std.testing.expectEqual(@as(usize, 260), @offsetOf(VkPhysicalDeviceMemoryProperties, "memoryHeapCount"));
    try std.testing.expectEqual(@as(usize, 264), @offsetOf(VkPhysicalDeviceMemoryProperties, "memoryHeaps"));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkQueueFamilyProperties));
    try std.testing.expectEqual(@as(usize, 260), @sizeOf(VkExtensionProperties));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkMemoryRequirements));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(VkBufferCreateInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkMemoryAllocateInfo));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkMemoryAllocateFlagsInfo));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkBufferDeviceAddressInfo));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(VkShaderModuleCreateInfo));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(VkPipelineShaderStageCreateInfo));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkPipelineShaderStageRequiredSubgroupSizeCreateInfo));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(VkPushConstantRange));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(VkPipelineLayoutCreateInfo));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(VkComputePipelineCreateInfo));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(VkPipelineCacheCreateInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkPipelineCacheHeaderVersionOne));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkCommandPoolCreateInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkCommandBufferAllocateInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkCommandBufferBeginInfo));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkBufferCopy));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkMemoryBarrier));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(VkSubmitInfo));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkSemaphoreCreateInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkSemaphoreTypeCreateInfo));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(VkTimelineSemaphoreSubmitInfo));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(VkSemaphoreWaitInfo));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkSemaphoreSignalInfo));
    try std.testing.expectEqual(@as(usize, 220), @sizeOf(VkPhysicalDeviceFeatures));
    try std.testing.expectEqual(@as(usize, 240), @sizeOf(VkPhysicalDeviceFeatures2));
    try std.testing.expectEqual(@as(usize, 840), @sizeOf(VkPhysicalDeviceProperties2));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkPhysicalDeviceBufferDeviceAddressFeatures));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkPhysicalDeviceShaderFloat16Int8Features));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkPhysicalDeviceShaderIntegerDotProductFeatures));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkPhysicalDeviceCooperativeMatrixFeaturesKHR));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkPhysicalDeviceSubgroupSizeControlFeatures));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkPhysicalDeviceSubgroupProperties));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(VkPhysicalDeviceSubgroupSizeControlProperties));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(VkPhysicalDeviceTimelineSemaphoreFeatures));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(VkPhysicalDeviceVulkan11Features));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(VkPhysicalDeviceVulkan11Features, "storageBuffer16BitAccess"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(VkPhysicalDeviceVulkan11Features, "storagePushConstant16"));
    try std.testing.expectEqual(@as(usize, 208), @sizeOf(VkPhysicalDeviceVulkan12Features));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(VkPhysicalDeviceVulkan12Features, "shaderFloat16"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(VkPhysicalDeviceVulkan12Features, "shaderInt8"));
    try std.testing.expectEqual(@as(usize, 140), @offsetOf(VkPhysicalDeviceVulkan12Features, "scalarBlockLayout"));
    try std.testing.expectEqual(@as(usize, 164), @offsetOf(VkPhysicalDeviceVulkan12Features, "timelineSemaphore"));
    try std.testing.expectEqual(@as(usize, 168), @offsetOf(VkPhysicalDeviceVulkan12Features, "bufferDeviceAddress"));
    try std.testing.expectEqual(@as(usize, 180), @offsetOf(VkPhysicalDeviceVulkan12Features, "vulkanMemoryModel"));
    try std.testing.expectEqual(@as(usize, 184), @offsetOf(VkPhysicalDeviceVulkan12Features, "vulkanMemoryModelDeviceScope"));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(VkPhysicalDeviceVulkan13Features));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(VkPhysicalDeviceVulkan13Features, "subgroupSizeControl"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(VkPhysicalDeviceVulkan13Features, "computeFullSubgroups"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(VkPhysicalDeviceVulkan13Features, "shaderIntegerDotProduct"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(VkPhysicalDeviceVulkan13Features, "maintenance4"));
}

test "selectQueueFamilies prefers compute-only and dedicated transfer DMA family" {
    const props = [_]VkQueueFamilyProperties{
        .{ .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, .queueCount = 1, .timestampValidBits = 64, .minImageTransferGranularity = .{ .width = 1, .height = 1, .depth = 1 } },
        .{ .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, .queueCount = 4, .timestampValidBits = 64, .minImageTransferGranularity = .{ .width = 1, .height = 1, .depth = 1 } },
        .{ .queueFlags = VK_QUEUE_TRANSFER_BIT, .queueCount = 2, .timestampValidBits = 64, .minImageTransferGranularity = .{ .width = 1, .height = 1, .depth = 1 } },
    };
    const sel = selectQueueFamilies(&props).?;
    try std.testing.expectEqual(@as(u32, 1), sel.compute);
    try std.testing.expectEqual(@as(u32, 2), sel.transfer);
    try std.testing.expect(sel.dedicated_transfer);

    const unified = [_]VkQueueFamilyProperties{
        .{ .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, .queueCount = 1, .timestampValidBits = 64, .minImageTransferGranularity = .{ .width = 1, .height = 1, .depth = 1 } },
    };
    const usel = selectQueueFamilies(&unified).?;
    try std.testing.expectEqual(@as(u32, 0), usel.compute);
    try std.testing.expectEqual(@as(u32, 0), usel.transfer);
    try std.testing.expect(!usel.dedicated_transfer);

    const none = [_]VkQueueFamilyProperties{
        .{ .queueFlags = VK_QUEUE_TRANSFER_BIT, .queueCount = 1, .timestampValidBits = 64, .minImageTransferGranularity = .{ .width = 1, .height = 1, .depth = 1 } },
    };
    try std.testing.expectEqual(@as(?QueueFamilies, null), selectQueueFamilies(&none));
}

test "canForceWave32, memory selection, and device ranking" {
    const r_ctrl = resolveSubgroupRange(32, 64, 64);
    try std.testing.expectEqual(@as(u32, 32), r_ctrl.min);
    try std.testing.expectEqual(@as(u32, 64), r_ctrl.max);
    const r_core = resolveSubgroupRange(0, 0, 64);
    try std.testing.expectEqual(@as(u32, 64), r_core.min);
    try std.testing.expectEqual(@as(u32, 64), r_core.max);
    const r_fb = resolveSubgroupRange(0, 0, 0);
    try std.testing.expectEqual(@as(u32, 0), r_fb.min);
    try std.testing.expectEqual(@as(u32, 0), r_fb.max);
    try std.testing.expect(isWave32Supported(true, 32, 64));
    try std.testing.expect(isWave32Supported(false, 32, 32));
    try std.testing.expect(!isWave32Supported(false, 64, 64));
    try std.testing.expect(!isWave32Supported(false, 32, 64));
    try std.testing.expect(!isWave32Supported(false, 0, 0));
    try std.testing.expect(isWorkgroupSizeSupported(256, .{ 256, 1, 1 }));
    try std.testing.expect(!isWorkgroupSizeSupported(128, .{ 128, 1, 1 }));
    try std.testing.expect(!isWorkgroupSizeSupported(256, .{ 128, 2, 1 }));
    const zcaps: VulkanCaps = .{ .min_subgroup_size = 0, .force_wave32 = false };
    try std.testing.expectEqual(@as(u32, 32), effectiveWaveSize(&zcaps));

    try std.testing.expect(canForceWave32(true, 32, 64, VK_SHADER_STAGE_COMPUTE_BIT));
    try std.testing.expect(!shouldEmitBarrier(true, 0, false));
    try std.testing.expect(shouldEmitBarrier(true, 1, false));
    try std.testing.expect(shouldEmitBarrier(true, 0, true));
    try std.testing.expect(!shouldEmitBarrier(false, 2, true));
    try std.testing.expect(!canForceWave32(false, 32, 64, VK_SHADER_STAGE_COMPUTE_BIT));
    try std.testing.expect(!canForceWave32(true, 64, 64, VK_SHADER_STAGE_COMPUTE_BIT));
    try std.testing.expect(!canForceWave32(true, 32, 64, 0));
    try std.testing.expect(deviceTypeRank(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) > deviceTypeRank(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU));
    try std.testing.expect(deviceTypeRank(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) > deviceTypeRank(VK_PHYSICAL_DEVICE_TYPE_CPU));

    var mp: VkPhysicalDeviceMemoryProperties = std.mem.zeroes(VkPhysicalDeviceMemoryProperties);
    mp.memoryTypeCount = 3;
    mp.memoryTypes[0] = .{ .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, .heapIndex = 0 };
    mp.memoryTypes[1] = .{ .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, .heapIndex = 1 };
    mp.memoryTypes[2] = .{ .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, .heapIndex = 1 };
    mp.memoryHeapCount = 2;
    mp.memoryHeaps[0] = .{ .size = 32 * 1024 * 1024 * 1024, .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    mp.memoryHeaps[1] = .{ .size = 64 * 1024 * 1024 * 1024, .flags = 0 };

    const dev_t = memPropertyTargets(.device_cached);
    try std.testing.expectEqual(@as(?u32, 0), findMemoryTypeIndex(&mp, 0b111, dev_t.preferred, dev_t.fallback, dev_t.allow_any));
    const host_t = memPropertyTargets(.host_pinned);
    try std.testing.expectEqual(@as(?u32, 2), findMemoryTypeIndex(&mp, 0b111, host_t.preferred, host_t.fallback, host_t.allow_any));
    try std.testing.expectEqual(@as(?u32, 1), findMemoryTypeIndex(&mp, 0b011, host_t.preferred, host_t.fallback, host_t.allow_any));
    try std.testing.expectEqual(@as(?u32, null), findMemoryTypeIndex(&mp, 0b001, host_t.preferred, host_t.fallback, host_t.allow_any));
    // Non-coherent HOST_VISIBLE memory must be rejected for host-mapped allocations.
    var nc_mp: VkPhysicalDeviceMemoryProperties = std.mem.zeroes(VkPhysicalDeviceMemoryProperties);
    nc_mp.memoryTypeCount = 1;
    nc_mp.memoryTypes[0] = .{ .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, .heapIndex = 0 };
    try std.testing.expectEqual(@as(?u32, null), findMemoryTypeIndex(&nc_mp, 0b1, host_t.preferred, host_t.fallback, host_t.allow_any));
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024 * 1024), deviceLocalHeapBytes(&mp));
}

test "resolveVaRange, isValidSpirv, and pipeline cache header validation" {
    const entries = [_]AllocEntry{
        .{ .va = 0x1000_0000, .size = 4096, .buffer = 11, .memory = 101, .host_ptr = null, .kind = .device_cached, .dev_idx = 0 },
        .{ .va = 0x2000_0000, .size = 8192, .buffer = 22, .memory = 202, .host_ptr = null, .kind = .device_cached, .dev_idx = 0 },
    };
    const hit = resolveVaRange(&entries, 0x2000_0100, 256).?;
    try std.testing.expectEqual(@as(VkBuffer, 22), hit.buffer);
    try std.testing.expectEqual(@as(VkDeviceSize, 0x100), hit.offset);
    try std.testing.expectEqual(@as(?VaLookup, null), resolveVaRange(&entries, 0x1000_0f80, 256));
    try std.testing.expectEqual(@as(?VaLookup, null), resolveVaRange(&entries, std.math.maxInt(u64) - 8, 16));

    var spv: [20]u8 = @splat(0);
    std.mem.writeInt(u32, spv[0..4], SPIRV_MAGIC, .little);
    std.mem.writeInt(u32, spv[4..8], 0x0001_0500, .little);
    try std.testing.expect(isValidSpirv(&spv));
    try std.testing.expect(isSpirvVersionSupported(&spv, VK_API_VERSION_1_2));
    try std.testing.expect(isSpirvVersionSupported(&spv, VK_API_VERSION_1_3));
    std.mem.writeInt(u32, spv[4..8], 0x0001_0600, .little);
    try std.testing.expect(!isSpirvVersionSupported(&spv, VK_API_VERSION_1_2));
    try std.testing.expect(isSpirvVersionSupported(&spv, VK_API_VERSION_1_3));
    try std.testing.expect(!isValidSpirv(spv[0..19]));
    var elf_hdr: [20]u8 = @splat(0);
    @memcpy(elf_hdr[0..4], "\x7fELF");
    try std.testing.expect(!isValidSpirv(&elf_hdr));

    const uuid = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var cache_buf: [40]u8 = @splat(0);
    std.mem.writeInt(u32, cache_buf[0..4], 32, .little);
    std.mem.writeInt(u32, cache_buf[4..8], VK_PIPELINE_CACHE_HEADER_VERSION_ONE, .little);
    std.mem.writeInt(u32, cache_buf[8..12], 0x1002, .little);
    std.mem.writeInt(u32, cache_buf[12..16], 0x73a1, .little);
    @memcpy(cache_buf[16..32], &uuid);
    try std.testing.expect(isValidPipelineCacheHeader(&cache_buf, 0x1002, 0x73a1, uuid));
    try std.testing.expect(!isValidPipelineCacheHeader(&cache_buf, 0x10de, 0x73a1, uuid));
    try std.testing.expect(!isValidPipelineCacheHeader(cache_buf[0..16], 0x1002, 0x73a1, uuid));

    var fname_buf: [128]u8 = undefined;
    const fname = try pipelineCacheFileName(&fname_buf, 0x1002, 0x73a1, 0x00010002, uuid);
    try std.testing.expectEqualStrings("vk-1002-73a1-00010002-0102030405060708090a0b0c0d0e0f10.bin", fname);
}

test "push constant size gate, BlitDesc packing, and transfer wait tracking" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(BlitDesc));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(BlitDesc, "dst_va"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(BlitDesc, "src_va"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(BlitDesc, "nbytes"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(BlitDesc, "flags"));

    try std.testing.expect(!isPushConstantSizeSupported(128));
    try std.testing.expect(!isPushConstantSizeSupported(152));
    try std.testing.expect(!isPushConstantSizeSupported(224));
    try std.testing.expect(isPushConstantSizeSupported(256));
    try std.testing.expect(isPushConstantSizeSupported(512));

    try std.testing.expectEqual(@as(u64, 5), recordQueueXferWait(0, 5));
    try std.testing.expectEqual(@as(u64, 5), recordQueueXferWait(5, 3));
    try std.testing.expectEqual(@as(u64, 9), recordQueueXferWait(5, 9));

    try std.testing.expectEqual(VK_API_VERSION_1_2, negotiatedApiVersion(VK_API_VERSION_1_2, VK_API_VERSION_1_3));
    try std.testing.expectEqual(VK_API_VERSION_1_2, negotiatedApiVersion(VK_API_VERSION_1_3, VK_API_VERSION_1_2));
    try std.testing.expectEqual(VK_API_VERSION_1_3, negotiatedApiVersion(VK_API_VERSION_1_3, VK_API_VERSION_1_3));
    try std.testing.expect(effectiveHostWaitNeeded(0, 1));
    try std.testing.expect(!effectiveHostWaitNeeded(0, 0));
    try std.testing.expect(!effectiveHostWaitNeeded(1, 1));
    var host_flag: i64 = 0;
    try waitHostSignalZero(&host_flag, 1_000_000);
    host_flag = 1;
    try std.testing.expectError(error.Timeout, waitHostSignalZero(&host_flag, 100_000));

    const descs = [_]BlitDesc{
        .{ .dst_va = 0x2000, .src_va = 0x1000, .nbytes = 64, .flags = 0 },
        .{ .dst_va = 0x4000, .src_va = 0x3000, .nbytes = 0, .flags = 0 },
        .{ .dst_va = 0x6000, .src_va = 0x5000, .nbytes = 128, .flags = 0 },
    };
    var segs: [3]hal.SdmaCopySeg = undefined;
    const n = try packBlitDescsToSegs(&descs, &segs);
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqual(@as(u64, 0x2000), segs[0].dst_va);
    try std.testing.expectEqual(@as(u64, 0x1000), segs[0].src_va);
    try std.testing.expectEqual(@as(usize, 64), segs[0].nbytes);
    try std.testing.expectEqual(@as(u64, 0x6000), segs[1].dst_va);
    try std.testing.expectEqual(@as(usize, 128), segs[1].nbytes);

    var tiny: [2]hal.SdmaCopySeg = undefined;
    try std.testing.expectError(error.OutOfMemory, packBlitDescsToSegs(&descs, &tiny));
}

test "VulkanHal.create returns VulkanUnavailable cleanly when no Vulkan ICD is installed" {
    if (VulkanHal.create(std.testing.allocator)) |vh| {
        vh.halHandle().deinit();
    } else |err| {
        try std.testing.expectEqual(error.VulkanUnavailable, err);
    }
}

test "KirTier1Bundle manifest parsing, BDA PushConstant validation, and device limits" {
    const allocator = std.testing.allocator;
    const valid_json =
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":3,"kernels":[
        \\{"name":"rms_norm_f16","group":"shared_ops","block_threads":256,"lds_bytes":32,"num_params":5,"bda_pointer_params":3,"scalar_params":2,"push_const_bytes":32,"push_const_range_bytes":32},
        \\{"name":"fitq2_dot4_gemm_f16","group":"tier1_k3c","block_threads":128,"lds_bytes":128,"num_params":8,"bda_pointer_params":5,"scalar_params":3,"push_const_bytes":52,"push_const_range_bytes":52},
        \\{"name":"hy41_mla_scale_norm_f16","group":"model_other","block_threads":256,"lds_bytes":1056,"num_params":10,"bda_pointer_params":3,"scalar_params":7,"push_const_bytes":52,"push_const_range_bytes":52}
        \\]}
    ;

    var m = try parseKirBundleManifest(allocator, valid_json);
    defer m.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 32), m.wave_size);
    try std.testing.expectEqual(@as(usize, 3), m.entries.len);
    const rms = m.find("rms_norm_f16") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 32), rms.push_const_range_bytes);
    try std.testing.expectEqual(@as(u32, 3), rms.bda_pointer_params);
    try std.testing.expectEqual(@as(u32, 2), rms.scalar_params);
    try std.testing.expect(m.find("missing_kernel") == null);

    // Valid SPIR-V 1.6 header passes on Vulkan 1.3 and rejects Vulkan 1.2.
    var spv16: [20]u8 = @splat(0);
    std.mem.writeInt(u32, spv16[0..4], SPIRV_MAGIC, .little);
    std.mem.writeInt(u32, spv16[4..8], 0x0001_0600, .little);
    try validateKirBundleForDevice(&m, &spv16, VK_API_VERSION_1_3, 256, 32 * 1024);
    try std.testing.expectError(error.InvalidKirSpirv, validateKirBundleForDevice(&m, &spv16, VK_API_VERSION_1_2, 256, 32 * 1024));
    try std.testing.expectError(error.KirPushConstTooLarge, validateKirBundleForDevice(&m, &spv16, VK_API_VERSION_1_3, 48, 32 * 1024));
    try std.testing.expectError(error.KirSharedMemTooLarge, validateKirBundleForDevice(&m, &spv16, VK_API_VERSION_1_3, 256, 512));

    // Reject wrong format, wrong wave_size, count mismatch, duplicate name, bad PushConstant layout.
    try std.testing.expectError(error.InvalidKirManifest, parseKirBundleManifest(allocator,
        \\{"format":"wrong/1","wave_size":32,"kernel_count":0,"kernels":[]}
    ));
    try std.testing.expectError(error.UnsupportedKirWaveSize, parseKirBundleManifest(allocator,
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":64,"kernel_count":0,"kernels":[]}
    ));
    try std.testing.expectError(error.InvalidKirManifest, parseKirBundleManifest(allocator,
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":2,"kernels":[{"name":"a","group":"g","block_threads":32,"lds_bytes":0,"num_params":1,"bda_pointer_params":1,"scalar_params":0,"push_const_bytes":8,"push_const_range_bytes":8}]}
    ));
    try std.testing.expectError(error.DuplicateKirKernelName, parseKirBundleManifest(allocator,
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":2,"kernels":[{"name":"a","group":"g","block_threads":32,"lds_bytes":0,"num_params":1,"bda_pointer_params":1,"scalar_params":0,"push_const_bytes":8,"push_const_range_bytes":8},{"name":"a","group":"g","block_threads":32,"lds_bytes":0,"num_params":1,"bda_pointer_params":1,"scalar_params":0,"push_const_bytes":8,"push_const_range_bytes":8}]}
    ));
    try std.testing.expectError(error.InvalidKirPushConstLayout, parseKirBundleManifest(allocator,
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":1,"kernels":[{"name":"a","group":"g","block_threads":32,"lds_bytes":0,"num_params":2,"bda_pointer_params":1,"scalar_params":1,"push_const_bytes":4,"push_const_range_bytes":4}]}
    ));
    try std.testing.expectError(error.InvalidKirPushConstLayout, parseKirBundleManifest(allocator,
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":1,"kernels":[{"name":"a","group":"g","block_threads":32,"lds_bytes":0,"num_params":2,"bda_pointer_params":1,"scalar_params":1,"push_const_bytes":10,"push_const_range_bytes":10}]}
    ));
    // Reject values that would overflow alignForward(u32, push_const_bytes, 4).
    try std.testing.expectError(error.InvalidKirPushConstLayout, parseKirBundleManifest(allocator,
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":1,"kernels":[{"name":"a","group":"g","block_threads":32,"lds_bytes":0,"num_params":2,"bda_pointer_params":1,"scalar_params":1,"push_const_bytes":4294967294,"push_const_range_bytes":4294967294}]}
    ));

    // Smoke helper handles hosts without a Vulkan ICD/device (and invalid SPIR-V) cleanly.
    if (runKirTier1BundleSmoke(allocator, valid_json, spv16[0..16])) |_| {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err == error.VulkanUnavailable or err == error.InvalidKirSpirv);
    }
}

test "KirPushConstBuilder, computeKirGrid, CPU reference helpers, and parity fallback" {
    // 1. Exact `emit_spirv.zig` BDA PushConstant packing:
    //    ptr@0 (+8) -> f16@8 (+2) -> align8 ptr@16 (+8) -> f32@24 (+4) -> u32@28 (+4) -> i32@32 (+4) = 36B.
    var pc = KirPushConstBuilder.init();
    try pc.addPtr(0x0102_0304_0506_0708);
    try pc.addF16Bits(0x3C00);
    try pc.addPtr(0x1122_3344_5566_7788);
    try pc.addF32(1.5);
    try pc.addU32(42);
    try pc.addI32(-7);
    try std.testing.expectEqual(@as(usize, 36), pc.len);
    const bytes = try pc.slicePadded4();
    try std.testing.expectEqual(@as(usize, 36), bytes.len);
    try std.testing.expectEqual(@as(u64, 0x0102_0304_0506_0708), std.mem.readInt(u64, bytes[0..8], .little));
    try std.testing.expectEqual(@as(u16, 0x3C00), std.mem.readInt(u16, bytes[8..10], .little));
    try std.testing.expectEqual(@as(u64, 0x1122_3344_5566_7788), std.mem.readInt(u64, bytes[16..24], .little));
    try std.testing.expectEqual(@as(f32, 1.5), @as(f32, @bitCast(std.mem.readInt(u32, bytes[24..28], .little))));
    try std.testing.expectEqual(@as(u32, 42), std.mem.readInt(u32, bytes[28..32], .little));
    try std.testing.expectEqual(@as(i32, -7), std.mem.readInt(i32, bytes[32..36], .little));

    // Overflow rejection (> 256B).
    var full = KirPushConstBuilder.init();
    for (0..32) |_| try full.addPtr(0);
    try std.testing.expectError(error.KirPushConstOverflow, full.addU32(1));

    // 2. Dispatch grid helper.
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, try computeKirGrid(1, 256));
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, try computeKirGrid(256, 256));
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, try computeKirGrid(257, 256));
    try std.testing.expectError(error.InvalidKirDispatchGrid, computeKirGrid(0, 256));
    try std.testing.expectError(error.UnsupportedKirWaveSize, computeKirGrid(64, 48));

    // 3. CPU reference sanity checks (rms_norm, silu_mul, fwht128 involution, dot4_gemv).
    const hx = [_]u16{ f32ToF16Bits(2.0), f32ToF16Bits(2.0), f32ToF16Bits(2.0), f32ToF16Bits(2.0) };
    const hw = [_]u16{ f32ToF16Bits(1.0), f32ToF16Bits(2.0), f32ToF16Bits(0.5), f32ToF16Bits(1.0) };
    var hr: [4]u16 = undefined;
    cpuRefRmsNormF16(&hx, &hw, &hr, 4, 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), f16BitsToF32(hr[0]), 1.0e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), f16BitsToF32(hr[1]), 1.0e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), f16BitsToF32(hr[2]), 1.0e-3);

    var hs: [4]u16 = undefined;
    cpuRefSiluMulF16(&[_]u16{ f32ToF16Bits(0.0), f32ToF16Bits(0.0), f32ToF16Bits(0.0), f32ToF16Bits(0.0) }, &hw, &hs);
    for (hs) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), f16BitsToF32(v), 1.0e-4);

    // Unsigned (zero-seed? No: FWHT-128 is orthogonal -> L2 norm preserved!).
    var fw_in: [128]u16 = undefined;
    var fw_out: [128]u16 = undefined;
    var norm_in: f32 = 0.0;
    var norm_out: f32 = 0.0;
    for (0..128) |i| {
        const v = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.25;
        fw_in[i] = f32ToF16Bits(v);
        norm_in += v * v;
    }
    cpuRefFwht128SignF16(&fw_in, &fw_out, 0, 0xCAFE_BABE);
    for (fw_out) |ob| {
        const v = f16BitsToF32(ob);
        norm_out += v * v;
    }
    try std.testing.expectApproxEqAbs(norm_in, norm_out, 0.15);

    // Signed INT8x4 dot4 GEMV: [1, -2, 3, -4] . [2, 3, 4, 5] = 2 - 6 + 12 - 20 = -12.
    const w_word: u32 = @as(u32, @as(u8, @bitCast(@as(i8, 1)))) |
        (@as(u32, @as(u8, @bitCast(@as(i8, -2)))) << 8) |
        (@as(u32, @as(u8, @bitCast(@as(i8, 3)))) << 16) |
        (@as(u32, @as(u8, @bitCast(@as(i8, -4)))) << 24);
    const x_word: u32 = 2 | (3 << 8) | (4 << 16) | (5 << 24);
    var gout: [1]u16 = undefined;
    cpuRefHi2V7Dot4GemvF16(&.{w_word}, &.{x_word}, &.{f32ToF16Bits(0.5)}, 0.5, &gout, 1, 1);
    try std.testing.expectApproxEqAbs(@as(f32, -3.0), f16BitsToF32(gout[0]), 1.0e-3);

    // 4. Parity runner degrades cleanly without a Vulkan ICD/device (and rejects invalid SPIR-V).
    const valid_json =
        \\{"format":"hix2-kir-vulkan-bundle/1","wave_size":32,"kernel_count":1,"kernels":[{"name":"silu_mul_f16","group":"shared_ops","block_threads":256,"lds_bytes":0,"num_params":4,"bda_pointer_params":3,"scalar_params":1,"push_const_bytes":28,"push_const_range_bytes":28}]}
    ;
    var spv16: [20]u8 = @splat(0);
    std.mem.writeInt(u32, spv16[0..4], SPIRV_MAGIC, .little);
    std.mem.writeInt(u32, spv16[4..8], 0x0001_0600, .little);
    if (runKirTier1DispatchParity(std.testing.allocator, valid_json, spv16[0..16], 1.0e-2)) |_| {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err == error.VulkanUnavailable or err == error.InvalidKirSpirv or err == error.KernelNotFound);
    }
}
