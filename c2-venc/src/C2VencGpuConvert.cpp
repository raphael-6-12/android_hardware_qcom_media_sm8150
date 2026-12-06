/*
 * See C2VencGpuConvert.h.
 */

#include "C2VencGpuConvert.h"

#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-heap.h>
#include <sys/types.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <android/hardware_buffer.h>
#include <log/log.h>
#include <vndk/hardware_buffer.h>
#include <gralloc_priv.h>

#include "C2VencGpuConvert.spv.h"

#undef LOG_TAG
#define LOG_TAG "C2VencGpuConvert"

// drm_fourcc.h values; the vendor sysroot does not ship the header.
#ifndef DRM_FORMAT_MOD_LINEAR
#define DRM_FORMAT_MOD_LINEAR 0ULL
#endif
#ifndef DRM_FORMAT_MOD_QCOM_COMPRESSED
#define DRM_FORMAT_MOD_QCOM_COMPRESSED ((0x05ULL << 56) | 1ULL)
#endif

namespace android {

namespace {

// Live source buffers come from a small producer queue; keep a few imports.
constexpr size_t kSrcCacheSize = 8;
constexpr uint32_t kGroup = 8;  // local_size in the shader

struct Push {
    int32_t dstW, dstH;
    uint32_t yStride, uvOffset, uvStride;
};

#define VK_CHECK(x)                             \
    do {                                        \
        VkResult r_ = (x);                      \
        if (r_ != VK_SUCCESS) {                 \
            ALOGE("%s failed: %d", #x, r_);     \
            return false;                       \
        }                                       \
    } while (0)

int allocDmaBuf(size_t len) {
    int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap < 0) return -1;
    struct dma_heap_allocation_data a = {};
    a.len = len;
    a.fd_flags = O_RDWR | O_CLOEXEC;
    const int r = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &a);
    close(heap);
    return r < 0 ? -1 : (int)a.fd;
}

int32_t memType(VkPhysicalDevice phys, uint32_t bits) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (bits & (1u << i)) return (int32_t)i;
    }
    return -1;
}

}  // namespace

bool C2VencGpuConvert::probe() {
    C2VencGpuConvert c;
    if (!c.init()) return false;
    // 64x64 RGBA -> NV12 (stride 128, 64 scanlines) through the real path.
    AHardwareBuffer_Desc desc = {};
    desc.width = desc.height = 64;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
    desc.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;
    AHardwareBuffer *ahb = nullptr;
    const int dst = allocDmaBuf(128 * 96);
    bool ok = false;
    if (dst >= 0 && AHardwareBuffer_allocate(&desc, &ahb) == 0) {
        AHardwareBuffer_describe(ahb, &desc);
        ok = c.convert({AHardwareBuffer_getNativeHandle(ahb), 64, 64, desc.stride, desc.format,
                        desc.usage},
                       {dst, 128 * 96, 64, 64, 128, 64, 128});
    }
    c.release();  // before the source goes away
    if (ahb) AHardwareBuffer_release(ahb);
    if (dst >= 0) close(dst);
    if (!ok) ALOGW("GPU RGBA->NV12 unavailable in this process's Vulkan driver");
    return ok;
}

C2VencGpuConvert::~C2VencGpuConvert() {
    release();
}

bool C2VencGpuConvert::init() {
    if (mDev != VK_NULL_HANDLE) return true;
    VkPhysicalDeviceProperties props = {};
    const bool ok = [&]() -> bool {
        VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "c2-venc";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &mInstance));

        uint32_t n = 1;
        VkResult r = vkEnumeratePhysicalDevices(mInstance, &n, &mPhys);
        if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0) {
            ALOGW("no Vulkan device");
            return false;
        }
        vkGetPhysicalDeviceProperties(mPhys, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) return false;

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(mPhys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(mPhys, &qn, qf.data());
        mQueueFamily = qn;
        for (uint32_t i = 0; i < qn; ++i) {
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                mQueueFamily = i;
                break;
            }
        }
        if (mQueueFamily == qn) return false;

        std::vector<const char *> exts = {
                VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
                VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
                VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        };
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(mPhys, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> have(en);
        vkEnumerateDeviceExtensionProperties(mPhys, nullptr, &en, have.data());
        auto has = [&](const char *e) {
            for (const VkExtensionProperties &h : have) {
                if (!strcmp(h.extensionName, e)) return true;
            }
            return false;
        };
        for (const char *e : exts) {
            if (!has(e)) {
                ALOGW("Vulkan driver lacks %s", e);
                return false;
            }
        }
        // Optional: direct dma-buf import of UBWC buffers. Its dependencies
        // (image_format_list etc.) are core in Vulkan 1.2.
        mHasModifiers = props.apiVersion >= VK_API_VERSION_1_2 &&
                        has(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
        if (mHasModifiers) exts.push_back(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = mQueueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)exts.size();
        dci.ppEnabledExtensionNames = exts.data();
        VK_CHECK(vkCreateDevice(mPhys, &dci, nullptr, &mDev));
        vkGetDeviceQueue(mDev, mQueueFamily, 0, &mQueue);
        mGetAhbProps = (PFN_vkGetAndroidHardwareBufferPropertiesANDROID)vkGetDeviceProcAddr(
                mDev, "vkGetAndroidHardwareBufferPropertiesANDROID");
        mGetFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(
                mDev, "vkGetMemoryFdPropertiesKHR");
        if (!mGetAhbProps || !mGetFdProps) return false;

        VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(mDev, &sci, nullptr, &mSampler));

        VkDescriptorSetLayoutBinding b[2] = {};
        b[0].binding = 0;
        b[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[0].descriptorCount = 1;
        b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[0].pImmutableSamplers = &mSampler;
        b[1].binding = 1;
        b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[1].descriptorCount = 1;
        b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 2;
        dl.pBindings = b;
        VK_CHECK(vkCreateDescriptorSetLayout(mDev, &dl, nullptr, &mSetLayout));

        VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &mSetLayout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        VK_CHECK(vkCreatePipelineLayout(mDev, &pl, nullptr, &mLayout));

        VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = sizeof(kC2VencGpuConvertSpv);
        sm.pCode = kC2VencGpuConvertSpv;
        VkShaderModule shader;
        VK_CHECK(vkCreateShaderModule(mDev, &sm, nullptr, &shader));
        VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = shader;
        cp.stage.pName = "main";
        cp.layout = mLayout;
        r = vkCreateComputePipelines(mDev, VK_NULL_HANDLE, 1, &cp, nullptr, &mPipeline);
        vkDestroyShaderModule(mDev, shader, nullptr);
        VK_CHECK(r);

        VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1;
        dp.poolSizeCount = 2;
        dp.pPoolSizes = ps;
        VK_CHECK(vkCreateDescriptorPool(mDev, &dp, nullptr, &mPool));
        VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = mPool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &mSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(mDev, &da, &mSet));

        VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpi.queueFamilyIndex = mQueueFamily;
        VK_CHECK(vkCreateCommandPool(mDev, &cpi, nullptr, &mCmdPool));
        VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = mCmdPool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(mDev, &ca, &mCmd));
        VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(mDev, &fci, nullptr, &mFence));
        return true;
    }();
    if (!ok) {
        release();
        return false;
    }
    ALOGI("GPU RGBA->NV12 ready on %s", props.deviceName);
    return true;
}

void C2VencGpuConvert::destroy(SrcImg &s) {
    vkDestroyImageView(mDev, s.view, nullptr);
    vkDestroyImage(mDev, s.image, nullptr);
    vkFreeMemory(mDev, s.mem, nullptr);
    if (s.ahb) AHardwareBuffer_release(s.ahb);
    s = SrcImg();
}

void C2VencGpuConvert::destroy(DstBuf &d) {
    vkDestroyBuffer(mDev, d.buf, nullptr);
    vkFreeMemory(mDev, d.mem, nullptr);
    d = DstBuf();
}

void C2VencGpuConvert::release() {
    if (mDev != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(mDev);
        for (SrcImg &s : mSrcCache) destroy(s);
        for (DstBuf &d : mDstCache) destroy(d);
        vkDestroyFence(mDev, mFence, nullptr);
        vkDestroyCommandPool(mDev, mCmdPool, nullptr);
        vkDestroyDescriptorPool(mDev, mPool, nullptr);
        vkDestroyPipeline(mDev, mPipeline, nullptr);
        vkDestroyPipelineLayout(mDev, mLayout, nullptr);
        vkDestroyDescriptorSetLayout(mDev, mSetLayout, nullptr);
        vkDestroySampler(mDev, mSampler, nullptr);
        vkDestroyDevice(mDev, nullptr);
    }
    if (mInstance != VK_NULL_HANDLE) vkDestroyInstance(mInstance, nullptr);
    mSrcCache.clear();
    mDstCache.clear();
    mFence = VK_NULL_HANDLE;
    mCmdPool = VK_NULL_HANDLE;
    mCmd = VK_NULL_HANDLE;
    mPool = VK_NULL_HANDLE;
    mSet = VK_NULL_HANDLE;
    mPipeline = VK_NULL_HANDLE;
    mLayout = VK_NULL_HANDLE;
    mSetLayout = VK_NULL_HANDLE;
    mSampler = VK_NULL_HANDLE;
    mDev = VK_NULL_HANDLE;
    mInstance = VK_NULL_HANDLE;
    mPhys = VK_NULL_HANDLE;
}

// dma-buf inodes are unique per buffer, so (dev, ino) identifies the buffer
// behind whichever fd number the producer handed us this time.
C2VencGpuConvert::SrcImg *C2VencGpuConvert::importSrc(const Src &src) {
    struct stat st;
    if (src.handle == nullptr || src.handle->numFds < 1 ||
        fstat(src.handle->data[0], &st) != 0) {
        return nullptr;
    }
    for (SrcImg &s : mSrcCache) {
        if (s.dev == st.st_dev && s.ino == st.st_ino && s.w == src.width && s.h == src.height) {
            s.lastUse = ++mUseCounter;
            return &s;
        }
    }
    if (mSrcCache.size() >= kSrcCacheSize) {
        size_t lru = 0;
        for (size_t i = 1; i < mSrcCache.size(); ++i) {
            if (mSrcCache[i].lastUse < mSrcCache[lru].lastUse) lru = i;
        }
        destroy(mSrcCache[lru]);
        mSrcCache.erase(mSrcCache.begin() + lru);
    }

    SrcImg s;
    s.dev = st.st_dev;
    s.ino = st.st_ino;
    s.w = src.width;
    s.h = src.height;
    s.lastUse = ++mUseCounter;
    if (mHasModifiers && importSrcDmaBuf(src, s)) {
        mSrcCache.push_back(s);
        return &mSrcCache.back();
    }
    destroy(s);
    s.dev = st.st_dev;
    s.ino = st.st_ino;
    s.w = src.width;
    s.h = src.height;
    s.lastUse = mUseCounter;
    const bool ok = [&]() -> bool {
        AHardwareBuffer_Desc desc = {};
        desc.width = src.width;
        desc.height = src.height;
        desc.layers = 1;
        desc.format = src.format;  // HAL RGBA/RGBX/BGRA_8888 == the AHB format values
        desc.usage = src.usage;
        desc.stride = src.stride;
        if (AHardwareBuffer_createFromHandle(&desc, src.handle,
                                             AHARDWAREBUFFER_CREATE_FROM_HANDLE_METHOD_CLONE,
                                             &s.ahb) != 0) {
            s.ahb = nullptr;
            const int *pi = src.handle->data;  // DIAG
            ALOGE("cannot wrap the input gralloc buffer: desc %ux%u fmt %u usage 0x%" PRIx64
                  " stride %u; handle numFds %d numInts %d fdsize %lld ints %d %d %d %d %d %d %d %d %d %d %d %d %d %d",
                  desc.width, desc.height, desc.format, desc.usage, desc.stride,
                  src.handle->numFds, src.handle->numInts, (long long)lseek(pi[0], 0, SEEK_END),
                  pi[2], pi[3], pi[4], pi[5], pi[6], pi[7], pi[8], pi[9], pi[10], pi[11], pi[12], pi[13], pi[14], pi[15]);
            return false;
        }
        VkAndroidHardwareBufferFormatPropertiesANDROID fp = {
                VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID};
        VkAndroidHardwareBufferPropertiesANDROID ap = {
                VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID, &fp};
        VK_CHECK(mGetAhbProps(mDev, s.ahb, &ap));
        if (fp.format == VK_FORMAT_UNDEFINED) {
            ALOGE("input buffer has only an external format");
            return false;
        }
        VkExternalMemoryImageCreateInfo ext = {
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
        VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ext};
        ic.imageType = VK_IMAGE_TYPE_2D;
        ic.format = fp.format;
        ic.extent = {src.width, src.height, 1};
        ic.mipLevels = 1;
        ic.arrayLayers = 1;
        ic.samples = VK_SAMPLE_COUNT_1_BIT;
        ic.tiling = VK_IMAGE_TILING_OPTIMAL;
        ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHECK(vkCreateImage(mDev, &ic, nullptr, &s.image));

        VkMemoryDedicatedAllocateInfo ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        ded.image = s.image;
        VkImportAndroidHardwareBufferInfoANDROID imp = {
                VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, &ded, s.ahb};
        VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        ma.allocationSize = ap.allocationSize;
        const int32_t mt = memType(mPhys, ap.memoryTypeBits);
        if (mt < 0) return false;
        ma.memoryTypeIndex = (uint32_t)mt;
        VK_CHECK(vkAllocateMemory(mDev, &ma, nullptr, &s.mem));
        VK_CHECK(vkBindImageMemory(mDev, s.image, s.mem, 0));

        VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vc.image = s.image;
        vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vc.format = fp.format;
        vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(mDev, &vc, nullptr, &s.view));
        return true;
    }();
    if (!ok) {
        destroy(s);
        return nullptr;
    }
    mSrcCache.push_back(s);
    return &mSrcCache.back();
}

bool C2VencGpuConvert::importSrcDmaBuf(const Src &src, SrcImg &s) {
    const private_handle_t *ph = reinterpret_cast<const private_handle_t *>(src.handle);
    if (src.handle->numFds < 1 || ph->magic != private_handle_t::kMagic || ph->fd < 0) {
        return false;
    }
    VkFormat format;
    switch (ph->format) {
        case HAL_PIXEL_FORMAT_RGBA_8888:
        case HAL_PIXEL_FORMAT_RGBX_8888:
            format = VK_FORMAT_R8G8B8A8_UNORM;
            break;
        case HAL_PIXEL_FORMAT_BGRA_8888:
            format = VK_FORMAT_B8G8R8A8_UNORM;
            break;
        default:
            return false;
    }
    const bool ubwc = ph->flags & (private_handle_t::PRIV_FLAGS_UBWC_ALIGNED |
                                   private_handle_t::PRIV_FLAGS_UBWC_ALIGNED_PI);
    // ph->width is the aligned width gralloc laid the buffer out with.
    const uint64_t modifier = ubwc ? DRM_FORMAT_MOD_QCOM_COMPRESSED : DRM_FORMAT_MOD_LINEAR;
    const off_t fdSize = lseek(ph->fd, 0, SEEK_END);
    if (fdSize <= 0) return false;

    VkSubresourceLayout plane = {};
    plane.offset = ph->offset;
    plane.rowPitch = (VkDeviceSize)ph->width * 4;
    VkImageDrmFormatModifierExplicitCreateInfoEXT mod = {
            VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT};
    mod.drmFormatModifier = modifier;
    mod.drmFormatModifierPlaneCount = 1;
    mod.pPlaneLayouts = &plane;
    VkExternalMemoryImageCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
                                           &mod,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ext};
    ic.imageType = VK_IMAGE_TYPE_2D;
    ic.format = format;
    ic.extent = {src.width, src.height, 1};
    ic.mipLevels = 1;
    ic.arrayLayers = 1;
    ic.samples = VK_SAMPLE_COUNT_1_BIT;
    ic.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    ic.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(mDev, &ic, nullptr, &s.image);
    if (r != VK_SUCCESS) {
        ALOGW("dma-buf import: vkCreateImage(%s, pitch %u) failed: %d", ubwc ? "UBWC" : "linear",
              (unsigned)plane.rowPitch, r);
        s.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(mDev, s.image, &req);
    VkMemoryFdPropertiesKHR fdp = {VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    if (mGetFdProps(mDev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, ph->fd, &fdp) !=
        VK_SUCCESS) {
        return false;
    }
    const int32_t mt = memType(mPhys, req.memoryTypeBits & fdp.memoryTypeBits);
    if (mt < 0 || req.size > (VkDeviceSize)fdSize) {
        ALOGW("dma-buf import: image needs %" PRIu64 " bytes, buffer has %lld (mt %d)",
              (uint64_t)req.size, (long long)fdSize, mt);
        return false;
    }
    // A successful import takes ownership of the fd it is given.
    const int fd = fcntl(ph->fd, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) return false;
    VkMemoryDedicatedAllocateInfo ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.image = s.image;
    VkImportMemoryFdInfoKHR imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &ded,
                                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd};
    VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
    ma.allocationSize = req.size;
    ma.memoryTypeIndex = (uint32_t)mt;
    r = vkAllocateMemory(mDev, &ma, nullptr, &s.mem);
    if (r != VK_SUCCESS) {
        close(fd);
        s.mem = VK_NULL_HANDLE;
        ALOGW("dma-buf import: vkAllocateMemory failed: %d", r);
        return false;
    }
    if (vkBindImageMemory(mDev, s.image, s.mem, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vc.image = s.image;
    vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vc.format = format;
    vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(mDev, &vc, nullptr, &s.view) != VK_SUCCESS) {
        s.view = VK_NULL_HANDLE;
        return false;
    }
    static bool logged;
    if (!logged) {
        logged = true;
        ALOGI("input imported as dma-buf: %ux%u %s pitch %u, %lld bytes", src.width, src.height,
              ubwc ? "UBWC" : "linear", (unsigned)plane.rowPitch, (long long)fdSize);
    }
    return true;
}

C2VencGpuConvert::DstBuf *C2VencGpuConvert::importDst(const Dst &dst) {
    struct stat st;
    if (fstat(dst.fd, &st) != 0) return nullptr;
    for (DstBuf &d : mDstCache) {
        if (d.dev == st.st_dev && d.ino == st.st_ino && d.size == dst.size) return &d;
    }
    DstBuf d;
    d.dev = st.st_dev;
    d.ino = st.st_ino;
    d.size = dst.size;
    const bool ok = [&]() -> bool {
        const VkExternalMemoryHandleTypeFlagBits type =
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkExternalMemoryBufferCreateInfo ext = {
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                (VkExternalMemoryHandleTypeFlags)type};
        VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
        bc.size = dst.size;
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(mDev, &bc, nullptr, &d.buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(mDev, d.buf, &req);
        VkMemoryFdPropertiesKHR fdp = {VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK_CHECK(mGetFdProps(mDev, type, dst.fd, &fdp));
        const int32_t mt = memType(mPhys, req.memoryTypeBits & fdp.memoryTypeBits);
        if (mt < 0) {
            ALOGE("no memory type for the NV12 buffer");
            return false;
        }
        // A successful import takes ownership of the fd it is given.
        const int fd = fcntl(dst.fd, F_DUPFD_CLOEXEC, 0);
        if (fd < 0) return false;
        VkMemoryDedicatedAllocateInfo ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        ded.buffer = d.buf;
        VkImportMemoryFdInfoKHR imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &ded, type,
                                       fd};
        VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
        ma.allocationSize = req.size;
        ma.memoryTypeIndex = (uint32_t)mt;
        const VkResult r = vkAllocateMemory(mDev, &ma, nullptr, &d.mem);
        if (r != VK_SUCCESS) {
            close(fd);
            ALOGE("NV12 buffer import failed: %d", r);
            return false;
        }
        VK_CHECK(vkBindBufferMemory(mDev, d.buf, d.mem, 0));
        return true;
    }();
    if (!ok) {
        destroy(d);
        return nullptr;
    }
    mDstCache.push_back(d);
    return &mDstCache.back();
}

bool C2VencGpuConvert::convert(const Src &src, const Dst &dst) {
    const uint64_t need = (uint64_t)dst.yStride * dst.yScanlines +
                          (uint64_t)dst.uvStride * ((dst.height + 1) / 2);
    if (mDev == VK_NULL_HANDLE || dst.width > src.width || dst.height > src.height ||
        (dst.yStride | dst.uvStride | (dst.yStride * dst.yScanlines)) % 4 ||
        dst.yStride < ((dst.width + 3) & ~3u) || dst.yScanlines < dst.height ||
        need > dst.size) {
        return false;
    }
    SrcImg *s = importSrc(src);
    if (s == nullptr) return false;
    DstBuf *d = importDst(dst);
    if (d == nullptr) return false;

    VkDescriptorImageInfo ii = {VK_NULL_HANDLE, s->view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bi = {d->buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2] = {};
    w[0].sType = w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = w[1].dstSet = mSet;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &ii;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bi;
    // The previous convert() waited for its fence, so the set is idle.
    vkUpdateDescriptorSets(mDev, 2, w, 0, nullptr);

    VkCommandBufferBeginInfo cb = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(mCmd, &cb));

    // Acquire the source from its producer (SurfaceFlinger, an app...) keeping
    // its contents: GENERAL -> GENERAL from the foreign queue family.
    VkImageMemoryBarrier acq = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    acq.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    acq.oldLayout = acq.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    acq.dstQueueFamilyIndex = mQueueFamily;
    acq.image = s->image;
    acq.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                         &acq);

    vkCmdBindPipeline(mCmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipeline);
    vkCmdBindDescriptorSets(mCmd, VK_PIPELINE_BIND_POINT_COMPUTE, mLayout, 0, 1, &mSet, 0,
                            nullptr);
    const Push pc = {(int32_t)dst.width, (int32_t)dst.height, dst.yStride,
                     dst.yStride * dst.yScanlines, dst.uvStride};
    vkCmdPushConstants(mCmd, mLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    const uint32_t bw = (dst.width + 3) / 4, bh = (dst.height + 1) / 2;
    vkCmdDispatch(mCmd, (bw + kGroup - 1) / kGroup, (bh + kGroup - 1) / kGroup, 1);

    // Release both to the outside world: Venus reads the NV12 memory directly
    // once we return, so the shader writes must be flushed.
    VkBufferMemoryBarrier rel = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    rel.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    rel.srcQueueFamilyIndex = mQueueFamily;
    rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    rel.buffer = d->buf;
    rel.size = VK_WHOLE_SIZE;
    VkImageMemoryBarrier srel = acq;
    srel.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    srel.dstAccessMask = 0;
    srel.srcQueueFamilyIndex = mQueueFamily;
    srel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &rel, 1, &srel);
    VK_CHECK(vkEndCommandBuffer(mCmd));

    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &mCmd;
    VK_CHECK(vkResetFences(mDev, 1, &mFence));
    VK_CHECK(vkQueueSubmit(mQueue, 1, &si, mFence));
    VK_CHECK(vkWaitForFences(mDev, 1, &mFence, VK_TRUE, 1000000000ull));
    return true;
}

}  // namespace android
