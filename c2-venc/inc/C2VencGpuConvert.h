/*
 * RGBA -> Venus NV12 on the GPU, as stock 4.14 did with C2D: the Venus
 * firmware on this device (VIDEO.IR.1.2) has no RGB encoder input, so a
 * composited RGBA frame (screen recording) must be converted first.
 *
 * Vulkan compute, one dispatch per frame. The source gralloc buffer (linear or
 * UBWC) is imported as an AHardwareBuffer, which every Android Vulkan driver
 * must support and which leaves the UBWC layout to the driver; the Venus NV12
 * staging buffer is imported as a dma-buf. Needs
 * VK_EXT_external_memory_dma_buf, which Turnip exposes and the Adreno blob does
 * not; probe() says whether it works in this process, and the caller falls back
 * to the CPU otherwise.
 *
 * Not thread-safe: one converter per thread, or external locking.
 */
#pragma once

#include <stdint.h>
#include <sys/types.h>

#include <vector>

#include <cutils/native_handle.h>
#ifndef VK_USE_PLATFORM_ANDROID_KHR
#define VK_USE_PLATFORM_ANDROID_KHR
#endif
#include <vulkan/vulkan.h>

struct AHardwareBuffer;

namespace android {

class C2VencGpuConvert {
public:
    struct Src {
        const native_handle_t *handle;  // raw gralloc handle; cloned, not taken
        uint32_t width, height;
        uint32_t stride;                // pixels, as gralloc reports it
        uint32_t format;                // HAL_PIXEL_FORMAT_RGBA/RGBX/BGRA_8888
        uint64_t usage;                 // gralloc usage the buffer was allocated with
    };
    struct Dst {
        int fd;                          // dma-buf; not taken
        uint32_t size;                   // bytes
        uint32_t width, height;          // the encoded size, <= the source size
        uint32_t yStride, yScanlines, uvStride;  // multiples of 4
    };

    C2VencGpuConvert() = default;
    ~C2VencGpuConvert();
    C2VencGpuConvert(const C2VencGpuConvert &) = delete;
    C2VencGpuConvert &operator=(const C2VencGpuConvert &) = delete;

    // Whether this process's Vulkan driver can do the conversion at all:
    // builds a throwaway converter and runs one small frame.
    static bool probe();

    bool init();
    // Writes BT.601 limited-range NV12 (libyuv ABGRToNV12's maths) and waits
    // for the GPU, so Venus can read dst as soon as this returns.
    bool convert(const Src &src, const Dst &dst);

private:
    // Imports are cached by dma-buf inode: producers recycle a few buffers.
    struct SrcImg {
        dev_t dev = 0;
        ino_t ino = 0;
        uint32_t w = 0, h = 0;
        AHardwareBuffer *ahb = nullptr;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint64_t lastUse = 0;
    };
    struct DstBuf {
        dev_t dev = 0;
        ino_t ino = 0;
        uint32_t size = 0;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
    };

    SrcImg *importSrc(const Src &src);
    // Imports the gralloc buffer's dma-buf with an explicit DRM modifier
    // (QCOM_COMPRESSED for UBWC), the way the driver's own AHB import does,
    // without gralloc's validateBufferSize; false if the driver cannot.
    bool importSrcDmaBuf(const Src &src, SrcImg &s);
    DstBuf *importDst(const Dst &dst);
    void destroy(SrcImg &s);
    void destroy(DstBuf &d);
    void release();

    VkInstance mInstance = VK_NULL_HANDLE;
    VkPhysicalDevice mPhys = VK_NULL_HANDLE;
    VkDevice mDev = VK_NULL_HANDLE;
    VkQueue mQueue = VK_NULL_HANDLE;
    uint32_t mQueueFamily = 0;
    VkSampler mSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout mSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout mLayout = VK_NULL_HANDLE;
    VkPipeline mPipeline = VK_NULL_HANDLE;
    VkDescriptorPool mPool = VK_NULL_HANDLE;
    VkDescriptorSet mSet = VK_NULL_HANDLE;
    VkCommandPool mCmdPool = VK_NULL_HANDLE;
    VkCommandBuffer mCmd = VK_NULL_HANDLE;
    VkFence mFence = VK_NULL_HANDLE;
    std::vector<SrcImg> mSrcCache;
    std::vector<DstBuf> mDstCache;
    uint64_t mUseCounter = 0;

    PFN_vkGetAndroidHardwareBufferPropertiesANDROID mGetAhbProps = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR mGetFdProps = nullptr;
    bool mHasModifiers = false;  // VK_EXT_image_drm_format_modifier enabled
    bool mLoggedImport = false;
};

}  // namespace android
