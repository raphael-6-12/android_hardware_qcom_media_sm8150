/*
 * See c2d2_vk.h.
 *
 * Copyright (c) 2026 kondors1995
 * SPDX-License-Identifier: BSD-3-Clause
 */

#define LOG_TAG "C2D2-OSS"

#include "c2d2_vk.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include <vector>

#include <log/log.h>
#include <vulkan/vulkan.h>

#include "c2d2_vk_linear.spv.h"
#include "c2d2_vk_ubwc.spv.h"

namespace c2dvk {
namespace {

// drm_fourcc.h: fourcc_mod_code(QCOM, 1), the UBWC layout gralloc and Venus use.
constexpr uint64_t kModQcomCompressed = (0x05ULL << 56) | 1;
constexpr uint32_t kGroup = 8;  // local_size in the shader, 4x2 pixels each

// Mirrors the push_constant block in c2d2_vk.comp (std430).
struct Push {
   uint32_t srcFmt, dstFmt, flags, rot;
   uint32_t srcOff[3], srcStride[3], pad0[2];
   int32_t crop[4];
   uint32_t dstOff[3], dstStride[3], pad1[2];
   int32_t place[4];
   int32_t scaled[2];
};
static_assert(offsetof(Push, crop) == 48 && offsetof(Push, place) == 96 &&
              offsetof(Push, scaled) == 112, "push constant layout");

enum Flags : uint32_t {
   SRC_FULL = 1, DST_FULL = 2, SRC_SWAP = 4, DST_SWAP = 8, FILTER = 16, MIRROR_H = 32,
   MIRROR_V = 64, SRC_OPAQUE = 128,
};

#define VK_CHECK(x)                          \
   do {                                      \
      VkResult r_ = (x);                     \
      if (r_ != VK_SUCCESS) {                \
         ALOGE("%s failed: %d", #x, r_);     \
         return false;                       \
      }                                      \
   } while (0)

struct Import {
   VkBuffer buf = VK_NULL_HANDLE;
   VkImage image = VK_NULL_HANDLE;
   VkImageView view = VK_NULL_HANDLE;
   VkDeviceMemory mem = VK_NULL_HANDLE;
};

struct Pipe {
   VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipeline = VK_NULL_HANDLE;
   VkDescriptorPool pool = VK_NULL_HANDLE;
   VkDescriptorSet set = VK_NULL_HANDLE;
};

struct Ctx {
   bool tried = false, ok = false;
   VkInstance instance = VK_NULL_HANDLE;
   VkPhysicalDevice phys = VK_NULL_HANDLE;
   VkDevice dev = VK_NULL_HANDLE;
   VkQueue queue = VK_NULL_HANDLE;
   uint32_t family = 0;
   // Per UBWC source format (0: NV12, 1: TP10, 2: RGBA): a Y'CbCr sampler
   // must be immutable in its set layout, so each format has its own pipeline.
   VkSamplerYcbcrConversion ycbcr[2] = {};
   VkSampler sampler[3] = {};
   Pipe linear, ubwc[3];
   VkCommandPool cmdPool = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   VkFence fence = VK_NULL_HANDLE;
   PFN_vkGetMemoryFdPropertiesKHR getFdProps = nullptr;
};
Ctx g;

bool disabled()
{
   const char *e = getenv("C2D_GPU");
   if (e && e[0] == '0')
      return true;
   char v[PROP_VALUE_MAX] = "";
   __system_property_get("persist.vendor.c2d.gpu", v);
   return v[0] == '0';
}

int32_t memType(uint32_t bits)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(g.phys, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if (bits & (1u << i))
         return (int32_t)i;
   return -1;
}

bool hasExt(const std::vector<VkExtensionProperties> &have, const char *e)
{
   for (const VkExtensionProperties &h : have)
      if (!strcmp(h.extensionName, e))
         return true;
   return false;
}

// The UBWC formats the decoder hands over, as two-plane Y'CbCr formats, and
// the RGBA that Adreno renders into an encoder Surface.
constexpr int kUbwcRgba = 2;
const VkFormat kUbwcFormat[3] = {VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                                 VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
                                 VK_FORMAT_R8G8B8A8_UNORM};

int ubwcKind(Fmt f) { return f == TP10 ? 1 : f == RGBA ? kUbwcRgba : 0; }

// kind < 0: linear source buffer; else the UBWC format index.
bool makePipe(Pipe &p, int kind)
{
   const bool ubwc = kind >= 0;
   VkDescriptorSetLayoutBinding b[3] = {};
   b[0].binding = 0;
   b[0].descriptorType =
      ubwc ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   b[0].descriptorCount = 1;
   b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
   b[0].pImmutableSamplers = ubwc ? &g.sampler[kind] : nullptr;  // required for Y'CbCr
   for (int i = 1; i < 3; i++) {  // the target as bytes and as words
      b[i].binding = i;
      b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b[i].descriptorCount = 1;
      b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
   }
   VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
   dl.bindingCount = 3;
   dl.pBindings = b;
   VK_CHECK(vkCreateDescriptorSetLayout(g.dev, &dl, nullptr, &p.setLayout));

   VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
   VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
   pl.setLayoutCount = 1;
   pl.pSetLayouts = &p.setLayout;
   pl.pushConstantRangeCount = 1;
   pl.pPushConstantRanges = &pc;
   VK_CHECK(vkCreatePipelineLayout(g.dev, &pl, nullptr, &p.layout));

   VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
   sm.codeSize = ubwc ? sizeof(kC2dVkUbwc) : sizeof(kC2dVkLinear);
   sm.pCode = ubwc ? kC2dVkUbwc : kC2dVkLinear;
   VkShaderModule shader;
   VK_CHECK(vkCreateShaderModule(g.dev, &sm, nullptr, &shader));
   VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
   cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
   cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
   cp.stage.module = shader;
   cp.stage.pName = "main";
   cp.layout = p.layout;
   VkResult r = vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cp, nullptr, &p.pipeline);
   vkDestroyShaderModule(g.dev, shader, nullptr);
   VK_CHECK(r);

   VkDescriptorPoolSize ps[2] = {{b[0].descriptorType, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
   VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
   dp.maxSets = 1;
   dp.poolSizeCount = 2;
   dp.pPoolSizes = ps;
   VK_CHECK(vkCreateDescriptorPool(g.dev, &dp, nullptr, &p.pool));
   VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
   da.descriptorPool = p.pool;
   da.descriptorSetCount = 1;
   da.pSetLayouts = &p.setLayout;
   VK_CHECK(vkAllocateDescriptorSets(g.dev, &da, &p.set));
   return true;
}

void destroyPipe(Pipe &p)
{
   vkDestroyDescriptorPool(g.dev, p.pool, nullptr);
   vkDestroyPipeline(g.dev, p.pipeline, nullptr);
   vkDestroyPipelineLayout(g.dev, p.layout, nullptr);
   vkDestroyDescriptorSetLayout(g.dev, p.setLayout, nullptr);
}

// Frees whatever a failed init() created (Vulkan ignores null handles).
void teardown()
{
   if (g.dev != VK_NULL_HANDLE) {
      vkDestroyFence(g.dev, g.fence, nullptr);
      vkDestroyCommandPool(g.dev, g.cmdPool, nullptr);
      destroyPipe(g.linear);
      for (int k = 0; k < 3; k++) {
         destroyPipe(g.ubwc[k]);
         vkDestroySampler(g.dev, g.sampler[k], nullptr);
         if (k < 2)
            vkDestroySamplerYcbcrConversion(g.dev, g.ycbcr[k], nullptr);
      }
      vkDestroyDevice(g.dev, nullptr);
   }
   if (g.instance != VK_NULL_HANDLE)
      vkDestroyInstance(g.instance, nullptr);
   g = Ctx();
   g.tried = true;
}

bool init()
{
   VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
   app.pApplicationName = "libC2D2";
   app.apiVersion = VK_API_VERSION_1_2;
   VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
   ici.pApplicationInfo = &app;
   VK_CHECK(vkCreateInstance(&ici, nullptr, &g.instance));
   uint32_t n = 1;
   VkResult r = vkEnumeratePhysicalDevices(g.instance, &n, &g.phys);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n == 0)
      return false;
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(g.phys, &props);
   if (props.apiVersion < VK_API_VERSION_1_2)
      return false;

   const char *exts[] = {
      VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
      VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
      VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
      VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
   };
   uint32_t en = 0;
   vkEnumerateDeviceExtensionProperties(g.phys, nullptr, &en, nullptr);
   std::vector<VkExtensionProperties> have(en);
   vkEnumerateDeviceExtensionProperties(g.phys, nullptr, &en, have.data());
   for (const char *e : exts) {
      if (!hasExt(have, e)) {
         ALOGW("GPU path off: Vulkan driver lacks %s", e);
         return false;
      }
   }

   VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
   VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                           &f11};
   VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
   vkGetPhysicalDeviceFeatures2(g.phys, &f2);
   if (!f12.storageBuffer8BitAccess || !f12.shaderInt8 || !f11.samplerYcbcrConversion) {
      ALOGW("GPU path off: no 8-bit storage or Y'CbCr sampling");
      return false;
   }
   VkPhysicalDeviceVulkan11Features e11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
   e11.samplerYcbcrConversion = VK_TRUE;
   VkPhysicalDeviceVulkan12Features e12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                           &e11};
   e12.storageBuffer8BitAccess = VK_TRUE;
   e12.shaderInt8 = VK_TRUE;

   uint32_t qn = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &qn, nullptr);
   std::vector<VkQueueFamilyProperties> qf(qn);
   vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &qn, qf.data());
   g.family = qn;
   for (uint32_t i = 0; i < qn && g.family == qn; i++)
      if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
         g.family = i;
   if (g.family == qn)
      return false;

   const float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
   qci.queueFamilyIndex = g.family;
   qci.queueCount = 1;
   qci.pQueuePriorities = &prio;
   VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &e12};
   dci.queueCreateInfoCount = 1;
   dci.pQueueCreateInfos = &qci;
   dci.enabledExtensionCount = sizeof(exts) / sizeof(exts[0]);
   dci.ppEnabledExtensionNames = exts;
   VK_CHECK(vkCreateDevice(g.phys, &dci, nullptr, &g.dev));
   vkGetDeviceQueue(g.dev, g.family, 0, &g.queue);
   g.getFdProps =
      (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g.dev, "vkGetMemoryFdPropertiesKHR");
   if (!g.getFdProps)
      return false;

   // Raw Y'CbCr: r = Cr, g = Y, b = Cb, chroma of luma texel x at x / 2.
   // TP10 is optional: without it 10-bit decodes stay unconverted.
   for (int k = 0; k < 2; k++) {
      VkSamplerYcbcrConversionCreateInfo yc = {VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO};
      yc.format = kUbwcFormat[k];
      yc.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
      yc.ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
      yc.xChromaOffset = yc.yChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
      yc.chromaFilter = VK_FILTER_NEAREST;
      bool ok = vkCreateSamplerYcbcrConversion(g.dev, &yc, nullptr, &g.ycbcr[k]) == VK_SUCCESS;
      if (ok) {
         VkSamplerYcbcrConversionInfo yi = {VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO, nullptr,
                                            g.ycbcr[k]};
         VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, &yi};
         sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
         sci.addressModeU = sci.addressModeV = sci.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
         ok = vkCreateSampler(g.dev, &sci, nullptr, &g.sampler[k]) == VK_SUCCESS &&
              makePipe(g.ubwc[k], k);
      }
      if (!ok) {
         if (k == 0)
            return false;
         ALOGW("no UBWC TP10 sampling; 10-bit sources stay unsupported");
      }
   }
   {
      VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
      sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
      sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      if (vkCreateSampler(g.dev, &sci, nullptr, &g.sampler[kUbwcRgba]) != VK_SUCCESS ||
          !makePipe(g.ubwc[kUbwcRgba], kUbwcRgba))
         ALOGW("no UBWC RGBA sampling; compressed RGBA sources stay unsupported");
   }

   if (!makePipe(g.linear, -1))
      return false;

   VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
   cpi.queueFamilyIndex = g.family;
   VK_CHECK(vkCreateCommandPool(g.dev, &cpi, nullptr, &g.cmdPool));
   VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
   ca.commandPool = g.cmdPool;
   ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   ca.commandBufferCount = 1;
   VK_CHECK(vkAllocateCommandBuffers(g.dev, &ca, &g.cmd));
   VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VK_CHECK(vkCreateFence(g.dev, &fci, nullptr, &g.fence));
   ALOGI("GPU path on %s", props.deviceName);
   return true;
}

void destroy(Import &i)
{
   vkDestroyImageView(g.dev, i.view, nullptr);
   vkDestroyImage(g.dev, i.image, nullptr);
   vkDestroyBuffer(g.dev, i.buf, nullptr);
   vkFreeMemory(g.dev, i.mem, nullptr);
}

// The import takes ownership of the fd it is given, so it gets a dup.
bool importMemory(int fd, VkMemoryRequirements req, VkImage image, VkBuffer buf,
                  VkDeviceMemory *mem)
{
   const VkExternalMemoryHandleTypeFlagBits type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   VkMemoryFdPropertiesKHR fdp = {VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
   VK_CHECK(g.getFdProps(g.dev, type, fd, &fdp));
   const int32_t mt = memType(req.memoryTypeBits & fdp.memoryTypeBits);
   const off_t size = lseek(fd, 0, SEEK_END);
   if (mt < 0 || size < (off_t)req.size) {
      ALOGE("dma-buf of %lld bytes cannot back %llu (type bits 0x%x/0x%x)", (long long)size,
            (unsigned long long)req.size, req.memoryTypeBits, fdp.memoryTypeBits);
      return false;
   }
   const int dup = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   if (dup < 0)
      return false;
   VkMemoryDedicatedAllocateInfo ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
   ded.image = image;
   ded.buffer = buf;
   VkImportMemoryFdInfoKHR imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &ded, type, dup};
   VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
   ma.allocationSize = (VkDeviceSize)size;
   ma.memoryTypeIndex = (uint32_t)mt;
   VkResult r = vkAllocateMemory(g.dev, &ma, nullptr, mem);
   if (r != VK_SUCCESS) {
      close(dup);
      ALOGE("dma-buf import failed: %d", r);
      return false;
   }
   return true;
}

bool makeBuffer(int fd, Import &i)
{
   VkExternalMemoryBufferCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                                           nullptr,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
   VkBufferCreateInfo bc = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
   bc.size = (VkDeviceSize)lseek(fd, 0, SEEK_END);
   bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
   bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   if (bc.size == 0)
      return false;
   VK_CHECK(vkCreateBuffer(g.dev, &bc, nullptr, &i.buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(g.dev, i.buf, &req);
   if (!importMemory(fd, req, VK_NULL_HANDLE, i.buf, &i.mem))
      return false;
   VK_CHECK(vkBindBufferMemory(g.dev, i.buf, i.mem, 0));
   return true;
}

// An NV12 surface as a two-plane image. UBWC (Venus layout: metadata then
// data per plane, offsets at the metadata, as Turnip's QCOM_COMPRESSED
// explicit layout expects) gets a raw Y'CbCr view for sampling; linear is a
// copy target. A UBWC RGBA source is one such plane, sampled as it is.
bool makeNv12Image(const Surf &s, bool ubwc, VkImageUsageFlags usage, Import &i)
{
   const int kind = ubwcKind(s.fmt);
   const uint32_t planes = kind == kUbwcRgba ? 1 : 2;
   VkSubresourceLayout pl[2] = {};
   for (uint32_t p = 0; p < planes; p++) {
      pl[p].offset = s.off[p];
      pl[p].rowPitch = s.stride[p];
   }
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod = {
      VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT};
   mod.drmFormatModifier = ubwc ? kModQcomCompressed : 0;  // 0: DRM_FORMAT_MOD_LINEAR
   mod.drmFormatModifierPlaneCount = planes;
   mod.pPlaneLayouts = pl;
   VkExternalMemoryImageCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
                                          &mod, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
   VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ext};
   ic.imageType = VK_IMAGE_TYPE_2D;
   ic.format = kUbwcFormat[kind];
   ic.extent = {s.w, s.h, 1};
   ic.mipLevels = 1;
   ic.arrayLayers = 1;
   ic.samples = VK_SAMPLE_COUNT_1_BIT;
   ic.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   ic.usage = usage;
   ic.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   ic.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   VK_CHECK(vkCreateImage(g.dev, &ic, nullptr, &i.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(g.dev, i.image, &req);
   if (!importMemory(s.fd, req, i.image, VK_NULL_HANDLE, &i.mem))
      return false;
   VK_CHECK(vkBindImageMemory(g.dev, i.image, i.mem, 0));
   if (!(usage & VK_IMAGE_USAGE_SAMPLED_BIT))
      return true;

   VkSamplerYcbcrConversionInfo yi = {VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO, nullptr,
                                      kind < 2 ? g.ycbcr[kind] : VK_NULL_HANDLE};
   VkImageViewCreateInfo vc = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                               kind == kUbwcRgba ? nullptr : &yi};
   vc.image = i.image;
   vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
   vc.format = ic.format;
   vc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   VK_CHECK(vkCreateImageView(g.dev, &vc, nullptr, &i.view));
   return true;
}

// Imports live for one blit: the QTI converter maps every buffer afresh for
// each frame and has no teardown call, so a cache would keep decoder buffers
// alive after the codec is gone. Importing costs well under a millisecond.
void cpuSync(int fd, uint64_t flags)
{
   struct dma_buf_sync s = {flags};
   while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) < 0 && (errno == EINTR || errno == EAGAIN))
      ;
}

bool import(const Surf &s, bool image, Import &i)
{
   return image ? makeNv12Image(s, true, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, i)
                : makeBuffer(s.fd, i);
}

// Submits g.cmd and waits, with the CPU cache maintenance around it: clean
// what the CPU may have written before the GPU reads or partly writes it,
// drop stale lines of the target afterwards (QC2 reads it with the CPU).
bool submit(const Blit &b, Import &si, Import &di)
{
   cpuSync(b.src.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
   cpuSync(b.src.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
   if (b.dst.fd != b.src.fd) {
      cpuSync(b.dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
      cpuSync(b.dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
   }
   VkSubmitInfo sub = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
   sub.commandBufferCount = 1;
   sub.pCommandBuffers = &g.cmd;
   VK_CHECK(vkResetFences(g.dev, 1, &g.fence));
   VkResult r = vkQueueSubmit(g.queue, 1, &sub, g.fence);
   if (r == VK_SUCCESS)
      r = vkWaitForFences(g.dev, 1, &g.fence, VK_TRUE, 2000000000ull);
   if (r != VK_SUCCESS) {
      // The GPU may still be writing dst: wait it out before the caller's
      // CPU fallback touches dst and before the imports are freed. A lost
      // device stays off for the life of the process.
      ALOGE("GPU blit failed (%d); waiting for the GPU", r);
      if (vkDeviceWaitIdle(g.dev) != VK_SUCCESS) {
         ALOGE("GPU lost; using libyuv from now on");
         g.ok = false;
         si = Import();  // leak rather than free memory the GPU may own
         di = Import();
      }
      return false;
   }
   cpuSync(b.dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
   cpuSync(b.dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
   return true;
}

// The QTI decoder's ByteBuffer conversion: UBWC NV12 -> linear NV12 with no
// scaling, rotation or mirroring. A plane-by-plane vkCmdCopyImage lets Turnip
// use the 2D engine, as the blob does, instead of a compute pass. Returns
// false (nothing submitted) when the target cannot be a linear image.
bool copyNv12(const Blit &b, bool *done)
{
   *done = false;
   if (!b.src.ubwc || b.src.fmt != NV12 || b.dst.fmt != NV12 || b.rot || b.mirrorH || b.mirrorV ||
       b.crop[2] != b.place[2] || b.crop[3] != b.place[3] || b.scaled[0] != b.crop[2] ||
       b.scaled[1] != b.crop[3] || ((b.crop[0] | b.crop[1] | b.place[0] | b.place[1]) & 1) ||
       ((b.dst.stride[0] | b.dst.stride[1]) & 63) || ((b.dst.off[0] | b.dst.off[1]) & 63))
      return false;
   Import si, di;
   struct Guard {
      Import &a, &b;
      ~Guard() { destroy(a); destroy(b); }
   } guard{si, di};
   if (!makeNv12Image(b.dst, false, VK_IMAGE_USAGE_TRANSFER_DST_BIT, di))
      return false;
   if (!import(b.src, true, si))
      return false;

   VkCommandBufferBeginInfo cb = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
   VK_CHECK(vkBeginCommandBuffer(g.cmd, &cb));
   // Both keep their contents: GENERAL -> GENERAL from the foreign queue.
   VkImageMemoryBarrier acq[2] = {};
   for (int k = 0; k < 2; k++) {
      acq[k].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      acq[k].dstAccessMask = k ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT;
      acq[k].oldLayout = acq[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
      acq[k].srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
      acq[k].dstQueueFamilyIndex = g.family;
      acq[k].image = k ? di.image : si.image;
      acq[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   }
   vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 0, nullptr, 0, nullptr, 2, acq);
   VkImageCopy r[2] = {};
   for (int pl = 0; pl < 2; pl++) {
      const int div = pl ? 2 : 1;
      VkImageAspectFlagBits aspect = pl ? VK_IMAGE_ASPECT_PLANE_1_BIT : VK_IMAGE_ASPECT_PLANE_0_BIT;
      r[pl].srcSubresource = {(VkImageAspectFlags)aspect, 0, 0, 1};
      r[pl].dstSubresource = {(VkImageAspectFlags)aspect, 0, 0, 1};
      r[pl].srcOffset = {b.crop[0] / div, b.crop[1] / div, 0};
      r[pl].dstOffset = {b.place[0] / div, b.place[1] / div, 0};
      r[pl].extent = {(uint32_t)(b.crop[2] + div - 1) / div, (uint32_t)(b.crop[3] + div - 1) / div, 1};
   }
   vkCmdCopyImage(g.cmd, si.image, VK_IMAGE_LAYOUT_GENERAL, di.image, VK_IMAGE_LAYOUT_GENERAL, 2, r);
   VkMemoryBarrier rel = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
   rel.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   rel.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                        &rel, 0, nullptr, 0, nullptr);
   VK_CHECK(vkEndCommandBuffer(g.cmd));
   *done = true;  // submitted: the caller must not retry on the GPU
   return submit(b, si, di);
}

} // namespace

bool available()
{
   if (!g.tried) {
      g.tried = true;
      g.ok = !disabled() && init();
      if (!g.ok) {
         if (g.instance != VK_NULL_HANDLE)
            ALOGW("GPU path off; using libyuv");
         teardown();
      }
   }
   return g.ok;
}

bool blit(const Blit &b)
{
   if (!available() || b.dst.ubwc ||
       (b.src.ubwc && b.src.fmt != NV12 && b.src.fmt != TP10 && b.src.fmt != RGBA) ||
       (b.src.fmt == TP10 && (!b.src.ubwc || g.ubwc[1].pipeline == VK_NULL_HANDLE)) ||
       (b.src.ubwc && b.src.fmt == RGBA && g.ubwc[kUbwcRgba].pipeline == VK_NULL_HANDLE))
      return false;
   // Turnip can only tell TP10 from P010 UBWC by a pitch below 2 bytes per
   // pixel; at widths where Venus pads TP10 that far (<= 128, 193..256) the
   // two layouts are identical, and reading it as P010 would be garbage.
   if (b.src.fmt == TP10 && b.src.stride[0] >= 2 * b.src.w) {
      ALOGW("TP10 at width %u (pitch %u) is ambiguous with P010; not converting", b.src.w,
            b.src.stride[0]);
      return false;
   }
   bool submitted;
   if (copyNv12(b, &submitted))
      return true;
   if (submitted)  // the copy ran and failed: don't run the GPU again
      return false;
   Import si, di;
   const bool shared = b.src.fd == b.dst.fd && !b.src.ubwc;
   struct Guard {  // the imports go once the GPU is done with them
      Import &a, &b;
      ~Guard() { destroy(a); destroy(b); }
   } guard{si, di};
   if (!import(b.dst, false, di) || (!shared && !import(b.src, b.src.ubwc, si)))
      return false;
   Import *src = shared ? &di : &si, *dst = &di;
   const Pipe &p = b.src.ubwc ? g.ubwc[ubwcKind(b.src.fmt)] : g.linear;

   VkDescriptorBufferInfo sbi = {src->buf, 0, VK_WHOLE_SIZE};
   VkDescriptorImageInfo sii = {VK_NULL_HANDLE, src->view, VK_IMAGE_LAYOUT_GENERAL};
   VkDescriptorBufferInfo dbi = {dst->buf, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet w[3] = {};
   w[0].sType = w[1].sType = w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
   w[0].dstSet = w[1].dstSet = w[2].dstSet = p.set;
   w[0].dstBinding = 0;
   w[0].descriptorCount = 1;
   if (b.src.ubwc) {
      w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      w[0].pImageInfo = &sii;
   } else {
      w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[0].pBufferInfo = &sbi;
   }
   w[1].dstBinding = 1;
   w[1].descriptorCount = 1;
   w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   w[1].pBufferInfo = &dbi;
   w[2] = w[1];
   w[2].dstBinding = 2;
   // The previous blit waited for its fence, so the set is idle.
   vkUpdateDescriptorSets(g.dev, 3, w, 0, nullptr);

   Push pc = {};
   pc.srcFmt = b.src.fmt;
   pc.dstFmt = b.dst.fmt;
   pc.flags = (b.src.full ? SRC_FULL : 0) | (b.dst.full ? DST_FULL : 0) |
              (b.src.swap ? SRC_SWAP : 0) | (b.dst.swap ? DST_SWAP : 0) |
              (b.filter ? FILTER : 0) | (b.mirrorH ? MIRROR_H : 0) | (b.mirrorV ? MIRROR_V : 0) |
              (b.noAlpha ? SRC_OPAQUE : 0);
   pc.rot = b.rot & 3;
   memcpy(pc.srcOff, b.src.off, sizeof(pc.srcOff));
   memcpy(pc.srcStride, b.src.stride, sizeof(pc.srcStride));
   memcpy(pc.crop, b.crop, sizeof(pc.crop));
   memcpy(pc.dstOff, b.dst.off, sizeof(pc.dstOff));
   memcpy(pc.dstStride, b.dst.stride, sizeof(pc.dstStride));
   memcpy(pc.place, b.place, sizeof(pc.place));
   memcpy(pc.scaled, b.scaled, sizeof(pc.scaled));

   VkCommandBufferBeginInfo cb = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
   VK_CHECK(vkBeginCommandBuffer(g.cmd, &cb));
   if (b.src.ubwc) {
      // Keep the decoder's contents: GENERAL -> GENERAL from the foreign queue.
      VkImageMemoryBarrier acq = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      acq.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      acq.oldLayout = acq.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
      acq.dstQueueFamilyIndex = g.family;
      acq.image = src->image;
      acq.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                           &acq);
   }
   vkCmdBindPipeline(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
   vkCmdBindDescriptorSets(g.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 0,
                           nullptr);
   vkCmdPushConstants(g.cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   const uint32_t bw = (uint32_t)(b.place[2] + 3) / 4, bh = (uint32_t)(b.place[3] + 1) / 2;
   vkCmdDispatch(g.cmd, (bw + kGroup - 1) / kGroup, (bh + kGroup - 1) / kGroup, 1);
   // Make the writes visible to the CPU and to other devices (display, Venus).
   VkMemoryBarrier rel = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
   rel.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
   rel.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &rel, 0, nullptr, 0, nullptr);
   VK_CHECK(vkEndCommandBuffer(g.cmd));

   return submit(b, si, di);
}

} // namespace c2dvk
