/*
 * Open-source libC2D2.so: the subset of the Adreno C2D 2D-blit API that
 * libc2dcolorconvert and the QTI Codec2 image converter (libqcodec2_utils)
 * use. Blits run on the GPU (Vulkan compute, c2d2_vk.cpp) when the surfaces
 * are c2dMapAddr'd dma-bufs and the Vulkan driver can import them (Turnip),
 * else on the CPU with libyuv.
 *
 * Supported: host surfaces (RGB/YUV, WITH_PHYS) in NV12, NV21, I420, YV12,
 * UYVY, YUY2, RGBA8888 and RGB565; source crop, scaling to target_rect,
 * H/V mirror and 0/90/180/270 target rotation; UBWC NV12 and TP10 sources
 * (the Venus decoder's 8- and 10-bit output: the QTI decoder converts every
 * frame for ByteBuffer clients) and UBWC RGBA8888 sources (Adreno's rendering
 * into a video encoder's input Surface) on the GPU only. Draws are
 * synchronous, so flush/finish/wait are no-ops. UBWC targets, macrotile, linear TP10/P010 and masks return
 * C2D_STATUS_NOT_SUPPORTED. The GPU path reproduces the blob's 2D engine
 * (CSC matrices, chroma siting, alpha, sample positions); the libyuv fallback
 * uses libyuv's own maths and scaling positions, so the two can differ by a
 * few levels or a sub-pixel shift. Alpha blending is not implemented: every draw
 * copies, as with C2D_ALPHA_BLEND_NONE, which every known caller sets
 * (QC2C2DEngine, libc2dcolorconvert).
 *
 * Copyright (c) 2026 kondors1995
 * SPDX-License-Identifier: BSD-3-Clause
 */

#define LOG_TAG "C2D2-OSS"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include <map>
#include <mutex>
#include <vector>

#include <libyuv.h>
#include <log/log.h>

#include "c2d2.h"
#include "c2d2_vk.h"

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace {

enum Kind { RGB, YUV };

struct Surface {
   Kind kind;
   C2D_RGB_SURFACE_DEF rgb;
   C2D_YUV_SURFACE_DEF yuv;
};

struct Mapping {
   int fd;
   uint32_t len;
   uint32_t offset; /* fd offset of the mapped address */
};

std::mutex gLock;
std::map<uint32_t, Surface> gSurfaces;
/* Keyed by the returned gpuaddr; a stack per address, so mapping a buffer
 * twice and unmapping it once keeps the other user's mapping.
 */
std::map<uintptr_t, std::vector<Mapping>> gMappings;
uint32_t gNextId = 1;

constexpr uint32_t kFmtMask = 0xff;
constexpr uint32_t kUnsupportedBits = C2D_FORMAT_MACROTILED | C2D_FORMAT_INTERLACED;

/* An 8-bit image in I420 (YUV pipeline) or libyuv ARGB (RGB pipeline). */
struct Image {
   int w = 0, h = 0;
   std::vector<uint8_t> buf;
   uint8_t *y() { return buf.data(); }
   uint8_t *u() { return buf.data() + w * h; }
   uint8_t *v() { return u() + cw() * ch(); }
   int cw() const { return (w + 1) / 2; }
   int ch() const { return (h + 1) / 2; }
   void allocI420(int iw, int ih) { w = iw; h = ih; buf.resize(w * h + 2 * cw() * ch()); }
   void allocARGB(int iw, int ih) { w = iw; h = ih; buf.resize(w * h * 4); }
};

uint8_t *ptrOf(void *host, void *phys)
{
   return (uint8_t *)(host ? host : phys);
}

/* dma-buf CPU access bracketing, so the blit sees/leaves coherent data for
 * the video core and display, which access these buffers uncached.
 */
int fdFor(const void *p, uint32_t *fdOffset = nullptr)
{
   uintptr_t a = (uintptr_t)p;
   auto it = gMappings.upper_bound(a);
   if (it == gMappings.begin())
      return -1;
   --it;
   const Mapping &m = it->second.back();
   if (a >= it->first + m.len)
      return -1;
   if (fdOffset)
      *fdOffset = (uint32_t)(a - it->first) + m.offset;
   return m.fd;
}

void syncBuf(int fd, uint64_t flags)
{
   if (fd < 0)
      return;
   struct dma_buf_sync s = {flags};
   while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) < 0 && (errno == EINTR || errno == EAGAIN))
      ;
}

const void *basePtr(const Surface &s)
{
   return s.kind == RGB ? ptrOf(s.rgb.buffer, s.rgb.phys) : ptrOf(s.yuv.plane0, s.yuv.phys0);
}

bool fullRange(const Surface &s)
{
   return s.kind == YUV && (s.yuv.format & C2D_FORMAT_BT601_FULLRANGE);
}

/* setprop vendor.c2d.trace 1 (before the user starts) logs every surface and
 * draw: the way to learn what a caller really asks for.
 */
bool tracing()
{
   static const bool on = [] {
      char v[PROP_VALUE_MAX] = "";
      __system_property_get("vendor.c2d.trace", v);
      return v[0] == '1';
   }();
   return on;
}

void traceSurface(const char *what, uint32_t id, const Surface &s)
{
   if (!tracing())
      return;
   if (s.kind == RGB)
      ALOGI("%s %u RGB fmt 0x%x %dx%d stride %d buf %p phys %p", what, id, s.rgb.format,
            s.rgb.width, s.rgb.height, s.rgb.stride, s.rgb.buffer, s.rgb.phys);
   else
      ALOGI("%s %u YUV fmt 0x%x %dx%d planes %p/%p/%p strides %d/%d/%d phys %p/%p/%p", what, id,
            s.yuv.format, s.yuv.width, s.yuv.height, s.yuv.plane0, s.yuv.plane1, s.yuv.plane2,
            s.yuv.stride0, s.yuv.stride1, s.yuv.stride2, s.yuv.phys0, s.yuv.phys1, s.yuv.phys2);
}

bool ubwc(const Surface &s)
{
   return (s.kind == RGB ? s.rgb.format : s.yuv.format) & C2D_FORMAT_UBWC_COMPRESSED;
}

/* A UBWC source is accepted here only as NV12 or TP10 (the 10-bit decoder's
 * output) or RGBA8888 (Adreno's rendering into an encoder Surface), and only
 * the GPU reads it.
 */
bool supported(const Surface &s, bool isSource)
{
   uint32_t f = s.kind == RGB ? s.rgb.format : s.yuv.format;
   if (f & kUnsupportedBits)
      return false;
   if (ubwc(s))
      return isSource &&
             (s.kind == YUV ? ((f & kFmtMask) == C2D_COLOR_FORMAT_420_NV12 ||
                               (f & kFmtMask) == C2D_COLOR_FORMAT_420_TP10)
                            : (f & kFmtMask) == C2D_COLOR_FORMAT_8888_RGBA);
   switch (f & kFmtMask) {
   case C2D_COLOR_FORMAT_8888_RGBA:
   case C2D_COLOR_FORMAT_565_RGB:
      return s.kind == RGB;
   case C2D_COLOR_FORMAT_420_NV12:
   case C2D_COLOR_FORMAT_420_NV21:
   case C2D_COLOR_FORMAT_420_I420:
   case C2D_COLOR_FORMAT_420_YV12:
   case C2D_COLOR_FORMAT_422_UYVY:
   case C2D_COLOR_FORMAT_422_YUYV:
      return s.kind == YUV;
   default:
      return false;
   }
}

/* Planes of a YUV surface offset to (x, y); x and y must be even. */
struct Planes {
   uint8_t *p0, *p1, *p2;
   int s0, s1, s2;
};

Planes yuvPlanes(const C2D_YUV_SURFACE_DEF &d, int x, int y)
{
   Planes p = {ptrOf(d.plane0, d.phys0), ptrOf(d.plane1, d.phys1), ptrOf(d.plane2, d.phys2),
               d.stride0, d.stride1, d.stride2};
   switch (d.format & kFmtMask) {
   case C2D_COLOR_FORMAT_422_UYVY:
   case C2D_COLOR_FORMAT_422_YUYV:
      p.p0 += y * p.s0 + x * 2;
      break;
   case C2D_COLOR_FORMAT_420_NV12:
   case C2D_COLOR_FORMAT_420_NV21:
      p.p0 += y * p.s0 + x;
      p.p1 += (y / 2) * p.s1 + x;
      break;
   default: /* I420 / YV12 */
      p.p0 += y * p.s0 + x;
      p.p1 += (y / 2) * p.s1 + x / 2;
      p.p2 += (y / 2) * p.s2 + x / 2;
      break;
   }
   return p;
}

uint8_t *rgbPtr(const C2D_RGB_SURFACE_DEF &d, int x, int y)
{
   int bpp = (d.format & kFmtMask) == C2D_COLOR_FORMAT_565_RGB ? 2 : 4;
   return ptrOf(d.buffer, d.phys) + y * d.stride + x * bpp;
}

/* C2D 8888_RGBA with SWAP_ENDIANNESS is R,G,B,A in memory (Android
 * RGBA_8888, libyuv "ABGR"); without it A,B,G,R (libyuv "RGBA").
 */
bool rgbaSwapped(uint32_t f) { return f & C2D_FORMAT_SWAP_ENDIANNESS; }

int toI420(const Surface &s, int x, int y, int w, int h, Image &o)
{
   o.allocI420(w, h);
   if (s.kind == RGB) {
      const uint8_t *p = rgbPtr(s.rgb, x, y);
      int st = s.rgb.stride;
      if ((s.rgb.format & kFmtMask) == C2D_COLOR_FORMAT_565_RGB)
         return libyuv::RGB565ToI420(p, st, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
      return rgbaSwapped(s.rgb.format)
                ? libyuv::ABGRToI420(p, st, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h)
                : libyuv::RGBAToI420(p, st, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   }
   Planes p = yuvPlanes(s.yuv, x, y);
   switch (s.yuv.format & kFmtMask) {
   case C2D_COLOR_FORMAT_420_NV12:
      return libyuv::NV12ToI420(p.p0, p.s0, p.p1, p.s1, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   case C2D_COLOR_FORMAT_420_NV21:
      return libyuv::NV21ToI420(p.p0, p.s0, p.p1, p.s1, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   case C2D_COLOR_FORMAT_420_I420:
      return libyuv::I420Copy(p.p0, p.s0, p.p1, p.s1, p.p2, p.s2, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   case C2D_COLOR_FORMAT_420_YV12: /* Y, V, U */
      return libyuv::I420Copy(p.p0, p.s0, p.p2, p.s2, p.p1, p.s1, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   case C2D_COLOR_FORMAT_422_UYVY:
      return libyuv::UYVYToI420(p.p0, p.s0, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   case C2D_COLOR_FORMAT_422_YUYV:
      return libyuv::YUY2ToI420(p.p0, p.s0, o.y(), w, o.u(), o.cw(), o.v(), o.cw(), w, h);
   }
   return -1;
}

int toARGB(const Surface &s, int x, int y, int w, int h, Image &o)
{
   o.allocARGB(w, h);
   uint8_t *d = o.buf.data();
   int ds = w * 4;
   if (s.kind == RGB) {
      const uint8_t *p = rgbPtr(s.rgb, x, y);
      int st = s.rgb.stride;
      if ((s.rgb.format & kFmtMask) == C2D_COLOR_FORMAT_565_RGB)
         return libyuv::RGB565ToARGB(p, st, d, ds, w, h);
      return rgbaSwapped(s.rgb.format) ? libyuv::ABGRToARGB(p, st, d, ds, w, h)
                                       : libyuv::RGBAToARGB(p, st, d, ds, w, h);
   }
   Planes p = yuvPlanes(s.yuv, x, y);
   bool full = fullRange(s);
   switch (s.yuv.format & kFmtMask) {
   case C2D_COLOR_FORMAT_420_NV12:
      return libyuv::NV12ToARGBMatrix(p.p0, p.s0, p.p1, p.s1, d, ds,
                                      full ? &libyuv::kYuvJPEGConstants : &libyuv::kYuvI601Constants, w, h);
   case C2D_COLOR_FORMAT_420_NV21:
      return libyuv::NV21ToARGBMatrix(p.p0, p.s0, p.p1, p.s1, d, ds,
                                      full ? &libyuv::kYuvJPEGConstants : &libyuv::kYuvI601Constants, w, h);
   case C2D_COLOR_FORMAT_420_I420:
      return libyuv::I420ToARGBMatrix(p.p0, p.s0, p.p1, p.s1, p.p2, p.s2, d, ds,
                                      full ? &libyuv::kYuvJPEGConstants : &libyuv::kYuvI601Constants, w, h);
   case C2D_COLOR_FORMAT_420_YV12:
      return libyuv::I420ToARGBMatrix(p.p0, p.s0, p.p2, p.s2, p.p1, p.s1, d, ds,
                                      full ? &libyuv::kYuvJPEGConstants : &libyuv::kYuvI601Constants, w, h);
   case C2D_COLOR_FORMAT_422_UYVY:
      return libyuv::UYVYToARGBMatrix(p.p0, p.s0, d, ds,
                                      full ? &libyuv::kYuvJPEGConstants : &libyuv::kYuvI601Constants, w, h);
   case C2D_COLOR_FORMAT_422_YUYV:
      return libyuv::YUY2ToARGBMatrix(p.p0, p.s0, d, ds,
                                      full ? &libyuv::kYuvJPEGConstants : &libyuv::kYuvI601Constants, w, h);
   }
   return -1;
}

int fromI420(Image &i, const Surface &s, int x, int y)
{
   int w = i.w, h = i.h;
   Planes p = yuvPlanes(s.yuv, x, y);
   switch (s.yuv.format & kFmtMask) {
   case C2D_COLOR_FORMAT_420_NV12:
      return libyuv::I420ToNV12(i.y(), w, i.u(), i.cw(), i.v(), i.cw(), p.p0, p.s0, p.p1, p.s1, w, h);
   case C2D_COLOR_FORMAT_420_NV21:
      return libyuv::I420ToNV21(i.y(), w, i.u(), i.cw(), i.v(), i.cw(), p.p0, p.s0, p.p1, p.s1, w, h);
   case C2D_COLOR_FORMAT_420_I420:
      return libyuv::I420Copy(i.y(), w, i.u(), i.cw(), i.v(), i.cw(), p.p0, p.s0, p.p1, p.s1, p.p2, p.s2, w, h);
   case C2D_COLOR_FORMAT_420_YV12:
      return libyuv::I420Copy(i.y(), w, i.u(), i.cw(), i.v(), i.cw(), p.p0, p.s0, p.p2, p.s2, p.p1, p.s1, w, h);
   case C2D_COLOR_FORMAT_422_UYVY:
      return libyuv::I420ToUYVY(i.y(), w, i.u(), i.cw(), i.v(), i.cw(), p.p0, p.s0, w, h);
   case C2D_COLOR_FORMAT_422_YUYV:
      return libyuv::I420ToYUY2(i.y(), w, i.u(), i.cw(), i.v(), i.cw(), p.p0, p.s0, w, h);
   }
   return -1;
}

int fromARGB(Image &i, const Surface &s, int x, int y)
{
   uint8_t *p = rgbPtr(s.rgb, x, y);
   if ((s.rgb.format & kFmtMask) == C2D_COLOR_FORMAT_565_RGB)
      return libyuv::ARGBToRGB565(i.buf.data(), i.w * 4, p, s.rgb.stride, i.w, i.h);
   return rgbaSwapped(s.rgb.format) ? libyuv::ARGBToABGR(i.buf.data(), i.w * 4, p, s.rgb.stride, i.w, i.h)
                                    : libyuv::ARGBToRGBA(i.buf.data(), i.w * 4, p, s.rgb.stride, i.w, i.h);
}

/* YUV->RGB of full-range sources is handled in toARGB; RGB->full-range YUV
 * goes through ARGB so the JPEG (full range) matrix can be applied.
 */
int argbToFullI420(Image &a, Image &o)
{
   o.allocI420(a.w, a.h);
   return libyuv::ARGBToJ420(a.buf.data(), a.w * 4, o.y(), o.w, o.u(), o.cw(), o.v(), o.cw(), a.w, a.h);
}

void scaleI420(Image &in, Image &out, int w, int h, libyuv::FilterMode f)
{
   out.allocI420(w, h);
   libyuv::I420Scale(in.y(), in.w, in.u(), in.cw(), in.v(), in.cw(), in.w, in.h,
                     out.y(), w, out.u(), out.cw(), out.v(), out.cw(), w, h, f);
}

void scaleARGB(Image &in, Image &out, int w, int h, libyuv::FilterMode f)
{
   out.allocARGB(w, h);
   libyuv::ARGBScale(in.buf.data(), in.w * 4, in.w, in.h, out.buf.data(), w * 4, w, h, f);
}

/* Content rotation (clockwise) for a C2D target rotation: C2D rotates the
 * target coordinate system, so the image turns the other way. This matches
 * QC2C2DEngine, which maps a 90 degree transform to C2D_TARGET_ROTATE_270.
 */
libyuv::RotationMode contentRotation(uint32_t target_config)
{
   switch (target_config & C2D_TARGET_ROTATION_MASK) {
   case C2D_TARGET_ROTATE_90:  return libyuv::kRotate270;
   case C2D_TARGET_ROTATE_180: return libyuv::kRotate180;
   case C2D_TARGET_ROTATE_270: return libyuv::kRotate90;
   default:                    return libyuv::kRotate0;
   }
}

void transformI420(Image &in, Image &out, bool mh, bool mv, libyuv::RotationMode r)
{
   Image tmp;
   Image *src = &in;
   if (mh || mv) {
      tmp.allocI420(in.w, in.h);
      if (mh)
         libyuv::I420Mirror(in.y(), in.w, in.u(), in.cw(), in.v(), in.cw(),
                            tmp.y(), tmp.w, tmp.u(), tmp.cw(), tmp.v(), tmp.cw(), in.w, mv ? -in.h : in.h);
      else /* negative height flips vertically */
         libyuv::I420Copy(in.y(), in.w, in.u(), in.cw(), in.v(), in.cw(),
                          tmp.y(), tmp.w, tmp.u(), tmp.cw(), tmp.v(), tmp.cw(), in.w, -in.h);
      src = &tmp;
   }
   if (r == libyuv::kRotate90 || r == libyuv::kRotate270)
      out.allocI420(src->h, src->w);
   else
      out.allocI420(src->w, src->h);
   libyuv::I420Rotate(src->y(), src->w, src->u(), src->cw(), src->v(), src->cw(),
                      out.y(), out.w, out.u(), out.cw(), out.v(), out.cw(), src->w, src->h, r);
}

void transformARGB(Image &in, Image &out, bool mh, bool mv, libyuv::RotationMode r)
{
   Image tmp;
   Image *src = &in;
   if (mh || mv) {
      tmp.allocARGB(in.w, in.h);
      if (mh)
         libyuv::ARGBMirror(in.buf.data(), in.w * 4, tmp.buf.data(), in.w * 4, in.w, mv ? -in.h : in.h);
      else
         libyuv::ARGBCopy(in.buf.data(), in.w * 4, tmp.buf.data(), in.w * 4, in.w, -in.h);
      src = &tmp;
   }
   if (r == libyuv::kRotate90 || r == libyuv::kRotate270)
      out.allocARGB(src->h, src->w);
   else
      out.allocARGB(src->w, src->h);
   libyuv::ARGBRotate(src->buf.data(), src->w * 4, out.buf.data(), out.w * 4, src->w, src->h, r);
}

void dims(const Surface &s, int &w, int &h)
{
   w = s.kind == RGB ? s.rgb.width : s.yuv.width;
   h = s.kind == RGB ? s.rgb.height : s.yuv.height;
}

bool subsampled(const Surface &s)
{
   return s.kind == YUV;
}

/* The GPU's view of a surface: every plane must be in one c2dMapAddr'd
 * dma-buf with a positive stride.
 */
bool gpuSurf(const Surface &s, c2dvk::Surf &o)
{
   uint32_t f = (s.kind == RGB ? s.rgb.format : s.yuv.format);
   switch (f & kFmtMask) {
   case C2D_COLOR_FORMAT_8888_RGBA: o.fmt = c2dvk::RGBA; break;
   case C2D_COLOR_FORMAT_565_RGB:   o.fmt = c2dvk::RGB565; break;
   case C2D_COLOR_FORMAT_420_NV12:  o.fmt = c2dvk::NV12; break;
   case C2D_COLOR_FORMAT_420_NV21:  o.fmt = c2dvk::NV21; break;
   case C2D_COLOR_FORMAT_420_I420:  o.fmt = c2dvk::I420; break;
   case C2D_COLOR_FORMAT_420_YV12:  o.fmt = c2dvk::YV12; break;
   case C2D_COLOR_FORMAT_422_UYVY:  o.fmt = c2dvk::UYVY; break;
   case C2D_COLOR_FORMAT_422_YUYV:  o.fmt = c2dvk::YUYV; break;
   case C2D_COLOR_FORMAT_420_TP10:  o.fmt = c2dvk::TP10; break;
   default: return false;
   }
   o.ubwc = f & C2D_FORMAT_UBWC_COMPRESSED;
   o.full = s.kind == YUV && (f & C2D_FORMAT_BT601_FULLRANGE);
   o.swap = rgbaSwapped(f);
   int w, h;
   dims(s, w, h);
   o.w = (uint32_t)w;
   o.h = (uint32_t)h;
   const void *pl[3];
   int32_t st[3];
   int n;
   if (s.kind == RGB) {
      pl[0] = basePtr(s);
      st[0] = s.rgb.stride;
      n = 1;
   } else {
      pl[0] = ptrOf(s.yuv.plane0, s.yuv.phys0);
      pl[1] = ptrOf(s.yuv.plane1, s.yuv.phys1);
      pl[2] = ptrOf(s.yuv.plane2, s.yuv.phys2);
      st[0] = s.yuv.stride0;
      st[1] = s.yuv.stride1;
      st[2] = s.yuv.stride2;
      n = (o.fmt == c2dvk::UYVY || o.fmt == c2dvk::YUYV) ? 1
          : (o.fmt == c2dvk::I420 || o.fmt == c2dvk::YV12) ? 3 : 2;
   }
   memset(o.off, 0, sizeof(o.off));
   memset(o.stride, 0, sizeof(o.stride));
   o.fd = -1;
   for (int i = 0; i < n; i++) {
      int fd = fdFor(pl[i], &o.off[i]);
      if (fd < 0 || (o.fd >= 0 && fd != o.fd) || st[i] <= 0)
         return false;
      o.fd = fd;
      o.stride[i] = (uint32_t)st[i];
   }
   return true;
}

/* One blit: crop -> scale to the target rect -> mirror -> rotate -> store. */
C2D_STATUS blit(const Surface &src, const Surface &dst, uint32_t target_config, const C2D_OBJECT &o)
{
   if (!supported(src, true) || !supported(dst, false)) {
      ALOGE("unsupported blit: src fmt 0x%x, dst fmt 0x%x",
            src.kind == RGB ? src.rgb.format : src.yuv.format,
            dst.kind == RGB ? dst.rgb.format : dst.yuv.format);
      return C2D_STATUS_NOT_SUPPORTED;
   }

   int sw, sh, dw, dh;
   dims(src, sw, sh);
   dims(dst, dw, dh);

   int sx = 0, sy = 0, cw = sw, ch = sh;
   if (o.config_mask & C2D_SOURCE_RECT_BIT) {
      sx = o.source_rect.x >> 16;
      sy = o.source_rect.y >> 16;
      cw = o.source_rect.width >> 16;
      ch = o.source_rect.height >> 16;
   }

   libyuv::RotationMode rot = contentRotation(target_config);
   bool swap = rot == libyuv::kRotate90 || rot == libyuv::kRotate270;

   /* target_rect is in the unrotated target space. */
   int tx = 0, ty = 0, tw = swap ? dh : dw, th = swap ? dw : dh;
   if (o.config_mask & C2D_TARGET_RECT_BIT) {
      tx = o.target_rect.x >> 16;
      ty = o.target_rect.y >> 16;
      tw = o.target_rect.width >> 16;
      th = o.target_rect.height >> 16;
   }
   if (rot != libyuv::kRotate0 && (tx || ty)) {
      ALOGE("offset target rect with rotation is not supported");
      return C2D_STATUS_NOT_SUPPORTED;
   }

   /* 4:2:0 / 4:2:2 chroma needs even origins and sizes. */
   if (subsampled(src) || subsampled(dst)) {
      sx &= ~1; sy &= ~1; cw &= ~1; ch &= ~1;
      tx &= ~1; ty &= ~1; tw &= ~1; th &= ~1;
   }
   int ow = swap ? th : tw, oh = swap ? tw : th;
   if (cw <= 0 || ch <= 0 || tw <= 0 || th <= 0 || sx < 0 || sy < 0 || tx < 0 || ty < 0 ||
       sx + cw > sw || sy + ch > sh || tx + ow > dw || ty + oh > dh) {
      ALOGE("bad rects: src %dx%d crop %d,%d %dx%d, dst %dx%d rect %d,%d %dx%d",
            sw, sh, sx, sy, cw, ch, dw, dh, tx, ty, tw, th);
      return C2D_STATUS_INVALID_PARAM;
   }

   bool mh = o.config_mask & C2D_MIRROR_H_BIT;
   bool mv = o.config_mask & C2D_MIRROR_V_BIT;
   libyuv::FilterMode filter =
      (o.config_mask & C2D_NO_BILINEAR_BIT) ? libyuv::kFilterNone : libyuv::kFilterBilinear;

   c2dvk::Blit g = {};
   if (gpuSurf(src, g.src) && gpuSurf(dst, g.dst)) {
      g.crop[0] = sx; g.crop[1] = sy; g.crop[2] = cw; g.crop[3] = ch;
      g.place[0] = tx; g.place[1] = ty; g.place[2] = ow; g.place[3] = oh;
      g.scaled[0] = tw; g.scaled[1] = th;
      g.rot = rot == libyuv::kRotate90 ? 1 : rot == libyuv::kRotate180 ? 2
            : rot == libyuv::kRotate270 ? 3 : 0;
      g.mirrorH = mh;
      g.mirrorV = mv;
      g.filter = filter != libyuv::kFilterNone;
      g.noAlpha = (o.config_mask & C2D_NO_PIXEL_ALPHA_BIT) ||
                  (src.kind == RGB && (src.rgb.format & C2D_FORMAT_DISABLE_ALPHA));
      if (c2dvk::blit(g))
         return C2D_STATUS_OK;
   }
   if (ubwc(src)) {
      ALOGE("UBWC source needs the GPU path, which is unavailable");
      return C2D_STATUS_NOT_SUPPORTED;
   }

   int sfd = fdFor(basePtr(src)), dfd = fdFor(basePtr(dst));
   syncBuf(sfd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
   if (dfd != sfd)
      syncBuf(dfd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);

   int ret;
   Image a, b, c;
   if (dst.kind == YUV) {
      if (src.kind == RGB && fullRange(dst)) {
         Image argb;
         ret = toARGB(src, sx, sy, cw, ch, argb) || argbToFullI420(argb, a);
      } else {
         /* YUV -> YUV keeps the values whatever the range flags say, as the
          * blob does (its 2D engine has no YUV -> YUV matrix).
          */
         ret = toI420(src, sx, sy, cw, ch, a);
      }
      Image *cur = &a;
      if (!ret && (tw != cw || th != ch)) {
         scaleI420(a, b, tw, th, filter);
         cur = &b;
      }
      if (!ret && (mh || mv || rot != libyuv::kRotate0)) {
         transformI420(*cur, c, mh, mv, rot);
         cur = &c;
      }
      if (!ret)
         ret = fromI420(*cur, dst, tx, ty);
   } else {
      ret = toARGB(src, sx, sy, cw, ch, a);
      Image *cur = &a;
      if (!ret && (tw != cw || th != ch)) {
         scaleARGB(a, b, tw, th, filter);
         cur = &b;
      }
      if (!ret && (mh || mv || rot != libyuv::kRotate0)) {
         transformARGB(*cur, c, mh, mv, rot);
         cur = &c;
      }
      if (!ret)
         ret = fromARGB(*cur, dst, tx, ty);
   }

   if (dfd != sfd)
      syncBuf(dfd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
   syncBuf(sfd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);

   if (ret) {
      ALOGE("libyuv conversion failed (%d)", ret);
      return C2D_STATUS_INVALID_PARAM;
   }
   return C2D_STATUS_OK;
}

bool setDef(Surface &s, uint32_t type, const void *def)
{
   if (!def)
      return false;
   switch (type & 7) {
   case C2D_SURFACE_RGB_HOST:
   case C2D_SURFACE_RGB_EXT:
      s.kind = RGB;
      memcpy(&s.rgb, def, sizeof(s.rgb));
      return true;
   case C2D_SURFACE_YUV_HOST:
   case C2D_SURFACE_YUV_EXT:
      s.kind = YUV;
      memcpy(&s.yuv, def, sizeof(s.yuv));
      return true;
   }
   return false;
}

} /* namespace */

EXPORT C2D_STATUS c2dDriverInit(C2D_DRIVER_SETUP_INFO *) { return C2D_STATUS_OK; }
EXPORT C2D_STATUS c2dDriverDeInit() { return C2D_STATUS_OK; }

EXPORT C2D_STATUS c2dCreateSurface(uint32 *surface_id, uint32, C2D_SURFACE_TYPE surface_type,
                                   void *surface_definition)
{
   Surface s = {};
   if (!surface_id || !setDef(s, surface_type, surface_definition))
      return C2D_STATUS_INVALID_PARAM;
   std::lock_guard<std::mutex> l(gLock);
   *surface_id = gNextId++;
   gSurfaces[*surface_id] = s;
   traceSurface("create", *surface_id, s);
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dUpdateSurface(uint32 surface_id, uint32, C2D_SURFACE_TYPE surface_type,
                                   void *surface_definition)
{
   std::lock_guard<std::mutex> l(gLock);
   auto it = gSurfaces.find(surface_id);
   if (it == gSurfaces.end() || !setDef(it->second, surface_type, surface_definition))
      return C2D_STATUS_INVALID_PARAM;
   traceSurface("update", surface_id, it->second);
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dQuerySurface(uint32 surface_id, uint32 *surface_bits, C2D_SURFACE_TYPE *surface_type,
                                  uint32 *width, uint32 *height, uint32 *format)
{
   std::lock_guard<std::mutex> l(gLock);
   auto it = gSurfaces.find(surface_id);
   if (it == gSurfaces.end())
      return C2D_STATUS_INVALID_PARAM;
   const Surface &s = it->second;
   if (surface_bits)
      *surface_bits = C2D_SOURCE | C2D_TARGET;
   if (surface_type)
      *surface_type = s.kind == RGB ? C2D_SURFACE_RGB_HOST : C2D_SURFACE_YUV_HOST;
   if (width)
      *width = s.kind == RGB ? s.rgb.width : s.yuv.width;
   if (height)
      *height = s.kind == RGB ? s.rgb.height : s.yuv.height;
   if (format)
      *format = s.kind == RGB ? s.rgb.format : s.yuv.format;
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dDestroySurface(uint32 surface_id)
{
   std::lock_guard<std::mutex> l(gLock);
   return gSurfaces.erase(surface_id) ? C2D_STATUS_OK : C2D_STATUS_INVALID_PARAM;
}

EXPORT C2D_STATUS c2dDraw(uint32 target_id, uint32 target_config, C2D_RECT *target_scissor,
                          uint32 target_mask_id, uint32 target_color_key, C2D_OBJECT *objects_list,
                          uint32 num_objects)
{
   if (target_scissor || target_mask_id || target_color_key) {
      ALOGE("scissor/mask/color key are not supported");
      return C2D_STATUS_NOT_SUPPORTED;
   }
   std::lock_guard<std::mutex> l(gLock);
   auto dst = gSurfaces.find(target_id);
   if (dst == gSurfaces.end())
      return C2D_STATUS_INVALID_PARAM;
   uint32_t n = 0;
   for (C2D_OBJECT *o = objects_list; o && (!num_objects || n < num_objects); o = o->next, n++) {
      if (tracing())
         ALOGI("draw %u <- %u target_config 0x%x mask 0x%x src %d,%d %dx%d dst %d,%d %dx%d",
               target_id, o->surface_id, target_config, o->config_mask,
               o->source_rect.x >> 16, o->source_rect.y >> 16, o->source_rect.width >> 16,
               o->source_rect.height >> 16, o->target_rect.x >> 16, o->target_rect.y >> 16,
               o->target_rect.width >> 16, o->target_rect.height >> 16);
      auto src = gSurfaces.find(o->surface_id);
      if (src == gSurfaces.end())
         return C2D_STATUS_INVALID_PARAM;
      C2D_STATUS st = blit(src->second, dst->second, target_config, *o);
      if (st != C2D_STATUS_OK)
         return st;
   }
   return C2D_STATUS_OK;
}

/* Reads the region at (x, y) of a surface into a host buffer described by
 * surface_definition (same size), converting the format.
 */
EXPORT C2D_STATUS c2dReadSurface(uint32 surface_id, C2D_SURFACE_TYPE surface_type, void *surface_definition,
                                 int32 x, int32 y)
{
   Surface dst = {};
   if (!setDef(dst, surface_type, surface_definition))
      return C2D_STATUS_INVALID_PARAM;
   std::lock_guard<std::mutex> l(gLock);
   auto src = gSurfaces.find(surface_id);
   if (src == gSurfaces.end())
      return C2D_STATUS_INVALID_PARAM;
   int w, h;
   dims(dst, w, h);
   C2D_OBJECT o = {};
   o.config_mask = C2D_SOURCE_RECT_BIT;
   o.source_rect = {x << 16, y << 16, w << 16, h << 16};
   return blit(src->second, dst, C2D_TARGET_ROTATE_0, o);
}

EXPORT C2D_STATUS c2dFlush(uint32, c2d_ts_handle *timestamp)
{
   if (timestamp)
      *timestamp = nullptr;
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dWaitTimestamp(c2d_ts_handle) { return C2D_STATUS_OK; }
EXPORT C2D_STATUS c2dFinish(uint32) { return C2D_STATUS_OK; }

EXPORT C2D_STATUS c2dCreateFenceFD(uint32, c2d_ts_handle, int32 *fd)
{
   if (fd)
      *fd = -1; /* draws complete synchronously: no fence to wait on */
   return C2D_STATUS_OK;
}

/* "GPU addresses" are the host pointers themselves; the fd is kept so draws
 * can bracket CPU access with DMA_BUF_IOCTL_SYNC.
 */
EXPORT C2D_STATUS c2dMapAddr(int mem_fd, void *hostptr, uint32 len, uint32 offset, uint32,
                             void **gpuaddr)
{
   if (!hostptr || !gpuaddr)
      return C2D_STATUS_INVALID_PARAM;
   uint8_t *a = (uint8_t *)hostptr + offset;
   std::lock_guard<std::mutex> l(gLock);
   /* Our own fd: unmap may pop another user's entry for the same address
    * (it carries no fd), and the caller may close its fd meanwhile; one
    * address maps one buffer at a time, so any entry's dup stays right.
    */
   int fd = fcntl(mem_fd, F_DUPFD_CLOEXEC, 0);
   if (fd < 0)
      return C2D_STATUS_INVALID_PARAM;
   gMappings[(uintptr_t)a].push_back({fd, len, offset});
   *gpuaddr = a;
   if (tracing())
      ALOGI("map fd %d host %p len %u offset %u -> %p", mem_fd, hostptr, len, offset, a);
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dUnMapAddr(void *gpuaddr)
{
   std::lock_guard<std::mutex> l(gLock);
   auto it = gMappings.find((uintptr_t)gpuaddr);
   if (it != gMappings.end()) {
      close(it->second.back().fd);
      it->second.pop_back();
      if (it->second.empty())
         gMappings.erase(it);
   }
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dGetDriverCapabilities(C2D_DRIVER_INFO *driver_info)
{
   if (!driver_info)
      return C2D_STATUS_INVALID_PARAM;
   memset(driver_info, 0, sizeof(*driver_info));
   driver_info->capabilities_mask =
      C2D_DRIVER_SUPPORTS_TARGET_ROTATE_OP | C2D_DRIVER_SUPPORTS_BILINEAR_FILTER_OP |
      C2D_DRIVER_SUPPORTS_MIRROR_H_OP | C2D_DRIVER_SUPPORTS_MIRROR_V_OP |
      C2D_DRIVER_SUPPORTS_SOURCE_RECT_OP | C2D_DRIVER_SUPPORTS_TARGET_RECT_OP;
   return C2D_STATUS_OK;
}

EXPORT C2D_STATUS c2dFillSurface(uint32, uint32, C2D_RECT *) { return C2D_STATUS_NOT_SUPPORTED; }
EXPORT C2D_STATUS c2dWriteSurface(uint32, C2D_SURFACE_TYPE, void *, int32, int32)
{
   return C2D_STATUS_NOT_SUPPORTED;
}
