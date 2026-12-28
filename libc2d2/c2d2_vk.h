/*
 * GPU backend of the open-source libC2D2: one C2D blit as a Vulkan compute
 * dispatch (c2d2_vk.comp). Linear surfaces are imported as dma-buf storage
 * buffers; a UBWC NV12 source (the Venus decoder's output) is imported as a
 * DRM_FORMAT_MOD_QCOM_COMPRESSED image, which the CPU path cannot read; so
 * is a UBWC RGBA8888 source (Adreno's rendering into an encoder Surface).
 *
 * Needs a Vulkan driver with dma-buf and DRM-modifier import plus 8-bit
 * storage (Turnip); elsewhere available() is false and c2d2_oss.cpp uses
 * libyuv. persist.vendor.c2d.gpu=0 (or C2D_GPU=0 in the environment)
 * disables it. Not thread-safe: c2d2_oss.cpp calls it under its lock.
 *
 * Copyright (c) 2026 kondors1995
 * SPDX-License-Identifier: BSD-3-Clause
 */
#pragma once

#include <stdint.h>

namespace c2dvk {

// TP10 (Venus 10-bit, 3 pixels per 4 bytes) only as a UBWC source.
enum Fmt : uint32_t { RGBA, RGB565, NV12, NV21, I420, YV12, UYVY, YUYV, TP10 };

struct Surf {
   Fmt fmt;
   bool ubwc;       // source only, NV12/TP10/RGBA: UBWC layout, off[] = metadata planes
   bool full;       // BT.601 full range (YUV)
   bool swap;       // RGBA bytes R,G,B,A instead of A,B,G,R
   int fd;          // dma-buf holding every plane
   uint32_t off[3]; // plane byte offsets in fd
   uint32_t stride[3];
   uint32_t w, h;   // surface size
};

struct Blit {
   Surf src, dst;
   int crop[4];     // x, y, w, h in src
   int place[4];    // x, y, w, h written in dst (rotated space)
   int scaled[2];   // crop scaled to w, h before mirror/rotate
   uint32_t rot;    // content rotation, clockwise quarter turns
   bool mirrorH, mirrorV, filter;
   bool noAlpha;    // treat source alpha as opaque (DISABLE_ALPHA / NO_PIXEL_ALPHA)
};

bool available();
// Runs the blit and waits for it; false if the GPU could not do it.
bool blit(const Blit &b);

} // namespace c2dvk
