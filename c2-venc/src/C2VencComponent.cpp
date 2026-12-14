/*
 * See C2VencComponent.h. The engine (venc_dev) owns all V4L2 behaviour; this
 * file is the translation layer between Codec2's work items and the engine's
 * OMX-shaped buffer calls.
 *
 * Completion is deferred, not serialised: process() submits and returns, and
 * the engine's message thread calls finish() for the matching frameIndex when
 * the encoder is done with it. Blocking in process() would idle the hardware
 * for a full frame each time.
 */

#include "C2VencComponent.h"

#include <errno.h>
#include <chrono>

#include <inttypes.h>
#include <string.h>

#include <sys/mman.h>

#include <libyuv.h>

#include <C2AllocatorGralloc.h>
#include <C2AllocatorIon.h>
#include <C2ComponentFactory.h>
#include <C2Debug.h>
#include <C2PlatformSupport.h>
#include <Codec2Mapper.h>
#include <log/log.h>

#include <cutils/properties.h>
#include <media/msm_media_info.h>
#include <qdMetaData.h>

#include "video_encoder_device_v4l2.h"
// For struct venc_msg / VEN_MSG_* only; the OMX class it declares is unused.
#include "omx_video_base.h"

#undef LOG_TAG
#define LOG_TAG "C2VencComponent"

#ifndef GRALLOC_USAGE_PRIVATE_ALLOC_UBWC
#define GRALLOC_USAGE_PRIVATE_ALLOC_UBWC (UINT32_C(1) << 28)  // QTI gralloc_priv.h
#endif

namespace android {

namespace {
// Per-frame ETB/FBD logging, for debugging: setprop debug.c2venc.verbose 1
bool verboseLog() {
    return property_get_bool("debug.c2venc.verbose", false);
}
}  // namespace

namespace {
constexpr char COMPONENT_NAME_AVC[] = "c2.sm8150.avc.encoder";
constexpr char COMPONENT_NAME_HEVC[] = "c2.sm8150.hevc.encoder";
constexpr char COMPONENT_NAME_VP8[] = "c2.sm8150.vp8.encoder";
// Spelled out rather than pulled from MediaDefs.h: they are the only symbols
// we wanted from libstagefright_foundation, and a string literal is not worth
// a shared-library dependency.
constexpr char MIME_AVC[] = "video/avc";
constexpr char MIME_HEVC[] = "video/hevc";
constexpr char MIME_VP8[] = "video/x-vnd.on2.vp8";
// msm_vidc frame quality range for CQ (HEVC only).
constexpr uint32_t kDefaultQuality = 80;
constexpr uint32_t kDefaultBitrate = 20000000;
// venc_dev's own default is 29; the driver refuses much larger GOPs.
constexpr uint32_t kMaxPFrames = 255;  // 20 Mbps, matches CamcorderProfile 1080p
}  // namespace

// ---------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------

const char *componentName(C2VencComponent::Codec codec) {
    switch (codec) {
        case C2VencComponent::Codec::HEVC: return COMPONENT_NAME_HEVC;
        case C2VencComponent::Codec::VP8: return COMPONENT_NAME_VP8;
        case C2VencComponent::Codec::AVC:
        default: return COMPONENT_NAME_AVC;
    }
}

const char *componentMime(C2VencComponent::Codec codec) {
    switch (codec) {
        case C2VencComponent::Codec::HEVC: return MIME_HEVC;
        case C2VencComponent::Codec::VP8: return MIME_VP8;
        case C2VencComponent::Codec::AVC:
        default: return MIME_AVC;
    }
}

class C2VencComponent::IntfImpl : public SimpleInterface<void>::BaseParams {
public:
    IntfImpl(const std::shared_ptr<C2ReflectorHelper> &helper, Codec codec)
        : SimpleInterface<void>::BaseParams(helper, componentName(codec),
                                            C2Component::KIND_ENCODER,
                                            C2Component::DOMAIN_VIDEO, componentMime(codec)),
          mCodec(codec) {
        noPrivateBuffers();
        noInputReferences();
        noOutputReferences();
        noTimeStretch();
        setDerivedInstance(this);

        // Input buffers: when this process's Vulkan driver can do the
        // RGBA->NV12 conversion (Turnip; the Adreno blob lacks dma-buf import),
        // ask gralloc for UBWC as the QTI
        // encoder does on stock: the camera's UBWC NV12 goes to Venus as-is and
        // SurfaceFlinger's UBWC RGBA is converted on the GPU. Otherwise, or
        // with persist.vendor.c2venc.ubwc=0, advertise CPU_READ: QTI gralloc
        // never allocates UBWC for CPU-readable buffers, so input stays linear
        // and RGBA can still go through libyuv. Camera UBWC NV12 would not need
        // the GPU, but without it a UBWC RGBA screen recording could not be
        // converted at all, so UBWC is tied to the GPU check.
        // persist.vendor.c2venc.gpu=0 skips the GPU entirely (e.g. if the
        // driver trips the seccomp policy).
        static const bool gpu = property_get_bool("persist.vendor.c2venc.gpu", true) &&
                                C2VencGpuConvert::probe();
        const uint64_t inputUsage =
                (uint64_t)C2AndroidMemoryUsage::HW_CODEC_READ |
                (gpu && property_get_bool("persist.vendor.c2venc.ubwc", true)
                         ? (uint64_t)GRALLOC_USAGE_PRIVATE_ALLOC_UBWC |
                                   (uint64_t)C2AndroidMemoryUsage::HW_TEXTURE_READ
                         : (uint64_t)C2MemoryUsage::CPU_READ);
        addParameter(DefineParam(mUsage, C2_PARAMKEY_INPUT_STREAM_USAGE)
                             .withConstValue(new C2StreamUsageTuning::input(0u, inputUsage))
                             .build());

        addParameter(DefineParam(mSize, C2_PARAMKEY_PICTURE_SIZE)
                             .withDefault(new C2StreamPictureSizeInfo::input(0u, 176, 144))
                             .withFields({
                                     // msm_vidc on sm8150: 128x128 minimum (CAP_FRAME_WIDTH/HEIGHT).
                                     C2F(mSize, width).inRange(96, 4096, 2),
                                     C2F(mSize, height).inRange(96, 4096, 2),
                             })
                             .withSetter(SizeSetter)
                             .build());

        addParameter(DefineParam(mFrameRate, C2_PARAMKEY_FRAME_RATE)
                             .withDefault(new C2StreamFrameRateInfo::output(0u, 30.))
                             .withFields({C2F(mFrameRate, value).greaterThan(0.)})
                             .withSetter(Setter<decltype(*mFrameRate)>::StrictValueWithNoDeps)
                             .build());

        addParameter(DefineParam(mBitrate, C2_PARAMKEY_BITRATE)
                             .withDefault(new C2StreamBitrateInfo::output(0u, kDefaultBitrate))
                             .withFields({C2F(mBitrate, value).inRange(4096, 160000000)})
                             .withSetter(Setter<decltype(*mBitrate)>::StrictValueWithNoDeps)
                             .build());

        // Venus does CQ for HEVC only (msm_venc rejects it for other codecs);
        // the camera's HEIC path needs it.
        std::vector<uint32_t> modes = {C2Config::BITRATE_CONST,
                                                       C2Config::BITRATE_VARIABLE};
        if (codec == Codec::HEVC) modes.push_back(C2Config::BITRATE_IGNORE);
        addParameter(DefineParam(mBitrateMode, C2_PARAMKEY_BITRATE_MODE)
                             .withDefault(new C2StreamBitrateModeTuning::output(
                                     0u, C2Config::BITRATE_VARIABLE))
                             .withFields({C2F(mBitrateMode, value).oneOf(modes)})
                             .withSetter(Setter<decltype(*mBitrateMode)>::StrictValueWithNoDeps)
                             .build());

        // Temporal layering (MediaFormat "ts-schema", e.g. android.generic.3).
        // The camera asks for it on high frame rate recordings so that a
        // player or its slow motion editor can drop the upper layers; without
        // it every P-frame is a reference and skipping frames breaks decoding.
        // Venus does hier-P only, so B layers are refused.
        if (codec != Codec::VP8) {
            addParameter(
                    DefineParam(mLayering, C2_PARAMKEY_TEMPORAL_LAYERING)
                            .withDefault(C2StreamTemporalLayeringTuning::output::AllocShared(
                                    0u, 0u, 0u, 0u))
                            .withFields({C2F(mLayering, m.layerCount).inRange(0, kMaxLayers),
                                         C2F(mLayering, m.bLayerCount).inRange(0, 0),
                                         C2F(mLayering, m.bitrateRatios).inRange(0., 1.)})
                            .withSetter(LayeringSetter)
                            .build());
        }

        addParameter(DefineParam(mQuality, C2_PARAMKEY_QUALITY)
                             .withDefault(new C2StreamQualityTuning::output(0u, kDefaultQuality))
                             .withFields({C2F(mQuality, value).inRange(0, 100)})
                             .withSetter(Setter<decltype(*mQuality)>::StrictValueWithNoDeps)
                             .build());

        addParameter(
                DefineParam(mColorAspects, C2_PARAMKEY_COLOR_ASPECTS)
                        .withDefault(new C2StreamColorAspectsInfo::input(
                                0u, C2Color::RANGE_UNSPECIFIED, C2Color::PRIMARIES_UNSPECIFIED,
                                C2Color::TRANSFER_UNSPECIFIED, C2Color::MATRIX_UNSPECIFIED))
                        .withFields({C2F(mColorAspects, range)
                                             .inRange(C2Color::RANGE_UNSPECIFIED,
                                                      C2Color::RANGE_OTHER),
                                     C2F(mColorAspects, primaries)
                                             .inRange(C2Color::PRIMARIES_UNSPECIFIED,
                                                      C2Color::PRIMARIES_OTHER),
                                     C2F(mColorAspects, transfer)
                                             .inRange(C2Color::TRANSFER_UNSPECIFIED,
                                                      C2Color::TRANSFER_OTHER),
                                     C2F(mColorAspects, matrix)
                                             .inRange(C2Color::MATRIX_UNSPECIFIED,
                                                      C2Color::MATRIX_OTHER)})
                        .withSetter(ColorAspectsSetter)
                        .build());

        // What goes into the bitstream VUI: the client's aspects.
        addParameter(
                DefineParam(mCodedColorAspects, C2_PARAMKEY_VUI_COLOR_ASPECTS)
                        .withDefault(new C2StreamColorAspectsInfo::output(
                                0u, C2Color::RANGE_LIMITED, C2Color::PRIMARIES_UNSPECIFIED,
                                C2Color::TRANSFER_UNSPECIFIED, C2Color::MATRIX_UNSPECIFIED))
                        .withFields({C2F(mCodedColorAspects, range)
                                             .inRange(C2Color::RANGE_UNSPECIFIED,
                                                      C2Color::RANGE_OTHER),
                                     C2F(mCodedColorAspects, primaries)
                                             .inRange(C2Color::PRIMARIES_UNSPECIFIED,
                                                      C2Color::PRIMARIES_OTHER),
                                     C2F(mCodedColorAspects, transfer)
                                             .inRange(C2Color::TRANSFER_UNSPECIFIED,
                                                      C2Color::TRANSFER_OTHER),
                                     C2F(mCodedColorAspects, matrix)
                                             .inRange(C2Color::MATRIX_UNSPECIFIED,
                                                      C2Color::MATRIX_OTHER)})
                        .withSetter(CodedColorAspectsSetter, mColorAspects)
                        .build());

        addParameter(DefineParam(mRequestSync, C2_PARAMKEY_REQUEST_SYNC_FRAME)
                             .withDefault(new C2StreamRequestSyncFrameTuning::output(0u, C2_FALSE))
                             .withFields({C2F(mRequestSync, value).oneOf({C2_FALSE, C2_TRUE})})
                             .withSetter(Setter<decltype(*mRequestSync)>::NonStrictValueWithNoDeps)
                             .build());

        addParameter(DefineParam(mSyncFramePeriod, C2_PARAMKEY_SYNC_FRAME_INTERVAL)
                             .withDefault(new C2StreamSyncFrameIntervalTuning::output(0u, 1000000))
                             .withFields({C2F(mSyncFramePeriod, value).any()})
                             .withSetter(Setter<decltype(*mSyncFramePeriod)>::StrictValueWithNoDeps)
                             .build());

        // Profile/level vocabulary differs per codec; the setter clamps to the
        // codec's own default so a wrong-codec value from a client cannot leak
        // through to venc_set_param().
        if (codec == Codec::VP8) {
            addParameter(
                    DefineParam(mProfileLevel, C2_PARAMKEY_PROFILE_LEVEL)
                            .withDefault(new C2StreamProfileLevelInfo::output(
                                    0u, PROFILE_VP8_0, LEVEL_UNUSED))
                            .withFields({
                                    C2F(mProfileLevel, profile).oneOf({PROFILE_VP8_0}),
                                    C2F(mProfileLevel, level).oneOf({LEVEL_UNUSED}),
                            })
                            .withSetter(Vp8ProfileLevelSetter)
                            .build());
        } else if (codec == Codec::HEVC) {
            addParameter(
                    DefineParam(mProfileLevel, C2_PARAMKEY_PROFILE_LEVEL)
                            .withDefault(new C2StreamProfileLevelInfo::output(
                                    0u, PROFILE_HEVC_MAIN, LEVEL_HEVC_MAIN_4_1))
                            .withFields({
                                    C2F(mProfileLevel, profile).oneOf({PROFILE_HEVC_MAIN}),
                                    C2F(mProfileLevel, level)
                                            .oneOf({LEVEL_HEVC_MAIN_1, LEVEL_HEVC_MAIN_2,
                                                    LEVEL_HEVC_MAIN_2_1, LEVEL_HEVC_MAIN_3,
                                                    LEVEL_HEVC_MAIN_3_1, LEVEL_HEVC_MAIN_4,
                                                    LEVEL_HEVC_MAIN_4_1, LEVEL_HEVC_MAIN_5,
                                                    LEVEL_HEVC_MAIN_5_1, LEVEL_HEVC_MAIN_5_2}),
                            })
                            .withSetter(HevcProfileLevelSetter, mSize, mFrameRate, mBitrate)
                            .build());
        } else {
            addParameter(
                    DefineParam(mProfileLevel, C2_PARAMKEY_PROFILE_LEVEL)
                            .withDefault(new C2StreamProfileLevelInfo::output(
                                    0u, PROFILE_AVC_CONSTRAINED_BASELINE, LEVEL_AVC_4_1))
                            .withFields({
                                    C2F(mProfileLevel, profile)
                                            .oneOf({PROFILE_AVC_CONSTRAINED_BASELINE,
                                                    PROFILE_AVC_BASELINE, PROFILE_AVC_MAIN,
                                                    PROFILE_AVC_CONSTRAINED_HIGH,
                                                    PROFILE_AVC_HIGH}),
                                    C2F(mProfileLevel, level)
                                            .oneOf({LEVEL_AVC_1, LEVEL_AVC_1B, LEVEL_AVC_1_1,
                                                    LEVEL_AVC_1_2, LEVEL_AVC_1_3, LEVEL_AVC_2,
                                                    LEVEL_AVC_2_1, LEVEL_AVC_2_2, LEVEL_AVC_3,
                                                    LEVEL_AVC_3_1, LEVEL_AVC_3_2, LEVEL_AVC_4,
                                                    LEVEL_AVC_4_1, LEVEL_AVC_4_2, LEVEL_AVC_5,
                                                    LEVEL_AVC_5_1, LEVEL_AVC_5_2}),
                            })
                            .withSetter(ProfileLevelSetter, mSize, mFrameRate, mBitrate)
                            .build());
        }
    }

    static C2R ColorAspectsSetter(bool mayBlock, C2P<C2StreamColorAspectsInfo::input> &me) {
        (void)mayBlock;
        if (me.v.range > C2Color::RANGE_OTHER) me.set().range = C2Color::RANGE_OTHER;
        if (me.v.primaries > C2Color::PRIMARIES_OTHER) me.set().primaries = C2Color::PRIMARIES_OTHER;
        if (me.v.transfer > C2Color::TRANSFER_OTHER) me.set().transfer = C2Color::TRANSFER_OTHER;
        if (me.v.matrix > C2Color::MATRIX_OTHER) me.set().matrix = C2Color::MATRIX_OTHER;
        return C2R::Ok();
    }

    static C2R CodedColorAspectsSetter(bool mayBlock, C2P<C2StreamColorAspectsInfo::output> &me,
                                       const C2P<C2StreamColorAspectsInfo::input> &coded) {
        (void)mayBlock;
        me.set().range = coded.v.range;
        me.set().primaries = coded.v.primaries;
        me.set().transfer = coded.v.transfer;
        me.set().matrix = coded.v.matrix;
        return C2R::Ok();
    }

    static C2R SizeSetter(bool mayBlock, const C2P<C2StreamPictureSizeInfo::input> &oldMe,
                          C2P<C2StreamPictureSizeInfo::input> &me) {
        (void)mayBlock;
        C2R res = C2R::Ok();
        if (!me.F(me.v.width).supportsAtAll(me.v.width)) {
            res = res.plus(C2SettingResultBuilder::BadValue(me.F(me.v.width)));
            me.set().width = oldMe.v.width;
        }
        if (!me.F(me.v.height).supportsAtAll(me.v.height)) {
            res = res.plus(C2SettingResultBuilder::BadValue(me.F(me.v.height)));
            me.set().height = oldMe.v.height;
        }
        return res;
    }

    static C2R Vp8ProfileLevelSetter(bool mayBlock, C2P<C2StreamProfileLevelInfo::output> &me) {
        (void)mayBlock;
        me.set().profile = PROFILE_VP8_0;
        me.set().level = LEVEL_UNUSED;
        return C2R::Ok();
    }

    static C2R ProfileLevelSetter(bool mayBlock, C2P<C2StreamProfileLevelInfo::output> &me,
                                  const C2P<C2StreamPictureSizeInfo::input> &size,
                                  const C2P<C2StreamFrameRateInfo::output> &frameRate,
                                  const C2P<C2StreamBitrateInfo::output> &bitrate) {
        (void)mayBlock;
        if (!me.F(me.v.profile).supportsAtAll(me.v.profile)) {
            me.set().profile = PROFILE_AVC_CONSTRAINED_BASELINE;
        }
        // H.264 Table A-1: MaxMBPS, MaxFS (macroblocks), MaxBR (kbit/s).
        struct Limit { C2Config::level_t level; uint32_t mbps, fs, br; };
        static const Limit kLimits[] = {
                {LEVEL_AVC_1, 1485, 99, 64},          {LEVEL_AVC_1B, 1485, 99, 128},
                {LEVEL_AVC_1_1, 3000, 396, 192},      {LEVEL_AVC_1_2, 6000, 396, 384},
                {LEVEL_AVC_1_3, 11880, 396, 768},     {LEVEL_AVC_2, 11880, 396, 2000},
                {LEVEL_AVC_2_1, 19800, 792, 4000},    {LEVEL_AVC_2_2, 20250, 1620, 4000},
                {LEVEL_AVC_3, 40500, 1620, 10000},    {LEVEL_AVC_3_1, 108000, 3600, 14000},
                {LEVEL_AVC_3_2, 216000, 5120, 20000}, {LEVEL_AVC_4, 245760, 8192, 20000},
                {LEVEL_AVC_4_1, 245760, 8192, 50000}, {LEVEL_AVC_4_2, 522240, 8704, 50000},
                {LEVEL_AVC_5, 589824, 22080, 135000}, {LEVEL_AVC_5_1, 983040, 36864, 240000},
                {LEVEL_AVC_5_2, 2073600, 36864, 240000},
        };
        const uint32_t mbs = ((size.v.width + 15) / 16) * ((size.v.height + 15) / 16);
        const uint32_t mbps = (uint32_t)(mbs * (double)frameRate.v.value);
        const uint32_t kbps = (bitrate.v.value + 999) / 1000;
        const bool levelOk = me.F(me.v.level).supportsAtAll(me.v.level);
        bool reached = false;
        for (const Limit &l : kLimits) {
            if (levelOk && l.level == me.v.level) {
                reached = true;
            }
            if (mbps <= l.mbps && mbs <= l.fs && kbps <= l.br) {
                // The lowest level that fits, unless the client asked for a higher one.
                if (!levelOk || reached) {
                    me.set().level = l.level;
                }
                return C2R::Ok();
            }
        }
        me.set().level = LEVEL_AVC_5_2;
        return C2R::Ok();
    }

    static C2R HevcProfileLevelSetter(bool mayBlock, C2P<C2StreamProfileLevelInfo::output> &me,
                                      const C2P<C2StreamPictureSizeInfo::input> &size,
                                      const C2P<C2StreamFrameRateInfo::output> &frameRate,
                                      const C2P<C2StreamBitrateInfo::output> &bitrate) {
        (void)mayBlock;
        if (!me.F(me.v.profile).supportsAtAll(me.v.profile)) {
            me.set().profile = PROFILE_HEVC_MAIN;
        }
        // H.265 Table A.8 (Main tier): MaxLumaPs, MaxLumaSr, MaxBR (kbit/s).
        struct Limit { C2Config::level_t level; uint64_t ps, sr; uint32_t br; };
        static const Limit kLimits[] = {
                {LEVEL_HEVC_MAIN_1, 36864, 552960, 128},
                {LEVEL_HEVC_MAIN_2, 122880, 3686400, 1500},
                {LEVEL_HEVC_MAIN_2_1, 245760, 7372800, 3000},
                {LEVEL_HEVC_MAIN_3, 552960, 16588800, 6000},
                {LEVEL_HEVC_MAIN_3_1, 983040, 33177600, 10000},
                {LEVEL_HEVC_MAIN_4, 2228224, 66846720, 12000},
                {LEVEL_HEVC_MAIN_4_1, 2228224, 133693440, 20000},
                {LEVEL_HEVC_MAIN_5, 8912896, 267386880, 25000},
                {LEVEL_HEVC_MAIN_5_1, 8912896, 534773760, 40000},
                {LEVEL_HEVC_MAIN_5_2, 8912896, 1069547520, 60000},
        };
        const uint64_t ps = (uint64_t)size.v.width * size.v.height;
        const uint64_t sr = (uint64_t)(ps * (double)frameRate.v.value);
        const uint32_t kbps = (bitrate.v.value + 999) / 1000;
        const bool levelOk = me.F(me.v.level).supportsAtAll(me.v.level);
        bool reached = false;
        for (const Limit &l : kLimits) {
            if (levelOk && l.level == me.v.level) {
                reached = true;
            }
            if (ps <= l.ps && sr <= l.sr && kbps <= l.br) {
                if (!levelOk || reached) {
                    me.set().level = l.level;
                }
                return C2R::Ok();
            }
        }
        me.set().level = LEVEL_HEVC_MAIN_5_2;
        return C2R::Ok();
    }

    static constexpr uint32_t kMaxLayers = 6;

    static C2R LayeringSetter(bool mayBlock, C2P<C2StreamTemporalLayeringTuning::output> &me) {
        (void)mayBlock;
        if (me.v.m.layerCount > kMaxLayers) {
            me.set().m.layerCount = kMaxLayers;
        }
        me.set().m.bLayerCount = 0;
        // Ratios are cumulative: monotonic and within 0..1.
        for (size_t ix = 0; ix < me.v.flexCount(); ++ix) {
            me.set().m.bitrateRatios[ix] = c2_clamp(
                    ix > 0 ? me.v.m.bitrateRatios[ix - 1] : 0.f, me.v.m.bitrateRatios[ix], 1.f);
        }
        return C2R::Ok();
    }

    Codec getCodec() const { return mCodec; }
    std::shared_ptr<C2StreamTemporalLayeringTuning::output> getLayering() const {
        return mLayering;
    }
    uint32_t getWidth() const { return mSize->width; }
    uint32_t getHeight() const { return mSize->height; }
    uint32_t getBitrate() const { return mBitrate->value; }
    C2Config::bitrate_mode_t getBitrateMode() const { return mBitrateMode->value; }
    uint32_t getQuality() const { return mQuality->value; }
    float getFrameRate() const { return mFrameRate->value; }
    uint32_t getSyncFramePeriod() const { return mSyncFramePeriod->value; }
    std::shared_ptr<C2StreamColorAspectsInfo::input> getColorAspects() const {
        return mColorAspects;
    }
    std::shared_ptr<C2StreamRequestSyncFrameTuning::output> getRequestSync_l() const {
        return mRequestSync;
    }
    std::shared_ptr<C2StreamProfileLevelInfo::output> getProfileLevel() const {
        return mProfileLevel;
    }

private:
    const Codec mCodec;
    std::shared_ptr<C2StreamUsageTuning::input> mUsage;
    std::shared_ptr<C2StreamPictureSizeInfo::input> mSize;
    std::shared_ptr<C2StreamFrameRateInfo::output> mFrameRate;
    std::shared_ptr<C2StreamBitrateInfo::output> mBitrate;
    std::shared_ptr<C2StreamBitrateModeTuning::output> mBitrateMode;
    std::shared_ptr<C2StreamQualityTuning::output> mQuality;
    std::shared_ptr<C2StreamSyncFrameIntervalTuning::output> mSyncFramePeriod;
    std::shared_ptr<C2StreamRequestSyncFrameTuning::output> mRequestSync;
    std::shared_ptr<C2StreamColorAspectsInfo::input> mColorAspects;
    std::shared_ptr<C2StreamColorAspectsInfo::output> mCodedColorAspects;
    std::shared_ptr<C2StreamProfileLevelInfo::output> mProfileLevel;
    std::shared_ptr<C2StreamTemporalLayeringTuning::output> mLayering;
};

namespace {

OMX_U32 avcProfileToOmx(C2Config::profile_t p) {
    switch (p) {
        case PROFILE_AVC_BASELINE: return OMX_VIDEO_AVCProfileBaseline;
        case PROFILE_AVC_MAIN: return OMX_VIDEO_AVCProfileMain;
        case PROFILE_AVC_HIGH: return OMX_VIDEO_AVCProfileHigh;
        case PROFILE_AVC_CONSTRAINED_HIGH: return QOMX_VIDEO_AVCProfileConstrainedHigh;
        case PROFILE_AVC_CONSTRAINED_BASELINE:
        default: return QOMX_VIDEO_AVCProfileConstrainedBaseline;
    }
}

OMX_U32 avcLevelToOmx(C2Config::level_t l) {
    switch (l) {
        case LEVEL_AVC_1: return OMX_VIDEO_AVCLevel1;
        case LEVEL_AVC_1B: return OMX_VIDEO_AVCLevel1b;
        case LEVEL_AVC_1_1: return OMX_VIDEO_AVCLevel11;
        case LEVEL_AVC_1_2: return OMX_VIDEO_AVCLevel12;
        case LEVEL_AVC_1_3: return OMX_VIDEO_AVCLevel13;
        case LEVEL_AVC_2: return OMX_VIDEO_AVCLevel2;
        case LEVEL_AVC_2_1: return OMX_VIDEO_AVCLevel21;
        case LEVEL_AVC_2_2: return OMX_VIDEO_AVCLevel22;
        case LEVEL_AVC_3: return OMX_VIDEO_AVCLevel3;
        case LEVEL_AVC_3_1: return OMX_VIDEO_AVCLevel31;
        case LEVEL_AVC_3_2: return OMX_VIDEO_AVCLevel32;
        case LEVEL_AVC_4: return OMX_VIDEO_AVCLevel4;
        case LEVEL_AVC_4_2: return OMX_VIDEO_AVCLevel42;
        case LEVEL_AVC_5: return OMX_VIDEO_AVCLevel5;
        case LEVEL_AVC_5_1: return OMX_VIDEO_AVCLevel51;
        case LEVEL_AVC_5_2: return OMX_VIDEO_AVCLevel52;
        case LEVEL_AVC_4_1:
        default: return OMX_VIDEO_AVCLevel41;
    }
}

OMX_U32 hevcLevelToOmx(C2Config::level_t l) {
    switch (l) {
        case LEVEL_HEVC_MAIN_1: return OMX_VIDEO_HEVCMainTierLevel1;
        case LEVEL_HEVC_MAIN_2: return OMX_VIDEO_HEVCMainTierLevel2;
        case LEVEL_HEVC_MAIN_2_1: return OMX_VIDEO_HEVCMainTierLevel21;
        case LEVEL_HEVC_MAIN_3: return OMX_VIDEO_HEVCMainTierLevel3;
        case LEVEL_HEVC_MAIN_3_1: return OMX_VIDEO_HEVCMainTierLevel31;
        case LEVEL_HEVC_MAIN_4: return OMX_VIDEO_HEVCMainTierLevel4;
        case LEVEL_HEVC_MAIN_5: return OMX_VIDEO_HEVCMainTierLevel5;
        case LEVEL_HEVC_MAIN_5_1: return OMX_VIDEO_HEVCMainTierLevel51;
        case LEVEL_HEVC_MAIN_5_2: return OMX_VIDEO_HEVCMainTierLevel52;
        case LEVEL_HEVC_MAIN_4_1:
        default: return OMX_VIDEO_HEVCMainTierLevel41;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

C2VencComponent::C2VencComponent(const char *name, c2_node_id_t id,
                                 const std::shared_ptr<IntfImpl> &intfImpl)
    : SimpleC2Component(std::make_shared<SimpleInterface<IntfImpl>>(name, id, intfImpl)),
      mIntf(intfImpl),
      mDev(nullptr),
      mEngineOpened(false),
      mStreaming(false),
      mSignalledError(false),
      mAsyncThreadRunning(false),
      mSawInputEos(false),
      mLoggedInputFormat(false),
      mInputPathChosen(false),
      mDirectGralloc(false),
      mYuvChecked(false), mYuvCopy(false), mYuvNv21(false),
      mConversionNeeded(false),
      mConvSrcFormat(0),
      mStageSize(0),
      mStageYStride(0), mStageYScanlines(0), mStageUvStride(0),
      mConvGw(0), mConvGh(0), mConvFmt(0), mConvStride(0), mConvUsage(0),
      mGpuFailed(false),
      mRgbUbwc(false),
      mOutputsSeeded(false),
      mInNext(0),
      mInFlightCount(0),
      mInBufCount(0),
      mInBufSize(0),
      mOutBufCount(0),
      mOutBufSize(0) {}

OMX_VIDEO_CODINGTYPE C2VencComponent::omxCoding() const {
    switch (mIntf->getCodec()) {
        case Codec::HEVC: return OMX_VIDEO_CodingHEVC;
        case Codec::VP8: return OMX_VIDEO_CodingVP8;
        case Codec::AVC:
        default: return OMX_VIDEO_CodingAVC;
    }
}

C2VencComponent::~C2VencComponent() {
    closeEngine();
}

bool C2VencComponent::is_secure_session(void) {
    return false;
}

c2_status_t C2VencComponent::openEngine() {
    if (mEngineOpened) {
        return C2_OK;
    }

    // venc_dev binds to the host base, not the component; the cast has to be
    // explicit because C2VencComponent has two bases.
    mDev = new (std::nothrow) venc_dev(static_cast<C2VencHost *>(this));
    if (mDev == nullptr) {
        ALOGE("failed to allocate venc_dev");
        return C2_NO_MEMORY;
    }

    // The engine takes the OMX coding enum, not a mime. OMX_VIDEO_CodingHEVC
    // selects V4L2_PIX_FMT_HEVC in venc_open(); the HEIC variant is not used.
    if (!mDev->venc_open(omxCoding())) {
        // msm_vidc refuses a session it has no room for with ENOMEM, EBUSY or
        // ENOTSUPP (524): MediaCodec reports C2_NO_MEMORY as
        // ERROR_INSUFFICIENT_RESOURCE, anything else as a codec fault.
        const int err = errno;
        ALOGE("venc_open failed: errno %d", err);
        delete mDev;
        mDev = nullptr;
        return (err == ENOMEM || err == EBUSY || err == 524) ? C2_NO_MEMORY : C2_CORRUPTED;
    }

    mEngineOpened = true;

    // The engine does not spawn its own V4L2 poll loop -- the host does, and
    // passes itself as the argument. Without this nothing ever dequeues a
    // finished buffer, so the output slots fill up and every subsequent frame
    // stalls. venc_set_message_thread_id() is what lets venc_close() join it.
    // The thread reads handle->... off the host as soon as it runs, so the
    // handle has to be in place before the thread exists.
    handle = mDev;
    pthread_t tid;
    int r = pthread_create(&tid, nullptr, venc_dev::async_venc_message_thread,
                           static_cast<C2VencHost *>(this));
    if (r != 0) {
        ALOGE("failed to create the engine message thread: %d", r);
        handle = nullptr;
        mDev->venc_close();
        mEngineOpened = false;
        delete mDev;
        mDev = nullptr;
        return C2_NO_MEMORY;
    }
    mDev->venc_set_message_thread_id(tid);
    mAsyncThreadRunning = true;

    return configureEngine();
}

bool C2VencComponent::ensureStaging(uint32_t gw, uint32_t gh, uint32_t gfmt,
                                    uint32_t gstride) {
    (void)gw; (void)gh; (void)gstride;
    switch (gfmt) {
        case HAL_PIXEL_FORMAT_RGBA_8888:
        case HAL_PIXEL_FORMAT_RGBX_8888:
        case HAL_PIXEL_FORMAT_BGRA_8888:
            break;
        default:
            // NV12 (or anything else the ISP gives us) goes straight to the
            // encoder; only RGB needs staging.
            mConversionNeeded = false;
            return true;
    }
    if (mConversionNeeded && mConvSrcFormat == gfmt && !mStageIon.empty()) {
        return true;
    }
    if (!allocStaging()) {
        return false;
    }
    mConvSrcFormat = gfmt;
    if (!mGpu && !mGpuFailed && property_get_bool("persist.vendor.c2venc.gpu", true)) {
        mGpu = std::make_unique<C2VencGpuConvert>();
        if (!mGpu->init()) {
            mGpu.reset();
            mGpuFailed = true;
        }
    }
    if (!mGpu && mRgbUbwc) {
        ALOGE("UBWC RGB input needs the GPU conversion, which is unavailable");
        return false;
    }
    ALOGI("%s staging enabled: RGB fmt 0x%x %ux%u stride %u -> NV12 %ux%u "
          "(ystride %u, yscan %u, uvstride %u), %zu x %u bytes",
          mGpu ? "GPU" : "libyuv", gfmt, gw, gh, gstride, mIntf->getWidth(), mIntf->getHeight(), mStageYStride,
          mStageYScanlines, mStageUvStride, mStageIon.size(), mStageSize);
    return true;
}

bool C2VencComponent::allocStaging() {
    releaseStaging();

    const uint32_t w = mIntf->getWidth();
    const uint32_t h = mIntf->getHeight();
    // The destination must be laid out exactly as the encoder expects NV12:
    // Venus-aligned stride and scanlines, UV plane after Y_STRIDE*Y_SCANLINES.
    mStageYStride = VENUS_Y_STRIDE(COLOR_FMT_NV12, w);
    mStageYScanlines = VENUS_Y_SCANLINES(COLOR_FMT_NV12, h);
    mStageUvStride = VENUS_UV_STRIDE(COLOR_FMT_NV12, w);
    mStageSize = VENUS_BUFFER_SIZE(COLOR_FMT_NV12, w, h);
    if (mStageSize < mInBufSize) {
        mStageSize = mInBufSize;
    }

    // One staging buffer per output slot, so a conversion never overwrites a
    // frame the encoder is still reading.
    // One staging buffer per input slot: the encoder may hold several inputs.
    const uint32_t slots = mInBufCount ? mInBufCount : 8;
    mStageIon.resize(slots);
    mStageBase.resize(slots, nullptr);
    for (uint32_t i = 0; i < slots; ++i) {
        memset(&mStageIon[i], 0, sizeof(venc_ion));
        // Cached: the CPU writes the whole buffer, then the encoder DMAs it.
        if (!alloc_map_ion_memory((int)mStageSize, &mStageIon[i], ION_FLAG_CACHED)) {
            ALOGE("staging ION alloc %u bytes failed at slot %u", mStageSize, i);
            releaseStaging();
            return false;
        }
        mStageBase[i] = ion_map(mStageIon[i].data_fd, (int)mStageSize);
        if (mStageBase[i] == MAP_FAILED) {
            ALOGE("staging mmap failed at slot %u", i);
            mStageBase[i] = nullptr;
            releaseStaging();
            return false;
        }
    }
    mConversionNeeded = true;
    return true;
}

bool C2VencComponent::checkYuvLayout(const C2ConstGraphicBlock &block) {
    mYuvChecked = true;
    mYuvCopy = false;
    const C2GraphicView view = block.map().get();
    if (view.error() != C2_OK) {
        ALOGW("cannot map the first YUV input (%d); assuming Venus NV12", view.error());
        return true;
    }
    const C2PlanarLayout &layout = view.layout();
    if (layout.type != C2PlanarLayout::TYPE_YUV || layout.numPlanes < 3) {
        ALOGW("first input is not planar YUV (type %d, %u planes); assuming Venus NV12",
              (int)layout.type, layout.numPlanes);
        return true;
    }
    const C2PlaneInfo &yp = layout.planes[C2PlanarLayout::PLANE_Y];
    const C2PlaneInfo &up = layout.planes[C2PlanarLayout::PLANE_U];
    const C2PlaneInfo &vp = layout.planes[C2PlanarLayout::PLANE_V];
    const uint8_t *y = view.data()[C2PlanarLayout::PLANE_Y];
    const uint8_t *u = view.data()[C2PlanarLayout::PLANE_U];
    const uint8_t *v = view.data()[C2PlanarLayout::PLANE_V];
    const ptrdiff_t uOff = u - y, vOff = v - y;
    const bool semiPlanar = up.colInc == 2 && vp.colInc == 2 && up.rowInc == vp.rowInc;
    const bool nv12 = semiPlanar && vOff == uOff + 1;
    const bool nv21 = semiPlanar && uOff == vOff + 1;
    // I420/YV12 (flexible YUV420 from ByteBuffer clients): separate U and V planes.
    const bool planar = up.colInc == 1 && vp.colInc == 1;

    const uint32_t w = mIntf->getWidth(), h = mIntf->getHeight();
    const int32_t vYStride = VENUS_Y_STRIDE(COLOR_FMT_NV12, w);
    const int32_t vYScan = VENUS_Y_SCANLINES(COLOR_FMT_NV12, h);
    const int32_t vUvStride = VENUS_UV_STRIDE(COLOR_FMT_NV12, w);
    const bool venus = nv12 && yp.rowInc == vYStride && up.rowInc == vUvStride &&
                       uOff == (ptrdiff_t)vYStride * vYScan;

    ALOGI("input YUV layout %ux%u: y stride %d, uv stride %d, uv offset %td, %s; "
          "Venus wants y stride %d, uv offset %td -> %s",
          w, h, yp.rowInc, up.rowInc, nv21 ? vOff : uOff,
          nv12 ? "NV12" : nv21 ? "NV21" : planar ? "planar" : "other", vYStride,
          (ptrdiff_t)vYStride * vYScan,
          venus ? "direct" : (nv12 || nv21 || planar) ? "repack" : "unsupported, direct");
    if (venus || !(nv12 || nv21 || planar)) {
        return true;
    }
    if (!allocStaging()) {
        return false;
    }
    // mConversionNeeded selects the RGBA path; this is the YUV repack path.
    mConversionNeeded = false;
    mYuvCopy = true;
    mYuvNv21 = nv21;
    mYuvPlanar = planar;
    return true;
}

void C2VencComponent::chooseInputPath(const C2Handle *inHandle) {
    mInputPathChosen = true;
    mDirectGralloc = false;
    native_handle_t *nh = UnwrapNativeCodec2GrallocHandle(inHandle);
    if (nh == nullptr) {
        ALOGW("input is not a gralloc buffer; using the fd path");
        return;
    }
    const private_handle_t *ph = reinterpret_cast<const private_handle_t *>(nh);
    const bool ubwc = ph->flags & (private_handle_t::PRIV_FLAGS_UBWC_ALIGNED |
                                   private_handle_t::PRIV_FLAGS_UBWC_ALIGNED_PI);
    const int fmt = ph->format;
    // A view: the fds still belong to the C2 block.
    native_handle_delete(nh);

    // Venus takes UBWC NV12 directly. Its firmware has no RGB input
    // (RGBA8888_UBWC is a fatal error), so RGB always goes through staging;
    // linear YUV keeps the existing repack path.
    const bool rgb = fmt == HAL_PIXEL_FORMAT_RGBA_8888 || fmt == HAL_PIXEL_FORMAT_RGBX_8888 ||
                     fmt == HAL_PIXEL_FORMAT_BGRA_8888;
    mDirectGralloc = ubwc && !rgb;
    mRgbUbwc = ubwc && rgb;
    if (mDirectGralloc) {
        std::lock_guard<std::mutex> lock(mLock);
        mInHandles.assign(mInBufCount, nullptr);
        mInMeta.assign(mInBufCount, VideoGrallocMetadata{});
        mDev->venc_set_meta_mode(true);
    }
    ALOGI("input format 0x%x %s: %s", fmt, ubwc ? "UBWC" : "linear",
          mDirectGralloc ? "direct to Venus" : "fd/staging path");
}

// Caller holds mLock.
void C2VencComponent::releaseInHandle(uint32_t slot) {
    if (slot < mInHandles.size() && mInHandles[slot] != nullptr) {
        // The engine's getMetaData() calls may have mapped the metadata fd
        // into this process; getMetaDataAndUnmap() is the only exported way
        // to unmap it with the right size (it knows the reserved region).
        auto *ph = reinterpret_cast<private_handle_t *>(mInHandles[slot]);
        if (ph->base_metadata) {
            int32_t unused = 0;
            getMetaDataAndUnmap(ph, GET_PP_PARAM_INTERLACED, &unused);
        }
        native_handle_close(mInHandles[slot]);
        native_handle_delete(mInHandles[slot]);
        mInHandles[slot] = nullptr;
    }
}

// Caller holds mLock.
void C2VencComponent::releaseInHandles() {
    for (uint32_t i = 0; i < mInHandles.size(); ++i) {
        releaseInHandle(i);
    }
}

void C2VencComponent::releaseStaging() {
    for (size_t i = 0; i < mStageIon.size(); ++i) {
        if (i < mStageBase.size() && mStageBase[i] != nullptr) {
            ion_unmap(mStageIon[i].data_fd, mStageBase[i], (int)mStageSize);
            mStageBase[i] = nullptr;
        }
        free_ion_memory(&mStageIon[i]);
    }
    // Its cached imports reference the staging buffers.
    mGpu.reset();
    mGpuFailed = false;
    mStageIon.clear();
    mStageBase.clear();
    mStageSize = 0;
    mConversionNeeded = false;
}

// Converts the RGBA gralloc buffer behind inHandle into the Venus NV12
// staging buffer dstFd. *srcUbwc tells the caller whether libyuv could take
// over (it cannot read UBWC).
bool C2VencComponent::gpuConvert(const C2Handle *inHandle, int dstFd, bool *srcUbwc) {
    // A view: the fds still belong to the C2 block, so never close them.
    native_handle_t *nh = UnwrapNativeCodec2GrallocHandle(inHandle);
    if (nh == nullptr || nh->numFds < 1) {
        if (nh != nullptr) native_handle_delete(nh);
        return false;
    }
    const private_handle_t *ph = reinterpret_cast<const private_handle_t *>(nh);
    *srcUbwc = ph->flags & (private_handle_t::PRIV_FLAGS_UBWC_ALIGNED |
                            private_handle_t::PRIV_FLAGS_UBWC_ALIGNED_PI);
    const C2VencGpuConvert::Src src = {
            nh, mConvGw, mConvGh, mConvStride, mConvFmt, mConvUsage,
    };
    const C2VencGpuConvert::Dst dst = {
            dstFd, mStageSize, mIntf->getWidth(), mIntf->getHeight(),
            mStageYStride, mStageYScanlines, mStageUvStride,
    };
    const bool ok = mGpu->convert(src, dst);
    native_handle_delete(nh);
    return ok;
}

c2_status_t C2VencComponent::configureEngine() {
    const uint32_t width = mIntf->getWidth();
    const uint32_t height = mIntf->getHeight();

    // Port definition drives buffer geometry inside the engine, and
    // m_sInPortDef is one of the members it reads back out of the host.
    m_sInPortDef.format.video.nFrameWidth = width;
    m_sInPortDef.format.video.nFrameHeight = height;
    m_sInPortDef.format.video.nStride = width;
    m_sInPortDef.format.video.nSliceHeight = height;
    m_sInPortDef.format.video.xFramerate = (OMX_U32)(mIntf->getFrameRate() * 65536);
    m_sInPortDef.format.video.eColorFormat =
            (OMX_COLOR_FORMATTYPE)QOMX_COLOR_FORMATYUV420PackedSemiPlanar32m;

    // Buffer requirements must be read BEFORE the port is configured:
    // venc_set_param(OMX_IndexParamPortDefinition) rejects the call outright if
    // nBufferCountActual is below the driver's mincount
    // (video_encoder_device_v4l2.cpp, PORT_INDEX_IN case), and a zero-filled
    // port definition trips exactly that.
    OMX_U32 inMin = 0, outMin = 0;
    if (!mDev->venc_get_buf_req(&inMin, &mInBufCount, &mInBufSize, 0 /*PORT_INDEX_IN*/)) {
        ALOGE("venc_get_buf_req(input) failed");
        return C2_CORRUPTED;
    }
    if (mInBufCount < inMin) {
        mInBufCount = inMin;
    }

    OMX_PARAM_PORTDEFINITIONTYPE portDef;
    memset(&portDef, 0, sizeof(portDef));
    portDef.nSize = sizeof(portDef);
    portDef.nPortIndex = 0;  // PORT_INDEX_IN
    portDef.eDir = OMX_DirInput;
    portDef.eDomain = OMX_PortDomainVideo;
    portDef.nBufferCountMin = inMin;
    portDef.nBufferCountActual = mInBufCount;
    portDef.nBufferSize = mInBufSize;
    portDef.format.video = m_sInPortDef.format.video;
    if (!mDev->venc_set_param(&portDef, OMX_IndexParamPortDefinition)) {
        ALOGE("venc_set_param(input port) failed (count %u min %u size %u)",
              mInBufCount, inMin, mInBufSize);
        return C2_CORRUPTED;
    }

    if (!mDev->venc_get_buf_req(&outMin, &mOutBufCount, &mOutBufSize, 1 /*PORT_INDEX_OUT*/)) {
        ALOGE("venc_get_buf_req(output) failed");
        return C2_CORRUPTED;
    }
    if (mOutBufCount < outMin) {
        mOutBufCount = outMin;
    }

    memset(&portDef, 0, sizeof(portDef));
    portDef.nSize = sizeof(portDef);
    portDef.nPortIndex = 1;  // PORT_INDEX_OUT
    portDef.eDir = OMX_DirOutput;
    portDef.eDomain = OMX_PortDomainVideo;
    portDef.nBufferCountMin = outMin;
    portDef.nBufferCountActual = mOutBufCount;
    portDef.nBufferSize = mOutBufSize;
    portDef.format.video = m_sInPortDef.format.video;
    portDef.format.video.eCompressionFormat = omxCoding();
    portDef.format.video.eColorFormat = OMX_COLOR_FormatUnused;
    portDef.format.video.nBitrate = mIntf->getBitrate();
    if (!mDev->venc_set_param(&portDef, OMX_IndexParamPortDefinition)) {
        ALOGE("venc_set_param(output port) failed (count %u min %u size %u)",
              mOutBufCount, outMin, mOutBufSize);
        return C2_CORRUPTED;
    }

    // Profile and level, on the OUTPUT port. The engine rejects
    // V4L2_CID_MPEG_VIDC_VIDEO_NUM_P_FRAMES inside venc_start() if the session
    // profile was never established, which surfaces as the misleading
    // "Reconfiguring intra period failed".
    OMX_VIDEO_PARAM_PROFILELEVELTYPE profileLevel;
    memset(&profileLevel, 0, sizeof(profileLevel));
    profileLevel.nSize = sizeof(profileLevel);
    profileLevel.nPortIndex = 1;  // PORT_INDEX_OUT
    // What the client configured (the interface setters raised the level to
    // what size, frame rate and bitrate need).
    const std::shared_ptr<C2StreamProfileLevelInfo::output> pl = mIntf->getProfileLevel();
    if (mIntf->getCodec() == Codec::VP8) {
        profileLevel.eProfile = OMX_VIDEO_VP8ProfileMain;
        profileLevel.eLevel = OMX_VIDEO_VP8Level_Version0;
    } else if (mIntf->getCodec() == Codec::HEVC) {
        profileLevel.eProfile = OMX_VIDEO_HEVCProfileMain;
        profileLevel.eLevel = hevcLevelToOmx(pl->level);
    } else {
        profileLevel.eProfile = avcProfileToOmx(pl->profile);
        profileLevel.eLevel = avcLevelToOmx(pl->level);
    }
    ALOGI("profile 0x%x level 0x%x (C2 0x%x/0x%x)", (unsigned)profileLevel.eProfile,
          (unsigned)profileLevel.eLevel, (unsigned)pl->profile, (unsigned)pl->level);
    if (!mDev->venc_set_param(&profileLevel, OMX_IndexParamVideoProfileLevelCurrent)) {
        ALOGE("venc_set_param(profile/level) failed");
        return C2_CORRUPTED;
    }

    // Intra period. venc_dev defaults num_pframes to 29, but it only programs
    // the control during venc_start(); setting it explicitly here ties it to
    // the interface's sync-frame interval instead of a hardcoded 1s at 30fps.
    const float fps = mIntf->getFrameRate() > 0.f ? mIntf->getFrameRate() : 30.f;
    const uint32_t syncUs = mIntf->getSyncFramePeriod();
    uint32_t pFrames = 29;
    if (syncUs > 0 && syncUs != ~0u) {
        double frames = (double)syncUs * fps / 1000000.0;
        pFrames = frames > 1.0 ? (uint32_t)(frames - 1.0) : 0;
        // The driver rejects very long GOPs; cap it rather than have the
        // control fail outright and lose the setting entirely.
        if (pFrames > kMaxPFrames) {
            pFrames = kMaxPFrames;
        }
    }
    OMX_VIDEO_CONFIG_AVCINTRAPERIOD intraPeriod;
    memset(&intraPeriod, 0, sizeof(intraPeriod));
    intraPeriod.nSize = sizeof(intraPeriod);
    intraPeriod.nPortIndex = 1;  // PORT_INDEX_OUT
    intraPeriod.nPFrames = pFrames;
    intraPeriod.nIDRPeriod = 1;
    if (!mDev->venc_set_config(&intraPeriod, OMX_IndexConfigVideoAVCIntraPeriod)) {
        // Not fatal. The driver rejects large values (screenrecord asks for a
        // 20s keyframe interval, i.e. 599 P-frames at 30fps, and the control
        // fails), and venc_start() programs its own default of 29 regardless.
        // A suboptimal GOP is much better than refusing to encode.
        ALOGW("venc_set_config(intra period, pframes=%u) rejected; "
              "falling back to the engine default", pFrames);
    }

    OMX_VIDEO_PARAM_BITRATETYPE bitrate;
    memset(&bitrate, 0, sizeof(bitrate));
    bitrate.nSize = sizeof(bitrate);
    bitrate.nPortIndex = 1;
    switch (mIntf->getBitrateMode()) {
        case C2Config::BITRATE_CONST:
            bitrate.eControlRate = OMX_Video_ControlRateConstant;
            bitrate.nTargetBitrate = mIntf->getBitrate();
            break;
        case C2Config::BITRATE_IGNORE:
            // Constant quality: the engine sends the target as the frame
            // quality (V4L2_CID_MPEG_VIDC_COMPRESSION_QUALITY, 0..100).
            bitrate.eControlRate = OMX_Video_ControlRateConstantQuality;
            bitrate.nTargetBitrate = mIntf->getQuality();
            break;
        case C2Config::BITRATE_VARIABLE:
        default:
            bitrate.eControlRate = OMX_Video_ControlRateVariable;
            bitrate.nTargetBitrate = mIntf->getBitrate();
            break;
    }
    ALOGI("rate control %d target %u", (int)bitrate.eControlRate,
          (unsigned)bitrate.nTargetBitrate);
    if (!mDev->venc_set_param(&bitrate, OMX_IndexParamVideoBitrate)) {
        ALOGE("venc_set_param(bitrate) failed");
        return C2_CORRUPTED;
    }

    // Temporal layers (hier-P), before the engine starts: msm_venc only
    // takes the maximum layer count while the session is idle.
    const std::shared_ptr<C2StreamTemporalLayeringTuning::output> layering =
            mIntf->getLayering();
    if (layering && layering->m.layerCount > 1) {
        OMX_VIDEO_PARAM_ANDROID_TEMPORALLAYERINGTYPE layers;
        memset(&layers, 0, sizeof(layers));
        layers.nSize = sizeof(layers);
        layers.nPortIndex = 1;  // PORT_INDEX_OUT
        layers.ePattern = OMX_VIDEO_AndroidTemporalLayeringPatternAndroid;
        layers.nLayerCountMax = layering->m.layerCount;
        layers.nBLayerCountMax = 0;
        layers.nPLayerCountActual = layering->m.layerCount;
        layers.nBLayerCountActual = 0;
        // Bitrate ratios stay 0: the driver then picks its own split. (C2
        // ratios are cumulative, the driver's per-layer controls are not.)
        ALOGI("temporal layers %u (hier-P)", (unsigned)layering->m.layerCount);
        if (!mDev->venc_set_param(&layers,
                                (OMX_INDEXTYPE)OMX_IndexParamAndroidVideoTemporalLayering)) {
            // Not fatal: the stream is still valid, only not layered.
            ALOGW("venc_set_param(temporal layers %u) rejected",
                  (unsigned)layering->m.layerCount);
        }
    }

    // Color aspects for the VUI. C2Color and ColorAspects share their values.
    const std::shared_ptr<C2StreamColorAspectsInfo::input> ca = mIntf->getColorAspects();
    if (ca && (ca->range != C2Color::RANGE_UNSPECIFIED ||
               ca->primaries != C2Color::PRIMARIES_UNSPECIFIED ||
               ca->transfer != C2Color::TRANSFER_UNSPECIFIED ||
               ca->matrix != C2Color::MATRIX_UNSPECIFIED)) {
        DescribeColorAspectsParams aspects;
        memset(&aspects, 0, sizeof(aspects));
        aspects.nSize = sizeof(aspects);
        aspects.nPortIndex = 1;  // PORT_INDEX_OUT
        aspects.sAspects.mRange = (ColorAspects::Range)ca->range;
        aspects.sAspects.mPrimaries = (ColorAspects::Primaries)ca->primaries;
        aspects.sAspects.mTransfer = (ColorAspects::Transfer)ca->transfer;
        aspects.sAspects.mMatrixCoeffs = (ColorAspects::MatrixCoeffs)ca->matrix;
        if (!mDev->venc_set_config(&aspects,
                                   (OMX_INDEXTYPE)OMX_QTIIndexConfigDescribeColorAspects)) {
            ALOGW("color aspects r%u p%u t%u m%u rejected", (unsigned)ca->range,
                  (unsigned)ca->primaries, (unsigned)ca->transfer, (unsigned)ca->matrix);
        }
    }

    // Re-query now that both ports carry real geometry. The first query (before
    // venc_set_param) could only give the driver's defaults -- it exists to
    // learn mincount -- so the sizes from it are wrong: 98304 bytes for a
    // 1080x2340 NV12 input, where ~3.8 MB is correct.
    OMX_U32 reMin = 0;
    if (mDev->venc_get_buf_req(&reMin, &mInBufCount, &mInBufSize, 0 /*PORT_INDEX_IN*/)) {
        if (mInBufCount < reMin) {
            mInBufCount = reMin;
        }
    } else {
        ALOGW("re-query of input buffer requirements failed; keeping %u x %u",
              mInBufCount, mInBufSize);
    }
    if (mDev->venc_get_buf_req(&reMin, &mOutBufCount, &mOutBufSize, 1 /*PORT_INDEX_OUT*/)) {
        if (mOutBufCount < reMin) {
            mOutBufCount = reMin;
        }
    } else {
        ALOGW("re-query of output buffer requirements failed; keeping %u x %u",
              mOutBufCount, mOutBufSize);
    }

    // venc_empty_buf() does REQBUFS for the OUTPUT_MPLANE queue inline, but
    // venc_fill_buf() does not do it for CAPTURE_MPLANE -- in the OMX component
    // that happens during buffer allocation, which we do not use. Without it
    // the driver has no capture buffer pool and every ftb is rejected with
    // "Failed to qbuf (ftb) to driver".
    // The engine's async thread indexes m_out_mem_ptr / m_pOutput_pmem with the
    // dequeued V4L2 index, so those arrays must exist and must be the very
    // headers we submit -- it hands the resulting pointer back as clientdata.
    if (!allocBufferArrays(mInBufCount, mOutBufCount)) {
        return C2_NO_MEMORY;
    }

    if (!mDev->venc_reconfig_reqbufs()) {
        ALOGE("venc_reconfig_reqbufs failed");
        return C2_CORRUPTED;
    }

    ALOGI("engine configured %ux%u, in %u x %u bytes, out %u x %u bytes", width, height,
          mInBufCount, mInBufSize, mOutBufCount, mOutBufSize);
    return C2_OK;
}

void C2VencComponent::closeEngine() {
    releaseStaging();
    mYuvChecked = false;
    mYuvCopy = false;
    mYuvNv21 = false;
    mYuvPlanar = false;
    if (mDev == nullptr) {
        return;
    }
    if (mStreaming) {
        mDev->venc_stop();
        mStreaming = false;
    }
    if (mEngineOpened) {
        // venc_close() sets async_thread_force_stop and joins the thread we
        // registered with venc_set_message_thread_id().
        mDev->venc_close();
        mEngineOpened = false;
        mAsyncThreadRunning = false;
    }
    // Only after venc_close() has joined the async thread: it dereferences
    // these arrays on every dequeue, so freeing them earlier is a use-after-free.
    freeBufferArrays();

    delete mDev;
    mDev = nullptr;
}

c2_status_t C2VencComponent::onInit() {
    mSignalledError = false;
    mSawInputEos = false;
    return openEngine();
}

c2_status_t C2VencComponent::onStop() {
    if (mDev != nullptr && mStreaming) {
        mDev->venc_stop();
        mDev->venc_stop_done();
        mStreaming = false;
    }
    mSawInputEos = false;
    {
        std::lock_guard<std::mutex> lock(mLock);
        mInFlight.clear();
        mEosPendingEmpty = false;
        mEosOnFrame = false;
        mInFlightCount = 0;
        mInNext = 0;
        mOutSlots.clear();
        mOutputsSeeded = false;
        releaseInHandles();
    }
    // The next session re-reads the input format from its first frame.
    mInputPathChosen = false;
    mDirectGralloc = false;
    if (mDev != nullptr) {
        mDev->venc_set_meta_mode(false);
    }
    return C2_OK;
}

void C2VencComponent::onReset() {
    (void)onStop();
}

void C2VencComponent::onRelease() {
    closeEngine();
}

c2_status_t C2VencComponent::onFlush_sm() {
    if (mDev != nullptr && mStreaming) {
        // 3 == both ports, matching the engine's flush encoding.
        mDev->venc_flush(3);
    }
    {
        std::lock_guard<std::mutex> lock(mLock);
        mInFlight.clear();
        mEosPendingEmpty = false;
        mEosOnFrame = false;
        mInFlightCount = 0;
        mOutSlots.clear();
        mOutputsSeeded = false;
        releaseInHandles();
    }
    return C2_OK;
}

bool C2VencComponent::seedOutputs(const std::shared_ptr<C2BlockPool> &pool) {
    mPool = pool;
    mOutSlots.assign(mOutBufCount, OutSlot());
    for (uint32_t i = 0; i < mOutBufCount; ++i) {
        if (!requeueOutput(i)) {
            ALOGE("seeding capture slot %u failed", i);
            return false;
        }
    }
    ALOGI("seeded %u capture buffers", mOutBufCount);
    return true;
}

bool C2VencComponent::requeueOutput(uint32_t slot) {
    if (!mPool || slot >= mOutSlots.size() || mDev == nullptr) {
        return false;
    }
    std::shared_ptr<C2LinearBlock> block;
    C2MemoryUsage usage = {C2MemoryUsage::CPU_READ, C2MemoryUsage::CPU_WRITE};
    c2_status_t err = mPool->fetchLinearBlock(mOutBufSize, usage, &block);
    if (err != C2_OK || !block) {
        ALOGE("fetchLinearBlock(%u) for slot %u failed: %d", mOutBufSize, slot, err);
        return false;
    }
    OMX_BUFFERHEADERTYPE *hdr = &m_out_mem_ptr[slot];
    memset(hdr, 0, sizeof(*hdr));
    hdr->nSize = sizeof(*hdr);
    hdr->nAllocLen = block->size();
    hdr->nOffset = block->offset();
    const int fd = block->handle()->data[0];
    m_pOutput_pmem[slot].fd = fd;
    m_pOutput_pmem[slot].size = block->size();
    m_pOutput_pmem[slot].offset = block->offset();
    if (!mDev->venc_fill_buf(hdr, nullptr, slot, fd)) {
        ALOGE("venc_fill_buf failed for slot %u", slot);
        return false;
    }
    mOutSlots[slot].block = block;
    mOutSlots[slot].fd = fd;
    mOutSlots[slot].queued = true;
    return true;
}

void C2VencComponent::process(const std::unique_ptr<C2Work> &work,
                              const std::shared_ptr<C2BlockPool> &pool) {
    processWork(work, pool);
    // SimpleC2Component parks work with workletsProcessed == 0 as pending
    // until finish(); failed work never gets there, so return it now and
    // CCodec reports the error (e.g. an input format the engine rejects)
    // instead of the client hanging.
    if (work->result != C2_OK && work->workletsProcessed == 0u) {
        work->workletsProcessed = 1u;
    }
}

void C2VencComponent::processWork(const std::unique_ptr<C2Work> &work,
                                  const std::shared_ptr<C2BlockPool> &pool) {
    work->result = C2_OK;
    work->workletsProcessed = 0u;
    work->worklets.front()->output.flags = work->input.flags;

    if (mSignalledError) {
        work->result = C2_BAD_VALUE;
        return;
    }
    if (!mEngineOpened) {
        c2_status_t err = openEngine();
        if (err != C2_OK) {
            mSignalledError = true;
            work->result = err;
            return;
        }
    }
    if (!mStreaming) {
        if (mDev->venc_start() != 0) {
            ALOGE("venc_start failed");
            mSignalledError = true;
            work->result = C2_CORRUPTED;
            return;
        }
        mStreaming = true;
    }
    if (!mOutputsSeeded) {
        if (!seedOutputs(pool)) {
            mSignalledError = true;
            work->result = C2_NO_MEMORY;
            return;
        }
        mOutputsSeeded = true;
    }

    const bool eos = (work->input.flags & C2FrameData::FLAG_END_OF_STREAM) != 0;
    if (verboseLog()) {
        ALOGI("work frame %llu ts %lld flags 0x%x buffers %zu",
              (unsigned long long)work->input.ordinal.frameIndex.peeku(),
              (long long)work->input.ordinal.timestamp.peekll(), work->input.flags,
              work->input.buffers.size());
    }
    if (work->input.buffers.empty()) {
        if (eos) {
            mSawInputEos = true;
            bool wait = false;
            {
                std::lock_guard<std::mutex> lock(mLock);
                // Frames still to come out: the EOS must follow them, so this
                // work completes when Venus returns its EOS buffer.
                // mDelivering: a frame already taken off mInFlight whose
                // onWorkDone has not been sent yet must still come first.
                if (!mInFlight.empty() || mDelivering > 0) {
                    mEosPendingEmpty = true;
                    mEosFrameIndex = work->input.ordinal.frameIndex.peeku();
                    wait = true;
                }
            }
            if (wait) {
                mDev->venc_handle_empty_eos_buffer();
                return;
            }
        }
        work->workletsProcessed = 1u;
        return;
    }

    const C2ConstGraphicBlock inBlock = work->input.buffers[0]->data().graphicBlocks().front();
    const C2Handle *inHandle = inBlock.handle();
    if (inHandle == nullptr || inHandle->numFds < 1) {
        ALOGE("input block has no fd");
        mSignalledError = true;
        work->result = C2_CORRUPTED;
        return;
    }
    if (!mLoggedInputFormat) {
        uint32_t gw = 0, gh = 0, gfmt = 0, gstride = 0, ggen = 0, gslot = 0;
        uint64_t gusage = 0, gigbp = 0;
        _UnwrapNativeCodec2GrallocMetadata(inHandle, &gw, &gh, &gfmt, &gusage,
                                           &gstride, &ggen, &gigbp, &gslot);
        ALOGI("input gralloc: %ux%u fmt 0x%x stride %u usage 0x%llx, numFds %d",
              gw, gh, gfmt, gstride, (unsigned long long)gusage, inHandle->numFds);
        mLoggedInputFormat = true;
        mConvGw = gw; mConvGh = gh; mConvFmt = gfmt; mConvStride = gstride;
        mConvUsage = gusage;
    }
    if (!mInputPathChosen) {
        chooseInputPath(inHandle);
    }
    if (!mDirectGralloc && !ensureStaging(mConvGw, mConvGh, mConvFmt, mConvStride)) {
        mSignalledError = true;
        work->result = C2_CORRUPTED;
        return;
    }
    if (!mDirectGralloc && !mConversionNeeded && !mYuvChecked && !checkYuvLayout(inBlock)) {
        mSignalledError = true;
        work->result = C2_CORRUPTED;
        return;
    }

    // Input slot: a ring over the input pool, bounded by what is in flight.
    uint32_t in;
    {
        std::unique_lock<std::mutex> lock(mLock);
        mCv.wait_for(lock, std::chrono::milliseconds(500),
                     [&] { return mInFlightCount < mInBufCount; });
        if (mInFlightCount >= mInBufCount) {
            ALOGE("input pool exhausted (%u in flight)", mInFlightCount);
            work->result = C2_TIMED_OUT;
            return;
        }
        in = mInNext;
        mInNext = (mInNext + 1) % mInBufCount;
        mInFlightCount++;
    }

    const int64_t ts = work->input.ordinal.timestamp.peekll();
    const uint64_t frameIndex = work->input.ordinal.frameIndex.peeku();
    OMX_BUFFERHEADERTYPE *inHdr = &m_inp_mem_ptr[in];
    memset(inHdr, 0, sizeof(*inHdr));
    inHdr->nSize = sizeof(*inHdr);
    inHdr->nTimeStamp = ts;
    if (eos) {
        inHdr->nFlags |= OMX_BUFFERFLAG_EOS;
        mSawInputEos = true;
    }

    int submitFd = inHandle->data[0];
    const uint32_t stageIdx = mStageIon.empty() ? 0 : (in % mStageIon.size());
    bool gpuDone = false;
    if (!mDirectGralloc && mConversionNeeded && !mStageIon.empty() && mGpu) {
        bool ubwc = false;
        gpuDone = gpuConvert(inHandle, mStageIon[stageIdx].data_fd, &ubwc);
        if (!gpuDone) {
            // A GPU that worked at setup and fails now is not worth retrying
            // per frame; linear input can still use libyuv from now on.
            ALOGE("GPU RGB->NV12 failed%s", mRgbUbwc ? " on UBWC input" : "; using libyuv");
            mGpu.reset();
            mGpuFailed = true;
        }
    }
    // libyuv reads linear RGB only: a UBWC frame without the GPU is an error,
    // whichever way the GPU path was lost (setup, unwrap or a failed frame).
    if (!mDirectGralloc && mConversionNeeded && !gpuDone && mRgbUbwc) {
        ALOGE("UBWC RGB input without the GPU conversion");
        std::lock_guard<std::mutex> lock(mLock); mInFlightCount--;
        mSignalledError = true; work->result = C2_CORRUPTED; return;
    }
    if (mDirectGralloc) {
        // Venus reads the gralloc buffer itself; the engine takes fd, size and
        // format from the handle. The clone keeps the fds open until EBD.
        // UnwrapNativeCodec2GrallocHandle() returns a view whose fds belong
        // to the C2 block; take our own copies, released in releaseInHandle().
        native_handle_t *view = UnwrapNativeCodec2GrallocHandle(inHandle);
        native_handle_t *nh = view != nullptr ? native_handle_clone(view) : nullptr;
        if (view != nullptr) native_handle_delete(view);
        if (nh == nullptr || nh->numFds < 1) {
            ALOGE("cannot unwrap the gralloc handle of a direct input");
            if (nh != nullptr) {
                native_handle_close(nh);
                native_handle_delete(nh);
            }
            std::lock_guard<std::mutex> lock(mLock); mInFlightCount--;
            mSignalledError = true; work->result = C2_CORRUPTED; return;
        }
        // base and base_metadata are the producer's mappings (the camera
        // HAL's, for camcorder surfaces): addresses in another process. Left
        // set, libqdMetaData dereferences them instead of mapping fd_metadata
        // and the engine faults in is_ubwc_interlaced().
        auto *ph = reinterpret_cast<private_handle_t *>(nh);
        ph->base = 0;
        ph->base_metadata = 0;
        {
            std::lock_guard<std::mutex> lock(mLock);
            releaseInHandle(in);
            mInHandles[in] = nh;
            mInMeta[in].eType = kMetadataBufferTypeGrallocSource;
            mInMeta[in].pHandle = nh;
        }
        submitFd = nh->data[0];
        inHdr->pBuffer = reinterpret_cast<OMX_U8 *>(&mInMeta[in]);
        inHdr->nFilledLen = sizeof(VideoGrallocMetadata);
        inHdr->nAllocLen = sizeof(VideoGrallocMetadata);
    } else if (gpuDone) {
        submitFd = mStageIon[stageIdx].data_fd;
        inHdr->nFilledLen = mStageSize;
        inHdr->nAllocLen = mStageSize;
    } else if (mConversionNeeded && !mStageIon.empty()) {
        const int srcStrideBytes = (int)(mConvStride * 4);
        const int srcSize = srcStrideBytes * (int)mConvGh;
        void *srcBase = ion_map(submitFd, srcSize);
        if (srcBase == MAP_FAILED) {
            ALOGE("failed to map the %d-byte RGBA input", srcSize);
            std::lock_guard<std::mutex> lock(mLock); mInFlightCount--;
            mSignalledError = true; work->result = C2_CORRUPTED; return;
        }
        uint8_t *dstY = static_cast<uint8_t *>(mStageBase[stageIdx]);
        uint8_t *dstUV = dstY + (size_t)mStageYStride * mStageYScanlines;
        // libyuv names by word order: ABGR = bytes R,G,B,A; ARGB = bytes B,G,R,A.
        const int rc = (mConvFmt == HAL_PIXEL_FORMAT_BGRA_8888 ? libyuv::ARGBToNV12
                                                               : libyuv::ABGRToNV12)(
                static_cast<const uint8_t *>(srcBase), srcStrideBytes, dstY, (int)mStageYStride,
                dstUV, (int)mStageUvStride, (int)mIntf->getWidth(), (int)mIntf->getHeight());
        ion_unmap(submitFd, srcBase, srcSize);
        if (rc != 0) {
            ALOGE("libyuv %sToNV12 failed: %d", mConvFmt == HAL_PIXEL_FORMAT_BGRA_8888 ? "ARGB" : "ABGR",
                  rc);
            std::lock_guard<std::mutex> lock(mLock); mInFlightCount--;
            mSignalledError = true; work->result = C2_CORRUPTED; return;
        }
        do_cache_operations(mStageIon[stageIdx].data_fd);
        submitFd = mStageIon[stageIdx].data_fd;
        inHdr->nFilledLen = mStageSize;
        inHdr->nAllocLen = mStageSize;
    } else if (mYuvCopy && !mStageIon.empty()) {
        const C2GraphicView view = inBlock.map().get();
        if (view.error() != C2_OK) {
            ALOGE("failed to map YUV input: %d", view.error());
            std::lock_guard<std::mutex> lock(mLock); mInFlightCount--;
            mSignalledError = true; work->result = C2_CORRUPTED; return;
        }
        const C2PlanarLayout &layout = view.layout();
        const int w = (int)mIntf->getWidth(), h = (int)mIntf->getHeight();
        uint8_t *dstY = static_cast<uint8_t *>(mStageBase[stageIdx]);
        uint8_t *dstUV = dstY + (size_t)mStageYStride * mStageYScanlines;
        const uint8_t *srcY = view.data()[C2PlanarLayout::PLANE_Y];
        const int srcYStride = layout.planes[C2PlanarLayout::PLANE_Y].rowInc;
        const int srcUvStride = layout.planes[C2PlanarLayout::PLANE_U].rowInc;
        if (mYuvPlanar) {
            libyuv::I420ToNV12(srcY, srcYStride, view.data()[C2PlanarLayout::PLANE_U],
                               srcUvStride, view.data()[C2PlanarLayout::PLANE_V],
                               layout.planes[C2PlanarLayout::PLANE_V].rowInc, dstY,
                               (int)mStageYStride, dstUV, (int)mStageUvStride, w, h);
        } else if (mYuvNv21) {
            libyuv::NV21ToNV12(srcY, srcYStride, view.data()[C2PlanarLayout::PLANE_V],
                               srcUvStride, dstY, (int)mStageYStride, dstUV,
                               (int)mStageUvStride, w, h);
        } else {
            libyuv::CopyPlane(srcY, srcYStride, dstY, (int)mStageYStride, w, h);
            libyuv::CopyPlane(view.data()[C2PlanarLayout::PLANE_U], srcUvStride, dstUV,
                              (int)mStageUvStride, w, (h + 1) / 2);
        }
        do_cache_operations(mStageIon[stageIdx].data_fd);
        submitFd = mStageIon[stageIdx].data_fd;
        inHdr->nFilledLen = mStageSize;
        inHdr->nAllocLen = mStageSize;
    } else {
        const uint32_t sz = mInBufSize ? mInBufSize
                : VENUS_BUFFER_SIZE(COLOR_FMT_NV12, mIntf->getWidth(), mIntf->getHeight());
        inHdr->nFilledLen = sz;
        inHdr->nAllocLen = sz;
    }

    // A sync frame requested with setParameters(): the next frame is an IDR.
    {
        std::unique_lock<std::mutex> ilock = mIntf->lock();
        std::shared_ptr<C2StreamRequestSyncFrameTuning::output> requestSync =
                mIntf->getRequestSync_l();
        ilock.unlock();
        if (requestSync && requestSync->value) {
            C2StreamRequestSyncFrameTuning::output clearSync(0u, C2_FALSE);
            std::vector<std::unique_ptr<C2SettingResult>> failures;
            mIntf->config({&clearSync}, C2_MAY_BLOCK, &failures);
            OMX_CONFIG_INTRAREFRESHVOPTYPE idr;
            memset(&idr, 0, sizeof(idr));
            idr.nSize = sizeof(idr);
            idr.nPortIndex = 1;  // PORT_INDEX_OUT
            idr.IntraRefreshVOP = OMX_TRUE;
            if (!mDev->venc_set_config(&idr, OMX_IndexConfigVideoIntraVOPRefresh)) {
                ALOGW("sync frame request at ts %lld rejected", (long long)ts);
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(mLock);
        mInFlight[ts] = frameIndex;
        if (eos) {
            mEosOnFrame = true;
            mEosTs = ts;
        }
    }
    if (!mDev->venc_empty_buf(inHdr, nullptr, in, submitFd)) {
        ALOGE("venc_empty_buf failed (slot %u ts %lld)", in, (long long)ts);
        std::lock_guard<std::mutex> lock(mLock);
        releaseInHandle(in);
        mInFlight.erase(ts);
        mInFlightCount--;
        mSignalledError = true;
        work->result = C2_CORRUPTED;
        return;
    }
    if (frameIndex < 3 || verboseLog() || eos) {
        ALOGI("ETB slot %u ts %lld frame %llu fd %d len %u", in, (long long)ts,
              (unsigned long long)frameIndex, submitFd, (unsigned)inHdr->nFilledLen);
    }
    // Completion is deferred to onOutputDone() via finish().
}

c2_status_t C2VencComponent::drain(uint32_t drainMode,
                                   const std::shared_ptr<C2BlockPool> &pool) {
    (void)pool;
    if (drainMode == NO_DRAIN || drainMode == DRAIN_CHAIN) {
        return C2_OMITTED;
    }
    if (mDev != nullptr && mStreaming && !mSawInputEos) {
        mDev->venc_handle_empty_eos_buffer();
        mSawInputEos = true;
    }
    return C2_OK;
}

void C2VencComponent::onInputDone(OMX_BUFFERHEADERTYPE *hdr) {
    std::lock_guard<std::mutex> lock(mLock);
    if (m_inp_mem_ptr != nullptr && hdr >= m_inp_mem_ptr && hdr < m_inp_mem_ptr + mInBufCount) {
        releaseInHandle((uint32_t)(hdr - m_inp_mem_ptr));
    }
    if (mInFlightCount > 0) {
        mInFlightCount--;
    }
    mCv.notify_all();
}

void C2VencComponent::onOutputDone(OMX_BUFFERHEADERTYPE *hdr, const ::venc_msg &msg) {
    if (m_out_mem_ptr == nullptr || hdr < m_out_mem_ptr ||
        hdr >= m_out_mem_ptr + mOutArrayCount) {
        ALOGE("output completion outside the capture array; ignoring");
        return;
    }
    const uint32_t slot = (uint32_t)(hdr - m_out_mem_ptr);
    std::shared_ptr<C2LinearBlock> block;
    {
        std::lock_guard<std::mutex> lock(mLock);
        if (slot < mOutSlots.size()) {
            block = std::move(mOutSlots[slot].block);
            mOutSlots[slot].queued = false;
        }
    }
    const size_t len = msg.buf.len;
    const size_t off = msg.buf.offset;
    const int64_t ts = msg.buf.timestamp;
    const bool eos = (msg.buf.flags & OMX_BUFFERFLAG_EOS) != 0;
    const bool csd = (msg.buf.flags & OMX_BUFFERFLAG_CODECCONFIG) != 0;
    // One line per output frame: verbose only, except codec config and EOS.
    if (csd || eos) {
        ALOGI("FBD slot %u len %zu off %zu ts %lld flags 0x%lx%s%s", slot, len, off,
              (long long)ts, msg.buf.flags, csd ? " CSD" : "", eos ? " EOS" : "");
    } else {
        if (verboseLog()) {
            ALOGI("FBD slot %u len %zu off %zu ts %lld flags 0x%lx", slot, len, off,
                  (long long)ts, msg.buf.flags);
        }
    }

    if (block && csd && len > 0) {
        C2WriteView view = block->map().get();
        if (view.error() == C2_OK) {
            auto c = C2StreamInitDataInfo::output::AllocUnique(len, 0u);
            if (c) {
                memcpy(c->m.value, view.data() + off, len);
                std::lock_guard<std::mutex> lock(mLock);
                mCsd = std::move(c);
            }
        }
    } else if (block && len > 0) {
        uint64_t frameIndex = 0;
        bool found = false;
        bool frameEos = false;
        std::unique_ptr<C2StreamInitDataInfo::output> csdOut;
        {
            std::lock_guard<std::mutex> lock(mLock);
            auto it = mInFlight.find(ts);
            if (it == mInFlight.end() && !mInFlight.empty()) {
                it = mInFlight.begin();   // oldest; timestamps are monotonic
            }
            if (it != mInFlight.end()) {
                frameIndex = it->second;
                // The frame that carried the input EOS ends the stream, whether
                // or not Venus flags it; a pending empty EOS work comes after.
                if (mEosOnFrame && it->first == mEosTs) {
                    frameEos = true;
                    mEosOnFrame = false;
                } else if (eos && !mEosPendingEmpty) {
                    frameEos = true;
                }
                mInFlight.erase(it);
                mDelivering++;
                found = true;
            }
            csdOut = std::move(mCsd);
        }
        if (found) {
            if (verboseLog() || frameEos) {
                ALOGI("done frame %llu ts %lld len %zu eos %d", (unsigned long long)frameIndex,
                      (long long)ts, len, frameEos);
            }
            std::shared_ptr<C2Buffer> buffer = createLinearBuffer(block, off, len);
            if (msg.buf.flags & OMX_BUFFERFLAG_SYNCFRAME) {
                buffer->setInfo(std::make_shared<C2StreamPictureTypeMaskInfo::output>(
                        0u, C2Config::SYNC_FRAME));
            }
            finish(frameIndex, [&buffer, &csdOut, frameEos](const std::unique_ptr<C2Work> &work) {
                if (csdOut) {
                    work->worklets.front()->output.configUpdate.push_back(std::move(csdOut));
                }
                work->worklets.front()->output.flags =
                        frameEos ? C2FrameData::FLAG_END_OF_STREAM : (C2FrameData::flags_t)0;
                work->worklets.front()->output.buffers.clear();
                work->worklets.front()->output.buffers.push_back(buffer);
                work->worklets.front()->output.ordinal = work->input.ordinal;
                work->workletsProcessed = 1u;
            });
            std::lock_guard<std::mutex> lock(mLock);
            mDelivering--;
        } else {
            ALOGW("FBD ts %lld matched no in-flight frame; dropped", (long long)ts);
        }
    }

    // Venus's EOS buffer (zero length, or the last frame flagged EOS) is what
    // completes an empty EOS work: only now have all frames come out.
    if (eos) {
        bool pending = false;
        uint64_t eosIndex = 0;
        {
            std::lock_guard<std::mutex> lock(mLock);
            if (mEosPendingEmpty) {
                pending = true;
                eosIndex = mEosFrameIndex;
                mEosPendingEmpty = false;
            }
        }
        if (pending) {
            finish(eosIndex, [](const std::unique_ptr<C2Work> &work) {
                work->worklets.front()->output.flags = C2FrameData::FLAG_END_OF_STREAM;
                work->worklets.front()->output.buffers.clear();
                work->worklets.front()->output.ordinal = work->input.ordinal;
                work->workletsProcessed = 1u;
            });
        }
    }

    // Give the slot straight back to the encoder unless we are tearing down.
    if (mStreaming && !mSignalledError) {
        if (!requeueOutput(slot)) {
            ALOGE("failed to re-queue capture slot %u (eos %d, in flight %zu)", slot, eos,
                  mInFlight.size());
        }
    }
}

int C2VencComponent::async_message_process(void *context, void *message) {
    (void)context;
    if (message == nullptr) {
        return -1;
    }
    ::venc_msg *msg = (::venc_msg *)message;
    if (msg->statuscode != VEN_S_SUCCESS) {
        ALOGE("engine reported status %lu for msg %lu", msg->statuscode, msg->msgcode);
        mSignalledError = true;
    }
    switch (msg->msgcode) {
        case VEN_MSG_OUTPUT_BUFFER_DONE:
            if (msg->buf.clientdata) {
                onOutputDone((OMX_BUFFERHEADERTYPE *)msg->buf.clientdata, *msg);
            }
            break;
        case VEN_MSG_INPUT_BUFFER_DONE:
            onInputDone((OMX_BUFFERHEADERTYPE *)msg->buf.clientdata);
            break;
        case VEN_MSG_FLUSH_INPUT_DONE:
        case VEN_MSG_FLUSH_OUPUT_DONE:
            mCv.notify_all();
            break;
        case VEN_MSG_HW_OVERLOAD:
            ALOGE("hardware overload reported");
            mSignalledError = true;
            break;
        default:
            break;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Factory
//
// IntfImpl is a complete type only in this translation unit, so C2VencStore
// cannot build the interface itself -- this is the store's only way in.
// Shape follows C2SoftAvcEncFactory, except the reflector is injected rather
// than taken from GetCodec2PlatformComponentStore(): the store owns the
// reflector the HAL reflects params through, and the platform store is the
// wrong one inside a vendor HAL process.
// ---------------------------------------------------------------------------

class C2VencComponentFactory : public C2ComponentFactory {
public:
    C2VencComponentFactory(std::shared_ptr<C2ReflectorHelper> helper, C2VencComponent::Codec codec)
        : mHelper(std::move(helper)), mCodec(codec) {}
    ~C2VencComponentFactory() override = default;

    c2_status_t createComponent(c2_node_id_t id,
                                std::shared_ptr<C2Component> *const component,
                                ComponentDeleter deleter) override {
        *component = std::shared_ptr<C2Component>(
                new C2VencComponent(name(), id,
                                    std::make_shared<C2VencComponent::IntfImpl>(mHelper, mCodec)),
                deleter);
        return C2_OK;
    }

    c2_status_t createInterface(c2_node_id_t id,
                                std::shared_ptr<C2ComponentInterface> *const interface,
                                InterfaceDeleter deleter) override {
        *interface = std::shared_ptr<C2ComponentInterface>(
                new SimpleInterface<C2VencComponent::IntfImpl>(
                        name(), id,
                        std::make_shared<C2VencComponent::IntfImpl>(mHelper, mCodec)),
                deleter);
        return C2_OK;
    }

private:
    const char *name() const {
        return componentName(mCodec);
    }

    std::shared_ptr<C2ReflectorHelper> mHelper;
    const C2VencComponent::Codec mCodec;
};

std::unique_ptr<C2ComponentFactory> CreateC2VencFactory(
        const std::string &name, std::shared_ptr<C2ReflectorHelper> helper) {
    if (name == COMPONENT_NAME_AVC) {
        return std::make_unique<C2VencComponentFactory>(std::move(helper),
                                                        C2VencComponent::Codec::AVC);
    }
    if (name == COMPONENT_NAME_HEVC) {
        return std::make_unique<C2VencComponentFactory>(std::move(helper),
                                                        C2VencComponent::Codec::HEVC);
    }
    if (name == COMPONENT_NAME_VP8) {
        return std::make_unique<C2VencComponentFactory>(std::move(helper),
                                                        C2VencComponent::Codec::VP8);
    }
    return nullptr;
}

}  // namespace android
