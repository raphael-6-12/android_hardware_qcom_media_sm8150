/*
 * Codec2 HAL service for LineageOS external/v4l2_codec2 on the sm8150 standard
 * V4L2 stateful decoder node (msm_vidc_vdec_std, /dev/video8).
 *
 * external/v4l2_codec2/service registers over AIDL only. Codec2Client uses
 * one transport for the whole framework, and on this device that is HIDL
 * (ro.vendor.api_level < 202404, media.c2.hal.selection unset; see
 * ../c2-venc/src/service.cpp), so that service would be invisible. This one
 * wraps the same V4L2ComponentStore in the HIDL 1.2 ComponentStore, like
 * c2-venc does with its own store.
 */
#include <signal.h>

#include <C2Component.h>
#include <binder/ProcessState.h>
#include <codec2/hidl/1.2/ComponentStore.h>
#include <hidl/HidlTransportSupport.h>
#include <linux/seccomp.h>
#include <log/log.h>
#include <minijail.h>
#include <v4l2_codec2/v4l2/V4L2ComponentStore.h>

#undef LOG_TAG
#define LOG_TAG "sm8150-c2-v4l2-service"

static constexpr char kBaseSeccompPolicyPath[] =
        "/vendor/etc/seccomp_policy/"
        "android.hardware.media.c2-default-seccomp_policy";
// Installed by c2-venc; covers the V4L2 poll thread's syscalls as well.
static constexpr char kExtSeccompPolicyPath[] =
        "/vendor/etc/seccomp_policy/"
        "android.hardware.media.c2-extended-seccomp_policy";

static constexpr int kThreadCount = 8;

// "default" and "software" belong to the QTI service, "default1" to Dolby and
// "default2" to c2-venc; the compatibility matrix allows default[0-9]*.
static constexpr char kInstanceName[] = "default3";

// init only reports "received SIGSYS" for a seccomp kill; log the syscall.
static void logSeccompKill(int sig, siginfo_t *info, void *) {
    if (info != nullptr && info->si_code == SYS_SECCOMP)
        ALOGE("SECCOMP blocked syscall %d (arch 0x%x)", info->si_syscall, info->si_arch);
    signal(sig, SIG_DFL);
    raise(sig);
}

int main(int /*argc*/, char ** /*argv*/) {
    struct sigaction sa = {};
    sa.sa_sigaction = logSeccompKill;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSYS, &sa, nullptr);

    signal(SIGPIPE, SIG_IGN);
    android::SetUpMinijail(kBaseSeccompPolicyPath, kExtSeccompPolicyPath);

    android::ProcessState::initWithDriver("/dev/vndbinder");
    android::ProcessState::self()->startThreadPool();
    android::hardware::configureRpcThreadpool(kThreadCount, true /*callerWillJoin*/);

    using ::android::hardware::media::c2::V1_2::IComponentStore;
    using ::android::hardware::media::c2::V1_2::utils::ComponentStore;

    android::sp<IComponentStore> store = new ComponentStore(android::V4L2ComponentStore::Create());
    if (store->registerAsService(kInstanceName) != android::OK) {
        ALOGE("cannot register IComponentStore as \"%s\"", kInstanceName);
        return 1;
    }
    ALOGD("IComponentStore registered as \"%s\"", kInstanceName);

    android::hardware::joinRpcThreadpool();
    return 0;
}
