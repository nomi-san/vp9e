// Compiles the public header as C++, which takes its declarations through the extern "C" guard,
// and checks that every function is noexcept. Never run.
#include "vp9e.h"

static_assert(noexcept(vp9e_get_version()), "vp9e_get_version is noexcept");
static_assert(noexcept(vp9e_get_last_error_message()), "vp9e_get_last_error_message is noexcept");
static_assert(noexcept(vp9e_query_caps(0, 0, nullptr)), "vp9e_query_caps is noexcept");
static_assert(noexcept(vp9e_session_create(nullptr, nullptr)), "vp9e_session_create is noexcept");
static_assert(noexcept(vp9e_session_destroy(nullptr)), "vp9e_session_destroy is noexcept");
static_assert(noexcept(vp9e_reconfigure(nullptr, nullptr)), "vp9e_reconfigure is noexcept");
static_assert(noexcept(vp9e_get_codec_string(nullptr, nullptr, 0)),
              "vp9e_get_codec_string is noexcept");
static_assert(noexcept(vp9e_invalidate_frames(nullptr, 0, 0)),
              "vp9e_invalidate_frames is noexcept");
static_assert(noexcept(vp9e_encode(nullptr, nullptr, nullptr)), "vp9e_encode is noexcept");
static_assert(noexcept(vp9e_lock_output(nullptr, 0, 0, nullptr)), "vp9e_lock_output is noexcept");
static_assert(noexcept(vp9e_unlock_output(nullptr, 0)), "vp9e_unlock_output is noexcept");
static_assert(noexcept(vp9e_register_input(nullptr, nullptr, nullptr)),
              "vp9e_register_input is noexcept");
static_assert(noexcept(vp9e_unregister_input(nullptr, 0)), "vp9e_unregister_input is noexcept");
static_assert(noexcept(vp9e_set_completion_event(nullptr, 0, nullptr)),
              "vp9e_set_completion_event is noexcept");
static_assert(noexcept(vp9e_set_process_gpu_priority(0, nullptr)),
              "vp9e_set_process_gpu_priority is noexcept");

int vp9e_abi_check_cpp();

int vp9e_abi_check_cpp() {
    uint32_t (*get_version)() = vp9e_get_version;
    const char *(*get_last_error_message)() = vp9e_get_last_error_message;
    vp9e_status (*query_caps)(vp9e_runtime, uint32_t, vp9e_caps *) = vp9e_query_caps;
    vp9e_status (*session_create)(const vp9e_session_params *, vp9e_session **) =
        vp9e_session_create;
    void (*session_destroy)(vp9e_session *) = vp9e_session_destroy;
    vp9e_status (*reconfigure)(vp9e_session *, const vp9e_rate_change *) = vp9e_reconfigure;
    vp9e_status (*get_codec_string)(vp9e_session *, char *, size_t) = vp9e_get_codec_string;
    vp9e_status (*invalidate_frames)(vp9e_session *, uint64_t, uint64_t) = vp9e_invalidate_frames;
    vp9e_status (*encode)(vp9e_session *, const vp9e_encode_params *, uint64_t *) = vp9e_encode;
    vp9e_status (*lock_output)(vp9e_session *, uint64_t, uint32_t, vp9e_output *) =
        vp9e_lock_output;
    vp9e_status (*unlock_output)(vp9e_session *, uint64_t) = vp9e_unlock_output;
    vp9e_status (*register_input)(vp9e_session *, void *, uint32_t *) = vp9e_register_input;
    vp9e_status (*unregister_input)(vp9e_session *, uint32_t) = vp9e_unregister_input;
    vp9e_status (*set_completion_event)(vp9e_session *, uint64_t, void *) =
        vp9e_set_completion_event;
    vp9e_status (*set_process_gpu_priority)(vp9e_gpu_priority, vp9e_gpu_priority *) =
        vp9e_set_process_gpu_priority;
    vp9e_status status = VP9E_ERROR_UNSUPPORTED;
    vp9e_runtime runtime = VP9E_RUNTIME_CUDA + VP9E_RUNTIME_VULKAN;
    vp9e_format format = VP9E_FORMAT_NV12 + VP9E_FORMAT_BGRA + VP9E_FORMAT_D3D11_TEXTURE +
                         VP9E_FORMAT_P010 + VP9E_FORMAT_RGBA16F + VP9E_FORMAT_RGB10A2;
    vp9e_color color = VP9E_COLOR_BT709 + VP9E_COLOR_BT2020_PQ;
    size_t codec_string_size = VP9E_CODEC_STRING_SIZE;
    uint32_t flags = VP9E_ENCODE_FORCE_KEY | VP9E_FRAME_KEY | VP9E_FRAME_REPLACED |
                     VP9E_FRAME_REFINEMENT_PENDING | VP9E_FRAME_CODED_AGAIN;
    uint32_t timeout = VP9E_INFINITE;
    vp9e_rate_mode rate_mode = VP9E_RATE_CONSTANT_Q + VP9E_RATE_CBR;
    vp9e_vbv_unit vbv_unit = VP9E_VBV_FRAMES + VP9E_VBV_MILLISECONDS;
    vp9e_preset preset = VP9E_PRESET_DEFAULT + VP9E_PRESET_P1 + VP9E_PRESET_P2 + VP9E_PRESET_P3 +
                         VP9E_PRESET_P4 + VP9E_PRESET_P5 + VP9E_PRESET_P6 + VP9E_PRESET_P7;
    vp9e_tuning tuning = VP9E_TUNING_ULTRA_LOW_LATENCY + VP9E_TUNING_LOW_LATENCY;
    vp9e_content content = VP9E_CONTENT_DEFAULT + VP9E_CONTENT_SCREEN;
    vp9e_gpu_priority priority = VP9E_GPU_PRIORITY_DEFAULT + VP9E_GPU_PRIORITY_IDLE +
                                 VP9E_GPU_PRIORITY_BELOW_NORMAL + VP9E_GPU_PRIORITY_NORMAL +
                                 VP9E_GPU_PRIORITY_ABOVE_NORMAL + VP9E_GPU_PRIORITY_HIGH +
                                 VP9E_GPU_PRIORITY_REALTIME;
    return static_cast<int>(status) + (get_version != nullptr) +
           (get_last_error_message != nullptr) + (query_caps != nullptr) +
           (session_create != nullptr) + (session_destroy != nullptr) +
           (reconfigure != nullptr) + (get_codec_string != nullptr) +
           (invalidate_frames != nullptr) + (encode != nullptr) +
           (lock_output != nullptr) +
           (unlock_output != nullptr) +
           (register_input != nullptr) + (unregister_input != nullptr) +
           (set_completion_event != nullptr) + (set_process_gpu_priority != nullptr) +
           static_cast<int>(runtime + format + color + static_cast<uint32_t>(codec_string_size) + flags + timeout + rate_mode + vbv_unit + preset + tuning + content + priority);
}
