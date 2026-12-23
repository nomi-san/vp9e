/* Compiles the public header as C and checks its declarations' types. Never run. */
#include "vp9e.h"

int vp9e_abi_check_c(void);

int vp9e_abi_check_c(void) {
    uint32_t (*get_version)(void) = vp9e_get_version;
    const char *(*get_last_error_message)(void) = vp9e_get_last_error_message;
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
    return (int)status + (get_version != 0) + (get_last_error_message != 0) + (query_caps != 0) +
           (session_create != 0) + (session_destroy != 0) + (reconfigure != 0) +
           (get_codec_string != 0) + (invalidate_frames != 0) + (encode != 0) +
           (lock_output != 0) + (unlock_output != 0) + (register_input != 0) +
           (unregister_input != 0) +
           (set_completion_event != 0) + (set_process_gpu_priority != 0) + (int)(runtime + format + color + (uint32_t)codec_string_size + flags + timeout + rate_mode + vbv_unit + preset + tuning + content + priority);
}
