// Compiles the public header as C++, which takes its declarations through the extern "C" guard.
// Never run.
#include "vp9e.h"

int vp9e_abi_check_cpp();

int vp9e_abi_check_cpp() {
    uint32_t (*get_version)() = vp9e_get_version;
    const char *(*get_last_error_message)() = vp9e_get_last_error_message;
    vp9e_status (*query_caps)(vp9e_runtime, uint32_t, vp9e_caps *) = vp9e_query_caps;
    vp9e_status (*session_create)(const vp9e_session_params *, vp9e_session **) =
        vp9e_session_create;
    void (*session_destroy)(vp9e_session *) = vp9e_session_destroy;
    vp9e_status (*encode)(vp9e_session *, const vp9e_encode_params *, uint64_t *) = vp9e_encode;
    vp9e_status (*lock_output)(vp9e_session *, uint64_t, uint32_t, vp9e_output *) =
        vp9e_lock_output;
    vp9e_status (*unlock_output)(vp9e_session *, uint64_t) = vp9e_unlock_output;
    vp9e_status status = VP9E_ERROR_INVALID_ARGUMENT;
    vp9e_runtime runtime = VP9E_RUNTIME_CUDA + VP9E_RUNTIME_VULKAN;
    vp9e_format format = VP9E_FORMAT_NV12 + VP9E_FORMAT_BGRA;
    uint32_t flags = VP9E_ENCODE_FORCE_KEY | VP9E_FRAME_KEY;
    uint32_t timeout = VP9E_INFINITE;
    return static_cast<int>(status) + (get_version != nullptr) +
           (get_last_error_message != nullptr) + (query_caps != nullptr) +
           (session_create != nullptr) + (session_destroy != nullptr) + (encode != nullptr) +
           (lock_output != nullptr) + (unlock_output != nullptr) +
           static_cast<int>(runtime + format + flags + timeout);
}
