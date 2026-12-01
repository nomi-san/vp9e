// Compiles the public header as C++, which takes its declarations through the extern "C" guard.
// Never run.
#include "vp9e.h"

int vp9e_abi_check_cpp();

int vp9e_abi_check_cpp() {
    uint32_t (*get_version)() = vp9e_get_version;
    vp9e_status status = VP9E_ERROR_INVALID_ARGUMENT;
    return static_cast<int>(status) + (get_version != nullptr);
}
