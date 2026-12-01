/* Compiles the public header as C and checks its declarations' types. Never run. */
#include "vp9e.h"

int vp9e_abi_check_c(void);

int vp9e_abi_check_c(void) {
    uint32_t (*get_version)(void) = vp9e_get_version;
    vp9e_status status = VP9E_OK;
    return (int)status + (get_version != 0);
}
