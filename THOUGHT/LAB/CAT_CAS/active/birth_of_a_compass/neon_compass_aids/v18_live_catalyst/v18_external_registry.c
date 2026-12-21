/*
 * v18_external_registry.c - External module registration bridge for V18 Live Catalyst.
 *
 * Overrides the weak stubs in v11_core_registry.c without modifying a single byte
 * of the frozen v11_modular_core/, v16/, or v17_frontier/ release sources.
 */

#include "../knowability_bridge/v11_modular_core/holo_v11_abi.h"

void v18_register_plugin_live_catalyst_op68(void);
int  v18_admit_op68(const uint8_t *pay, uint32_t pay_len);

void v11_register_external_modules(void) {
    v18_register_plugin_live_catalyst_op68();
}

int v11_external_route_ok(uint32_t opcode, const uint8_t *pay, uint32_t pay_len) {
    if (opcode == 68U) return v18_admit_op68(pay, pay_len);
    return 1;
}
