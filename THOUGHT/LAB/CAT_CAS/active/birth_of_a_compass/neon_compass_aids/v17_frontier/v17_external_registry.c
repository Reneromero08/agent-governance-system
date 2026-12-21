/*
 * v17_external_registry.c - External module registration bridge for V17 Frontier.
 *
 * Overrides the weak stubs in v11_core_registry.c without modifying a single byte
 * of the frozen v11_modular_core/ or v16/ release sources.
 */

#include "../knowability_bridge/v11_modular_core/holo_v11_abi.h"

void v17_register_plugin_space_cliff_op65(void);
void v17_register_plugin_catalytic_frontiers_op66(void);
void v17_register_plugin_primon267_op67(void);

int v17_admit_op65(const uint8_t *pay, uint32_t pay_len);
int v17_admit_op66(const uint8_t *pay, uint32_t pay_len);
int v17_admit_op67(const uint8_t *pay, uint32_t pay_len);

void v11_register_external_modules(void) {
    v17_register_plugin_space_cliff_op65();
    v17_register_plugin_catalytic_frontiers_op66();
    v17_register_plugin_primon267_op67();
}

int v11_external_route_ok(uint32_t opcode, const uint8_t *pay, uint32_t pay_len) {
    if (opcode == 65U) return v17_admit_op65(pay, pay_len);
    if (opcode == 66U) return v17_admit_op66(pay, pay_len);
    if (opcode == 67U) return v17_admit_op67(pay, pay_len);
    return 1;
}
