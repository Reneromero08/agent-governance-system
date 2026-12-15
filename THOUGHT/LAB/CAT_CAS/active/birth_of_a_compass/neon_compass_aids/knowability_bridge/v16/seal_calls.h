#ifndef V16_SEAL_CALLS_H
#define V16_SEAL_CALLS_H
#include "holo_v11_abi.h"

void v16_arm(uint32_t opcode, uint32_t flags, const uint8_t *payload, uint32_t bytes);
void v16_result(uint32_t mask, const uint32_t solution[8], const uint8_t selected[32]);
void v16_finish(void);
void v16_putc(char c);
void v16_puts(const char *s);
void v16_sha(const uint8_t d[32]);
void v16_decimal(uint32_t n);
void v16_begin(void);
void v16_end(void);

/* Only the OP57 and registry translation units opt in. */
#ifdef V16_SEAL_CALLER
#define v11_serial_putc v16_putc
#define v11_serial_puts v16_puts
#define v11_serial_put_sha v16_sha
#define v11_serial_put_u32 v16_decimal
#define v11_emit_json_begin v16_begin
#define v11_emit_json_end v16_end
#endif
#endif
