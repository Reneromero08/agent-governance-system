/* Optional sealed transport, built only for the explicitly selected guest.
 * The byte stream of the original serializers is hashed before any bytes are
 * suppressed. Other packet families keep their ordinary serial interface.
 * The baseline implementation also supplies the pinned SHA-256 compressor. */
#include "serial_guest.c"
#include "seal_calls.h"

#include "seal_stream.h"

static V16Seal seal;
_Static_assert(sizeof seal <= 104U, "Account for all persistent seal storage");

void v16_arm(uint32_t opcode, uint32_t flags, const uint8_t *payload, uint32_t bytes) {
    seal.eligible=(uint8_t)seal_eligible(opcode,flags,payload,bytes);
}

void v16_result(uint32_t mask, const uint32_t solution[8], const uint8_t selected[32]) {
    if (!seal.eligible) return;
    if (!seal.active) {
        seal_init(&seal);
        v16_write("CQS1", 4U);
    }
    uint8_t result[49];
    seal_pack(result,mask,solution,selected);
    v16_write((const char *)result, sizeof result);
}

void v16_finish(void) {
    if (!seal.active) return;
    seal_close(&seal);
    v16_write((const char *)seal.block,32U);
}

void v16_putc(char c) {
    if (seal.active) seal_add(&seal,(uint8_t)c);
    else v11_serial_putc(c);
}
void v16_puts(const char *s) {
    if (!seal.active) { v11_serial_puts(s); return; }
    while (*s) seal_add(&seal,(uint8_t)*s++);
}
void v16_sha(const uint8_t d[32]) {
    if (!seal.active) { v11_serial_put_sha(d); return; }
    static const char digits[]="0123456789abcdef";
    for (unsigned i=0; i<32; ++i) {
        seal_add(&seal,digits[d[i]>>4]);
        seal_add(&seal,digits[d[i]&15U]);
    }
}
void v16_decimal(uint32_t n) {
    if (!seal.active) { v11_serial_put_u32(n); return; }
    uint8_t digits[10];
    unsigned count=0;
    do {
        digits[count++]=(uint8_t)('0'+n%10U);
        n/=10U;
    } while (n);
    while (count) seal_add(&seal,digits[--count]);
}
void v16_begin(void) {
    if (!seal.active) { v11_emit_json_begin(); return; }
    v16_puts(v11_get_in_pipeline() ? "STAGE_JSON_BEGIN\n" : "QEMU_JSON_BEGIN\n");
}
void v16_end(void) {
    if (!seal.active) { v11_emit_json_end(); return; }
    v16_puts(v11_get_in_pipeline() ? "\nSTAGE_JSON_END\n" : "\nQEMU_JSON_END\n");
}
