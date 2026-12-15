/* The pinned SHA-256 block compressor lives in the legacy translation unit.
 * All callers cap the transcript at 16 native OP57 results and one OP18. */
#ifndef V16_SEAL_STREAM_H
#define V16_SEAL_STREAM_H
#include <stdint.h>
typedef struct {
    uint32_t state[8], size;
    uint8_t block[64];
    uint8_t eligible, active;
} V16Seal;

static uint32_t seal_u32(const uint8_t *p) {
    return p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}
static int seal_eligible(uint32_t op, uint32_t flags, const uint8_t *p, uint32_t size) {
    if (flags != 1U) return 0;
    if (op == 57U) return size == 5984U;
    if (op != 18U || size < 4U) return 0;
    uint32_t count=seal_u32(p);
    if (!count || count > 16U || size != 4U+count*5992U) return 0;
    for (uint32_t i=0; i<count; ++i) {
        const uint8_t *desc=p+4U+i*5992U;
        if (seal_u32(desc)!=57U || seal_u32(desc+4)!=5984U) return 0;
    }
    return 1;
}
static void seal_pack(uint8_t result[49], uint32_t mask, const uint32_t solution[8],
                      const uint8_t selected[32]) {
    result[0]=(uint8_t)mask;
    for (unsigned i=0; i<8; ++i) {
        result[2*i+1]=(uint8_t)solution[i];
        result[2*i+2]=(uint8_t)(solution[i]>>8);
    }
    for (unsigned i=0; i<32; ++i) result[i+17]=selected[i];
}
static void seal_init(V16Seal *s) {
    const uint32_t initial[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    for (unsigned i=0; i<8; ++i) s->state[i]=initial[i];
    s->size=0;
    s->active=1;
}
static void seal_add(V16Seal *s, uint8_t b) {
    s->block[s->size & 63U]=b;
    if (!(++s->size & 63U)) sha256_compress(s->state, s->block);
}
static void seal_close(V16Seal *s) {
    uint64_t bits=(uint64_t)s->size*8U;
    seal_add(s,0x80);
    while ((s->size & 63U) != 56U) seal_add(s,0);
    for (unsigned i=0; i<8; ++i) seal_add(s,(uint8_t)(bits >> (56U-8U*i)));
    for (unsigned i=0; i<32; ++i)
        s->block[i]=(uint8_t)(s->state[i/4] >> (24U-8U*(i%4)));
    s->active=s->eligible=0;
}
#endif
