/* Test-only R601 inner loop. The caller checks the enclosing tape and
 * independently verifies the complete trace before accepting any result. */
#ifndef V16_REVERSIBLE_CHAIN_H
#define V16_REVERSIBLE_CHAIN_H
#include "reversible.h"
#include "seal_stream.h"

typedef struct {
    uint32_t state,steps;
    R60Pair value;
    uint8_t hash[32];
} R60End;

static void r60_absorb(V16Seal *ctx, uint32_t word) {
    for (unsigned i=0; i<4; ++i) seal_add(ctx,(uint8_t)(word>>(8*i)));
}

/* On refusal leave the caller's result untouched. Limit the SHA stream to
 * 12,000,000 bytes and the input to 8,216 bytes before computing offsets. */
static int r60_run(volatile uint32_t *tape, const uint8_t *p, uint32_t size, R60End *out) {
    if (size<24U || r60_load(p)!=0x31303652U) return 0;
    uint32_t count=r60_load(p+4), n=r60_load(p+8), s=r60_load(p+12);
    R60Pair value={r60_load(p+16),r60_load(p+20)};
    if (!count || count>1000000U || !n || n>128U || size!=24U+64U*n || !s ||
        !((value.x|value.y)&1U)) return 0;
    R60Map maps[16];
    for (uint32_t i=0; i<16; ++i)
        if (!r60_compile(p+24U+4U*n*i,n,&maps[i])) return 0;
    V16Seal trace;
    seal_init(&trace);
    for (uint32_t k=0; k<count; ++k) {
        s=r60_next(s);
        R60Route r=r60_route(s);
        if (r.i>=4000U || r.j>=4000U || r.program>=16U ||
            !r60_stage(tape+r.i,tape+r.j,maps[r.program],&value)) return 0;
        r60_absorb(&trace,s);
        r60_absorb(&trace,value.x);
        r60_absorb(&trace,value.y);
    }
    seal_close(&trace);
    out->state=s;
    out->steps=count;
    out->value=value;
    for (uint32_t i=0; i<32; ++i) out->hash[i]=trace.block[i];
    return 1;
}
#endif
