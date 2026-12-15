/* Scope: only the guest's immutable, seeded, single-writer tape format.
 * Save the mutable bus separately. The work region and suffix must match
 * the seed before every call. Never overwrite an unrecognized preimage. */
#ifndef V16_SEED_RESTORE_H
#define V16_SEED_RESTORE_H
#include <stdint.h>
static uint32_t v16_tape_seed;
static uint32_t v16_lcg(uint32_t z) {
    return 1664525U*z+1013904223U;
}

static uint32_t v16_differences(const volatile uint32_t *tape, uint32_t z) {
    uint32_t work=0, tail=0;
    unsigned i=0;
    for (; i<HOLO_V11_BUS_BASE; ++i) {
        z=v16_lcg(z);
        work|=tape[i]^z;
    }
    for (; i<HOLO_V11_BUS_BASE+HOLO_V11_BUS_WORDS; ++i) z=v16_lcg(z);
    for (; i<HOLO_V11_TAPE_CELLS; ++i) {
        z=v16_lcg(z);
        tail|=tape[i]^z;
    }
    return (work!=0U) | ((uint32_t)(tail!=0U)<<1);
}

static int v16_rebuild(volatile uint32_t *tape, uint32_t z, const uint32_t *bus) {
    uint32_t error=0;
    for (uint32_t i=0; i<HOLO_V11_TAPE_CELLS; ++i) {
        z=v16_lcg(z);
        uint32_t value=(i>=HOLO_V11_BUS_BASE && i<HOLO_V11_BUS_BASE+HOLO_V11_BUS_WORDS)
                      ? bus[i-HOLO_V11_BUS_BASE] : z;
        tape[i]=value;
        error|=tape[i]^value;
    }
    return error==0;
}
#endif
