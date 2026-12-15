/* Private fixed-model queue. The complete 4864-byte model is immutable
 * within one packet. No memoized state survives admission of the next one.
 * Direct operation only. No other leaf can run inside the queue. */
#ifndef V16_FIXED_MODEL_H
#define V16_FIXED_MODEL_H
#include <stdint.h>
#define F61_LIMIT 16384U
#define F61_HEAD 4908U
#define F61_JOB 1084U
#define F61_MAGIC 0x31313646U
_Static_assert(HOLO_V11_TAPE_CELLS==4096U && HOLO_V11_WORK_BYTES==16000U,"Tape shape");

typedef struct {
    uint64_t sse,energy;
    uint32_t maximum,dpr_low,dpr_full,seed,commits,captured,failed,ready;
    uint8_t record[49],original[32],flipped[32],full[32];
} F61State;
static F61State f61;

static void f61_copy(uint8_t *out,const uint8_t *src,uint32_t n) {
    for (uint32_t i=0; i<n; ++i) out[i]=src[i];
}

static uint32_t f61_step(uint32_t z) {
    return z*1664525U+1013904223U;
}

/* Check every primary and diagnostic cell, including the bus and suffix.
 * A failed entry check must leave the unknown preimage alone. */
static int f61_closed(const volatile uint32_t *t,const volatile uint32_t *d) {
    uint32_t z=f61.seed, diff=0;
    for (unsigned i=0; i<4096; ++i) {
        z=f61_step(z);
        diff|=t[i]^z;
        diff|=d[i]^z^0xa5a55a5aU;
    }
    return !diff;
}

static void f61_rollback(volatile uint32_t *t,volatile uint32_t *d) {
    uint32_t z=f61.seed;
    for (unsigned i=0; i<4096; ++i) {
        z=f61_step(z);
        t[i]=z;
        d[i]=z^0xa5a55a5aU;
    }
}

static void f61_result(uint32_t mask,const uint32_t solution[8],const uint8_t selected[32]) {
    ++f61.captured;
    seal_pack(f61.record,mask,solution,selected);
}

#if F61_REUSE_TAPE
/* Cache only digests of known states. Both toggles still execute per job.
 * Check the entire diagnostic input on each reuse. A bad state poisons
 * the complete packet even if another write later cancels the difference. */
static void f61_diagnostic(const volatile uint32_t *d,uint32_t toggle,uint8_t out[32]) {
    uint32_t z=f61.seed, bad=0;
    for (unsigned i=0; i<4000; ++i) {
        z=f61_step(z);
        bad|=d[i]^z^0xa5a55a5aU^(i==57U?toggle:0U);
    }
    f61.failed|=bad!=0U;
    uint8_t *slot=toggle?f61.flipped:f61.original;
    if (!f61.ready || bad)
        v11_sha256_bytes((const uint8_t *)d,HOLO_V11_WORK_BYTES,out);
    if (!f61.ready) f61_copy(slot,out,32);
    else if (!bad) f61_copy(out,slot,32);
}

static void f61_after(const volatile uint32_t *t,const volatile uint32_t *d,
                      uint32_t length,uint8_t out[32]) {
    if (length==HOLO_V11_TAPE_BYTES && f61_closed(t,d)) {
        f61_copy(out,f61.full,32);
    } else {
        f61.failed=1;
        v11_sha256_bytes((const uint8_t *)t,length,out);
    }
}
#endif

/* Four decimal characters per uint32 long-division pass. No uint64 helper. */
#if F61_DECIMAL
static void f61_decimal(uint64_t value) {
    uint16_t digits[5];
    unsigned used=0;
    do {
        uint64_t q=0;
        uint32_t rem=0;
        for (unsigned i=0; i<4; ++i) {
            uint32_t limb=(rem<<16)|(uint16_t)(value>>(48U-16U*i));
            q=(q<<16)|(limb/10000U);
            rem=limb%10000U;
        }
        digits[used++]=(uint16_t)rem;
        value=q;
    } while (value);
    v16_decimal(digits[--used]);
    while (used) {
        uint32_t x=digits[--used];
        v16_putc('0'+x/1000U);
        v16_putc('0'+(x/100U)%10U);
        v16_putc('0'+(x/10U)%10U);
        v16_putc('0'+x%10U);
    }
}
#endif
#endif
