/* Adaptive physical routing for R601. A set bit grants access to that
 * occupied word. Two disjoint-in-time policies can overlap in space.
 * Neither bitmap describes the contents of the underlying cells. */
#ifndef V16_OCCUPIED_H
#define V16_OCCUPIED_H
#include "reversible.h"

#if R62_PICK < 0 || R62_PICK > 3
#error unsupported selection method
#endif

typedef struct {
    uint16_t count;
#if R62_PICK == 1
    uint16_t end[125];
#elif R62_PICK == 2
    uint16_t first[250];
#elif R62_PICK == 3
    uint16_t position[4000];
#endif
} R62Index;

static uint32_t r62_ones(uint32_t z) {
    z-=(z>>1)&0x55555555U;
    z=(z&0x33333333U)+((z>>2)&0x33333333U);
    z=(z+(z>>4))&0x0f0f0f0fU;
    return (z*0x01010101U)>>24;
}

static int r62_build(R62Index *d,const uint8_t *mask) {
    uint32_t count=0;
    for (uint32_t w=0;w<125U;++w) {
        uint32_t bits=r60_load(mask+4*w);
#if R62_PICK >= 2
        while (bits) {
            uint16_t pos=(uint16_t)(32U*w+(uint32_t)__builtin_ctz(bits));
#if R62_PICK == 2
            if (!(count&15U)) d->first[count/16U]=pos;
#else
            d->position[count]=pos;
#endif
            ++count;
            bits&=bits-1U;
        }
#else
        count+=r62_ones(bits);
#if R62_PICK == 1
        d->end[w]=(uint16_t)count;
#endif
#endif
    }
    d->count=(uint16_t)count;
    return count>=2U;
}

static uint32_t r62_select(const R62Index *d,const uint8_t *mask,uint32_t k) {
    if (k>=d->count) return 4000U;
    if (d->count==4000U) return k;
#if R62_PICK == 3
    (void)mask;
    return d->position[k];
#else
    uint32_t w=0, keep=~0U;
#if R62_PICK == 2
    uint32_t start=d->first[k/16U];
    w=start/32U;
    keep<<=start%32U;
    k%=16U;
#elif R62_PICK == 1
    uint32_t hi=125;
    while (w<hi) {
        uint32_t mid=w+(hi-w)/2;
        if (d->end[mid]<=k) w=mid+1;
        else hi=mid;
    }
    if (w) k-=d->end[w-1];
#endif
    for (;w<125U;++w) {
        uint32_t bits=r60_load(mask+4*w)&keep;
        uint32_t n=r62_ones(bits);
        if (k<n) {
            while (k) { bits&=bits-1U; --k; }
            return 32U*w+(uint32_t)__builtin_ctz(bits);
        }
#if R62_PICK == 1
        return 4000U;
#else
        k-=n;
        keep=~0U;
#endif
    }
    return 4000U;
#endif
}

static int r62_allowed(const uint8_t *mask,uint32_t i) {
    return i<4000U && ((mask[i/8U]>>(i%8U))&1U);
}

static R60Route r62_route(const R62Index *d,const uint8_t *mask,uint32_t s) {
    uint32_t n=d->count;
    uint32_t a=s%n;
    uint32_t b=(a+1U+(s>>16)%(n-1U))%n;
    R60Route r={r62_select(d,mask,a),r62_select(d,mask,b),s>>28};
    return r;
}
#endif
