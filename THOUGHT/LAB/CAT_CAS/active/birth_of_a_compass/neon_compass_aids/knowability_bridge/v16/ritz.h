/* Destructive projection at the last use of each Lanczos coordinate.
 * The first 16 rows hold the low and high halves of 8 signed projections.
 * Consume the ranks in order. Writing row r cannot clobber any later
 * rank's source rows 2*(r+1) and above. No type punning or wider alias. */
#ifndef V16_RITZ_H
#define V16_RITZ_H
#include <stdint.h>
_Static_assert(2U*LAN_KEEP<=LAN_M && K2_MAX_VECS<=LAN_M,"Insufficient shared rows");

static void v16_project(int16_t q[][K2_MAX_NP], const int32_t v[][LAN_M],
                        const uint32_t order[LAN_M], uint32_t size, uint64_t norm[LAN_KEEP]) {
    for (uint32_t r=0; r<LAN_KEEP; ++r) norm[r]=0;
    for (uint32_t i=0; i<size; ++i) {
        int32_t tmp[LAN_KEEP];
        for (uint32_t r=0; r<LAN_KEEP; ++r) {
            int64_t acc=0;
            for (uint32_t j=0; j<LAN_M; ++j)
                acc+=(int64_t)v[j][order[r]]*(int64_t)q[j][i];
            tmp[r]=(int32_t)(acc>>12);
            norm[r]+=(uint64_t)((int64_t)tmp[r]*tmp[r]);
        }
        for (uint32_t r=0; r<LAN_KEEP; ++r) {
            uint32_t word=(uint32_t)tmp[r];
            q[2*r][i]=(int16_t)(word&65535U);
            q[2*r+1][i]=(int16_t)(word>>16);
        }
    }
}

static void v16_extract(int16_t q[][K2_MAX_NP], int32_t *x, uint32_t size,
                        uint32_t r, uint64_t norm) {
    uint32_t rn=k2_isqrt64(norm);
    if (!rn) rn=1;
    uint32_t shift=0;
    while ((rn>>shift)>65535U) ++shift;
    uint32_t inv=(16384U*1024U)/(rn>>shift);
    for (uint32_t i=0; i<size; ++i) {
        uint32_t bits=(uint16_t)q[2*r][i] | (uint32_t)(uint16_t)q[2*r+1][i]<<16;
        int32_t value=(int32_t)(((int64_t)((int32_t)bits>>shift)*inv)>>10);
        if (value>32767) value=32767;
        if (value< -32767) value= -32767;
        q[r][i]=(int16_t)value;
        x[i]=value*4;
    }
}
#endif
