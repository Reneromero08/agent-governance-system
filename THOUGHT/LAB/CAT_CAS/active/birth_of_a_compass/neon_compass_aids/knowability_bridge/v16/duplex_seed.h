/* Compose the same affine generator on base-256 or base-512 digits.
 * This area has no inverse records yet and is dead once seeds are emitted.
 * The first table incorporates the starting state to save a multiply. */
#ifndef V16_DUPLEX_SEED_H
#define V16_DUPLEX_SEED_H
#if DU_WIDTH
#define DU_STRIDE (1U<<DU_WIDTH)
#define DU_LAST (1U<<(29U-3U*DU_WIDTH))
_Static_assert(3U*DU_STRIDE+DU_LAST<=2048U,"Jump table exceeds existing bank");
_Static_assert(CM_N*(CM_N-1U)/2U < (1U<<29),"Largest ordinal");
static void du_seed_table(void) {
    uint32_t a=1664525U,b=1013904223U;
    for (unsigned part=0;part<4;++part) {
        unsigned slots=part==3U?DU_LAST:DU_STRIDE;
        uint32_t m=1U,c=0;
        for (unsigned k=0;k<slots;++k) {
            uint32_t *row=CM.reverse[part*DU_STRIDE+k];
            row[0]=m;
            row[1]=part?c:c+m*PP_SEED;
            c=c*a+b;
            m=m*a;
        }
        a=m; b=c;
    }
}
static inline uint32_t du_seed_tag(void) {
    uint32_t code=0x13579bdfU;
    for (unsigned i=0;i<3U*DU_STRIDE+DU_LAST;++i)
        for (unsigned j=0;j<2;++j) code=(code^CM.reverse[i][j])*16777619U;
    return code;
}
static inline int32_t du_seed(unsigned key) {
    unsigned rank=key+1U;
    uint32_t v=CM.reverse[rank&(DU_STRIDE-1U)][1];
    for (unsigned i=1;i<4;++i) {
        rank>>=DU_WIDTH;
        const uint32_t *row=CM.reverse[i*DU_STRIDE+(rank&(DU_STRIDE-1U))];
        v=v*row[0]+row[1];
    }
    return (int32_t)((v>>20)&2047U)-1024;
}
#endif
#endif
