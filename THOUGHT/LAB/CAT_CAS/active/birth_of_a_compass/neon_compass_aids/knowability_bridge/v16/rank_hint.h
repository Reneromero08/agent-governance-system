/* One aligned sample per 2^shift allowed addresses. The two policies
 * need not have the same density. Each chooses its own step at admission. */
typedef struct {
    uint16_t count,shift,first[R62_HINTS];
} R62Index;
_Static_assert(R62_HINTS>=1 && R62_HINTS<=4000,"Invalid sample count");

static int r62_build(R62Index *d,const uint8_t *mask) {
    uint32_t n=0,shift=0;
    for (uint32_t w=0;w<125;++w) n+=r62_ones(r60_load(mask+4*w));
    if (n<2U) return 0;
    while ((R62_HINTS<<shift)<n) ++shift;
    d->count=(uint16_t)n;
    d->shift=(uint16_t)shift;
    if (n==4000U) return 1;
    uint32_t used=0,next=0;
    for (uint32_t w=0;w<125;++w) {
        uint32_t bits=r60_load(mask+4*w);
        uint32_t end=used+r62_ones(bits);
        while (next<end) {
            while (used<next && bits) { bits&=bits-1U; ++used; }
            if (!bits || (next>>shift)>=R62_HINTS) return 0;
            d->first[next>>shift]=(uint16_t)(32U*w+(uint32_t)__builtin_ctz(bits));
            next+=1U<<shift;
        }
        used=end;
    }
    return used==n;
}

static uint32_t r62_select(const R62Index *d,const uint8_t *mask,uint32_t k) {
    if (k>=d->count) return 4000U;
    if (d->count==4000U) return k;
    uint32_t start=d->first[k>>d->shift];
    uint32_t rest=k&((1U<<d->shift)-1U);
    if (!rest) return start;
    uint32_t keep=~0U<<(start%32U);
    for (uint32_t w=start/32U;w<125U;++w) {
        uint32_t bits=r60_load(mask+4*w)&keep;
        uint32_t number=r62_ones(bits);
        if (rest<number) {
            while (rest) { bits&=bits-1U; --rest; }
            return 32U*w+(uint32_t)__builtin_ctz(bits);
        }
        keep=~0U;
        rest-=number;
    }
    return 4000U;
}
