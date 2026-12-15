/* During a compiled round no cursors or inverse records are live in
 * CM.reverse. Each escaped raw sum uses one checked (index, value) pair.
 * The original signed x stays readable until the final normalization. */
#define B19_MASK 0x7ffffU
#define B19_ESCAPE 0x40000U
#define B19_MAX 2048U
_Static_assert(sizeof CM.reverse/sizeof CM.reverse[0]==B19_MAX,"Escape table");
_Static_assert(CM_U==1099846U && CM_D==1500000U && CM_M==33282U && DU_LIMIT==29U,"Capacity proof");

static inline int32_t b19_x(unsigned i) {
    return (int32_t)(CM.key[i]<<13)>>13;
}
static inline int32_t b19_term(uint32_t op) {
    int32_t w=(int8_t)(op>>21);
    return (w*b19_x(op&CM_SRC))>>5;
}
static inline int b19_put(unsigned i,uint8_t *low,int32_t raw,unsigned *n) {
    uint32_t y=(uint32_t)raw;
    if (raw<=-262144 || raw>262143) {
        if (*n>=B19_MAX) return 0;
        CM.reverse[*n][0]=i;
        CM.reverse[*n][1]=y;
        ++*n;
        y=B19_ESCAPE;
    }
    *low=(uint8_t)y;
    CM.key[i]=(CM.key[i]&B19_MASK)|((y&B19_MASK)>>8<<19);
    return 1;
}
static inline int b19_get(unsigned i,const uint8_t *low,int32_t *out,unsigned *k,unsigned n) {
    uint32_t y=(*low)|((CM.key[i]&DU_VALUE)>>19<<8);
    if (y==B19_ESCAPE) {
        if (*k>=n || *k>=B19_MAX || CM.reverse[*k][0]!=i) return 0;
        *out=(int32_t)CM.reverse[(*k)++][1];
        return *out<=-262144 || *out>262143;
    }
    *out=(int32_t)(y<<13)>>13;
    return 1;
}
