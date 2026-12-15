/* The 24-bit format is valid only if every contributing pivot has the
 * same coefficient magnitude. Low bits 0..20 hold the source ordinal.
 * Bits 21,22,23 encode negative sign, isolated pair, and end of row. */
static unsigned u24_magnitude(unsigned n) {
    unsigned mag=0;
    for (unsigned i=0;i<n;++i) {
        unsigned degree=CM.head[i+1U]-CM.head[i];
        if (degree<2) continue;
        unsigned value=512U/(degree+4U);
        if (mag && value!=mag) return 0;
        mag=value;
    }
    return mag;
}

static inline int u24_room(unsigned pc,unsigned ordinary) {
    return pc<=CM_D && ordinary<=CM_U && 3U*pc+2U*ordinary<=4U*CM_U;
}

static inline uint32_t u24_load(unsigned pc,unsigned mag) {
    const uint8_t *p=(const uint8_t *)CM.high.y+3U*pc;
    uint32_t code=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16);
    unsigned weight=(code&(1U<<21))?(256U-mag):mag;
    return (code&CM_SRC)|(weight<<21)|((code&0x00c00000U)<<8);
}

/* Seal the original, expanded instruction. A bad pack or a corrupt
 * magnitude is then visible when the decoded words are consumed. */
static inline int u24_put(unsigned pc,unsigned mag,uint32_t op,uint32_t *tag) {
    int32_t w=(int8_t)(op>>21);
    if (pc>=CM_D || pc>=4U*CM_U/3U || (op&0x20000000U) || pp_abs(w)!=mag) return 0;
    uint32_t code=(op&CM_SRC)|((unsigned)(w<0)<<21)|((op&0xc0000000U)>>8);
    uint8_t *p=(uint8_t *)CM.high.y+3U*pc;
    *tag=(*tag^op)*DU_MUL;
    p[0]=(uint8_t)code;
    p[1]=(uint8_t)(code>>8);
    p[2]=(uint8_t)(code>>16);
    return 1;
}
