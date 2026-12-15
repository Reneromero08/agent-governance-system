/* Small rows fit in each plane as plain signed halfwords. For the large
 * case, emit one code per coordinate plus a sequential side stream.
 * A complete row is sealed on write and checked before projection. */
#ifndef V16_BASIS_CODEC
#define V16_BASIS_CODEC
#define BK_SEED 2166136261U
#ifndef BK_RECORD
#define BK_RECORD(j,n,used) ((void)0)
#endif
static inline uint32_t bk_mix(uint32_t h,int16_t x) {
    return (h^(uint16_t)x)*16777619U;
}

static inline int bk_put(BLine *line,BSide *side,unsigned i,int16_t x) {
#if BK_BITMAP
    if (!(i&31U)) side->mask[i>>5]=0;
    line->code[i]=(uint8_t)x;
    if ((int8_t)line->code[i]!=x) {
        if (side->used>=BK_SLOTS) return 0;
        side->mask[i>>5]|=1U<<(i&31U);
        side->spill[side->used++]=(uint8_t)((uint16_t)x>>8);
    }
#else
    if ((unsigned)((int)x+126)<252U) {
        line->code[i]=(uint8_t)x;
    } else {
        unsigned delta=x<0?(unsigned)(-127-(int)x):(unsigned)((int)x-126);
        if (delta<384U) {
            if (side->used>=BK_SLOTS) return 0;
            unsigned word=2U*delta+(x<0);
            line->code[i]=(uint8_t)(126U+(word>>8));
            side->spill[side->used++]=(uint8_t)word;
        } else {
            if (side->used>BK_SLOTS-2U) return 0;
            line->code[i]=129U;
            side->spill[side->used++]=(uint8_t)x;
            side->spill[side->used++]=(uint8_t)((uint16_t)x>>8);
        }
    }
#endif
    return 1;
}

/* Blocks start at multiples of 32. No speculative accesses beyond n,
 * even if a damaged mask sets bits in the final unused suffix. */
static inline int bk_decode(const BLine *line,const BSide *side,unsigned *at,
                            unsigned start,unsigned length,int16_t *out) {
    unsigned pos=*at;
    if (side->used>BK_SLOTS || pos>side->used) return 0;
#if BK_BITMAP
    for (unsigned i=0;i<length;++i) out[i]=(int8_t)line->code[start+i];
    for (unsigned i=0;i<length;i+=32U) {
        unsigned mask=side->mask[(start+i)>>5];
        while (mask) {
            unsigned j=i+(unsigned)__builtin_ctz(mask);
            if (j>=length || pos>=side->used) return 0;
            uint16_t bits=line->code[start+j]|((unsigned)side->spill[pos++]<<8);
            if ((int16_t)bits==out[j]) return 0;
            out[j]=(int16_t)bits;
            mask&=mask-1U;
        }
    }
#else
    for (unsigned i=0;i<length;++i) {
        unsigned code=line->code[start+i];
        if (code-126U>=4U) out[i]=(int8_t)code;
        else if (code<129U) {
            if (pos>=side->used) return 0;
            unsigned v=((code-126U)<<8)|side->spill[pos++];
            out[i]=(int16_t)((v&1U)?-127-(int)(v>>1):126+(int)(v>>1));
        } else {
            if (side->used-pos<2U) return 0;
            int16_t x=(int16_t)(side->spill[pos]|((unsigned)side->spill[pos+1U]<<8));
            if ((unsigned)((int)x+510)<1020U) return 0;
            out[i]=x;
            pos+=2U;
        }
    }
#endif
    *at=pos;
    return 1;
}

static int bk_write(unsigned rank,unsigned n,const int32_t *src,unsigned shift,uint32_t inv) {
    BLine *line=bk_row(rank);
    BSide *side=bk_side(rank);
    uint32_t hash=BK_SEED^rank;
    side->used=0;
    for (unsigned i=0;i<n;++i) {
        int32_t value=(int32_t)(((int64_t)(src[i]>>shift)*inv)>>10);
        if (value>32767) value=32767;
        if (value< -32767) value= -32767;
        hash=bk_mix(hash,(int16_t)value);
        if (n<=BK_SMALL) line->raw[i]=(int16_t)value;
        else if (!bk_put(line,side,i,(int16_t)value)) return 0;
    }
    side->tag=hash;
    BK_RECORD(rank,n,side->used);
    return 1;
}

static const int16_t *bk_read(unsigned rank,unsigned n) {
    BSide *side=bk_side(rank);
    BLine *line=bk_row(rank);
    if (n<=BK_SMALL) return side->used?0:line->raw;
    unsigned pos=0;
    if (!bk_decode(line,side,&pos,0,n,BK_HOT) || pos!=side->used) return 0;
    return BK_HOT;
}

static inline int bk_checked(unsigned rank,unsigned n,const int16_t *row) {
    if (!row) return 0;
    uint32_t h=BK_SEED^rank;
    for (unsigned i=0;i<n;++i) h=bk_mix(h,row[i]);
    return h==bk_side(rank)->tag;
}

/* Low-word subtraction reproduces the pinned integer calculation without
 * relying on signed overflow. A zero multiplier changes no coordinate. */
static inline int32_t bk_sub(int32_t y,int32_t factor,int16_t q) {
    return (int32_t)((uint32_t)y-(uint32_t)(((int64_t)factor*q)>>14));
}

#if BK_METHOD<4
static int bk_orthogonalize(unsigned last,unsigned n,int32_t *y) {
    for (unsigned pass=0;pass<2U;++pass) {
        for (unsigned k=0;k<=last;++k) {
            uint64_t dot=0;
#if BK_FUSE
            if (n>BK_SMALL) {
                BSide *side=bk_side(k);
                BLine *line=bk_row(k);
                unsigned at=0;
                for (unsigned off=0;off<n;off+=BK_TILE) {
                    unsigned len=n-off<BK_TILE?n-off:BK_TILE;
                    if (!bk_decode(line,side,&at,off,len,BK_HOT+off)) return 0;
                    for (unsigned i=off;i<off+len;++i) dot+=(int64_t)y[i]*BK_HOT[i];
                }
                if (at!=side->used) return 0;
                int32_t factor=(int32_t)(dot>>14);
                if (factor) for (unsigned i=0;i<n;++i) y[i]=bk_sub(y[i],factor,BK_HOT[i]);
                continue;
            }
#endif
            const int16_t *row=bk_read(k,n);
            if (!row) return 0;
            for (unsigned i=0;i<n;++i) dot+=(int64_t)y[i]*row[i];
            int32_t factor=(int32_t)(dot>>14);
            if (factor) for (unsigned i=0;i<n;++i) y[i]=bk_sub(y[i],factor,row[i]);
        }
    }
    return 1;
}

#endif
/* Ranks 1..7 use planes 1..28. Rank zero consumes planes 0,29,30,31
 * before the first Y matrix is written. All other ranks stay below 29.
 * The used side streams are dead before any write to x. */
static inline unsigned bk_plane(unsigned rank,unsigned byte) {
    return rank?4U*rank+byte-3U:(byte?28U+byte:0U);
}
static inline void bk_store_word(unsigned rank,unsigned n,unsigned i,uint32_t word) {
    for (unsigned b=0;b<4U;++b) {
        BLine *dst=bk_row(bk_plane(rank,b));
        if (n<=BK_SMALL) dst->raw[i]=(int16_t)(word&255U);
        else dst->code[i]=(uint8_t)word;
        word>>=8;
    }
}
static inline int32_t bk_word(unsigned rank,unsigned n,unsigned i) {
    uint32_t word=0;
    for (unsigned b=0;b<4U;++b) {
        const BLine *src=bk_row(bk_plane(rank,b));
        uint8_t part=n<=BK_SMALL?(uint8_t)src->raw[i]:src->code[i];
        word|=(uint32_t)part<<(8U*b);
    }
    return (int32_t)word;
}
static int bk_project(const int32_t v[][LAN_M],const uint32_t order[LAN_M],
                      unsigned n,uint64_t norms[LAN_KEEP]) {
    unsigned at[LAN_M];
    uint32_t tags[LAN_M];
    for (unsigned r=0;r<LAN_KEEP;++r) {
        if (order[r]>=LAN_M) return 0;
        norms[r]=0;
    }
    for (unsigned j=0;j<LAN_M;++j) { at[j]=0; tags[j]=BK_SEED^j; }
    for (unsigned off=0;off<n;off+=BK_TILE) {
        unsigned len=n-off<BK_TILE?n-off:BK_TILE;
        int64_t acc[LAN_KEEP][BK_TILE];
        for (unsigned r=0;r<LAN_KEEP;++r)
            for (unsigned i=0;i<len;++i) acc[r][i]=0;
        for (unsigned j=0;j<LAN_M;++j) {
            const BLine *line=bk_row(j);
            int16_t block[BK_TILE];
            const int16_t *row;
            if (n<=BK_SMALL) row=line->raw+off;
            else {
                if (!bk_decode(line,bk_side(j),at+j,off,len,block)) return 0;
                row=block;
            }
            uint32_t tag=tags[j];
            for (unsigned i=0;i<len;++i) tag=bk_mix(tag,row[i]);
            tags[j]=tag;
            for (unsigned r=0;r<LAN_KEEP;++r) {
                int32_t c=v[j][order[r]];
                for (unsigned i=0;i<len;++i) acc[r][i]+=(int64_t)c*row[i];
            }
        }
        /* The entire tile has contributed to every projection. */
        for (unsigned r=0;r<LAN_KEEP;++r)
            for (unsigned i=0;i<len;++i) {
                int32_t x=(int32_t)(acc[r][i]>>12);
                norms[r]+=(uint64_t)((int64_t)x*x);
                bk_store_word(r,n,off+i,(uint32_t)x);
            }
    }
    for (unsigned j=0;j<LAN_M;++j)
        if (at[j]!=bk_side(j)->used || tags[j]!=bk_side(j)->tag) return 0;
    return 1;
}

static int bk_extract(int32_t *x,unsigned n,unsigned rank,uint64_t norm) {
    uint32_t divisor=k2_isqrt64(norm);
    if (!divisor) divisor=1;
    unsigned h=0;
    while ((divisor>>h)>65535U) ++h;
    uint32_t inv=(16384U*1024U)/(divisor>>h);
    BLine *line=bk_row(rank);
    BSide *side=bk_side(rank);
    side->used=0;
    uint32_t tag=BK_SEED^rank;
    for (unsigned i=0;i<n;++i) {
        int32_t raw=bk_word(rank,n,i);
        int32_t q=(int32_t)(((int64_t)(raw>>h)*inv)>>10);
        if (q>32767) q=32767;
        if (q< -32767) q= -32767;
        x[i]=q*4;
        tag=bk_mix(tag,(int16_t)q);
        if (n<=BK_SMALL) line->raw[i]=(int16_t)q;
        else if (!bk_put(line,side,i,(int16_t)q)) return 0;
    }
    side->tag=tag;
    BK_RECORD(rank,n,side->used);
    return 1;
}
#endif
