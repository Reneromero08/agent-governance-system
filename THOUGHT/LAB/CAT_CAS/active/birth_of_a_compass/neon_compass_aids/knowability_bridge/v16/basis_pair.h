/* Fuse the update from the preceding direction with the next dot.
 * The sign-extended byte path repairs previous-row products BEFORE
 * correcting the current dot, including at overlapping exceptions. */
#if BK_METHOD>=4
#if BK_METHOD==4
static int bk_patch(unsigned n,int32_t *y,int32_t factor,unsigned before,unsigned after,uint64_t *out) {
    const BLine *a=bk_row(before),*b=bk_row(after);
    const BSide *sa=bk_side(before),*sb=bk_side(after);
    if (sa->used>BK_SLOTS || sb->used>BK_SLOTS) return 0;
    uint64_t dot=0;
    if (!factor) {
        for (unsigned i=0;i<n;++i)
            dot+=(uint64_t)((int64_t)y[i]*(int8_t)b->code[i]);
    } else {
        for (unsigned i=0;i<n;++i) {
            int32_t t=bk_sub(y[i],factor,(int8_t)a->code[i]);
            y[i]=t;
            dot+=(uint64_t)((int64_t)t*(int8_t)b->code[i]);
        }
        unsigned pos=0;
        for (unsigned i=0;i<n;i+=32U) {
            unsigned mask=sa->mask[i>>5];
            while (mask) {
                unsigned j=i+(unsigned)__builtin_ctz(mask);
                if (j>=n || pos>=sa->used) return 0;
                int16_t q=(int16_t)(a->code[j]|((unsigned)sa->spill[pos++]<<8));
                int32_t old=y[j];
                /* Undo the rounded low product, then round the complete one.
                 * Rounding just the high part would lose a carry. */
                int32_t start=(int32_t)((uint32_t)old+
                    (uint32_t)(((int64_t)factor*(int8_t)a->code[j])>>14));
                y[j]=bk_sub(start,factor,q);
                dot+=(uint64_t)(((int64_t)y[j]-old)*(int8_t)b->code[j]);
                mask&=mask-1U;
            }
        }
        if (pos!=sa->used) return 0;
    }
    unsigned pos=0;
    for (unsigned i=0;i<n;i+=32U) {
        unsigned mask=sb->mask[i>>5];
        while (mask) {
            unsigned j=i+(unsigned)__builtin_ctz(mask);
            if (j>=n || pos>=sb->used) return 0;
            int16_t q=(int16_t)(b->code[j]|((unsigned)sb->spill[pos++]<<8));
            dot+=(uint64_t)((int64_t)y[j]*(q-(int8_t)b->code[j]));
            mask&=mask-1U;
        }
    }
    *out=dot;
    return pos==sb->used;
}
#endif

static int bk_orthogonalize(unsigned last,unsigned n,int32_t *y) {
    int32_t factor=0;
    unsigned prev=0;
    for (unsigned pass=0;pass<2U;++pass) {
        for (unsigned k=0;k<=last;++k) {
            uint64_t dot=0;
            if (n<=BK_SMALL) {
                const int16_t *a=bk_row(prev)->raw,*b=bk_row(k)->raw;
                if (bk_side(k)->used) return 0;
                for (unsigned i=0;i<n;++i) {
                    y[i]=bk_sub(y[i],factor,a[i]);
                    dot+=(uint64_t)((int64_t)y[i]*b[i]);
                }
            } else {
#if BK_METHOD==4
                if (!bk_patch(n,y,factor,prev,k,&dot)) return 0;
#else
                unsigned pos=0;
                BSide *side=bk_side(k);
                const BLine *line=bk_row(k);
                for (unsigned off=0;off<n;off+=BK_TILE) {
                    int16_t block[BK_TILE];
                    unsigned len=n-off<BK_TILE?n-off:BK_TILE;
                    if (!bk_decode(line,side,&pos,off,len,block)) return 0;
                    for (unsigned i=0;i<len;++i) {
                        unsigned j=off+i;
                        /* BK_HOT contains the exact-product row on entry. */
                        y[j]=bk_sub(y[j],factor,BK_HOT[j]);
                        dot+=(uint64_t)((int64_t)y[j]*block[i]);
                        BK_HOT[j]=block[i];
                    }
                }
                if (pos!=side->used) return 0;
#endif
            }
            factor=(int32_t)(dot>>14);
            prev=k;
        }
    }
    const int16_t *finish=bk_read(last,n);
    if (!finish) return 0;
    for (unsigned i=0;i<n;++i) y[i]=bk_sub(y[i],factor,finish[i]);
    return 1;
}
#endif
