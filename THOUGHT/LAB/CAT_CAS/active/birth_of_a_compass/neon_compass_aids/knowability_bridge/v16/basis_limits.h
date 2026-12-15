/* Test-only interface. Never linked into the optional guest. */
int limits_codec(void) {
    int16_t expected[8192],actual[8192];
    BSide *side=bk_side(0);
    BLine *line=bk_row(0);
    for (unsigned start=0;start<65536;start+=8192U) {
        side->used=0;
        for (unsigned i=0;i<8192U;++i) {
            expected[i]=(int16_t)(start+i);
            if (!bk_put(line,side,i,expected[i])) return 0;
        }
        unsigned pos=0;
        for (unsigned i=0;i<8192;i+=BK_TILE)
            if (!bk_decode(line,side,&pos,i,BK_TILE,actual+i)) return 0;
        if (side->used!=pos || !pos) return 0;
        for (unsigned i=0;i<8192U;++i) if (actual[i]!=expected[i]) return 0;
        /* The final exception must fail if its last byte is missing. */
        side->used--;
        pos=0;
        if (bk_decode(line,side,&pos,0,8192,actual)) return 0;
    }
    side->used=0;
    for (unsigned j=0;j<BK_SLOTS;++j) if (!bk_put(line,side,j,128)) return 0;
    if (side->used!=BK_SLOTS || bk_put(line,side,BK_SLOTS,128)) return 0;
    unsigned pos=0;
    if (!bk_decode(line,side,&pos,0,BK_SLOTS,BK_HOT) || pos!=BK_SLOTS) return 0;
    for (unsigned j=0;j<BK_SLOTS;++j) if (BK_HOT[j]!=128) return 0;
    side->used=BK_SLOTS+1U;
    pos=0;
    if (bk_decode(line,side,&pos,0,1,actual)) return 0;
    side->used=0;
    if (!bk_put(line,side,0,32767)) return 0;
#if BK_BITMAP
    side->mask[0]|=1U<<31;
    if (bk_decode(line,side,&pos,0,1,actual)) return 0;
    side->mask[0]=1;
    side->spill[0]=255;
    pos=0;
    if (bk_decode(line,side,&pos,0,1,actual)) return 0;
#else
    side->spill[0]=side->spill[1]=0;
    if (bk_decode(line,side,&pos,0,1,actual)) return 0;
    side->used=BK_SLOTS-1U;
    if (bk_put(line,side,0,-511)) return 0;
#endif
    return 65536;
}

int limits_load(unsigned index,unsigned n,const int32_t *v,unsigned shift,unsigned inv,int16_t *out) {
    if (index>=LAN_M || n>K2_MAX_NP || shift>=32 || !bk_write(index,n,v,shift,inv)) return -1;
    const int16_t *q=bk_read(index,n);
    if (!bk_checked(index,n,q)) return -2;
    for (unsigned i=0;i<n;++i) out[i]=q[i];
    return (int)bk_side(index)->used;
}

int limits_orth(unsigned n,unsigned last,int32_t *src) {
    if (n>K2_MAX_NP || last>=LAN_M || !bk_read(last,n)) return 0;
    return bk_orthogonalize(last,n,src);
}

int limits_project(unsigned n,const int32_t v[][LAN_M],const uint32_t *order,
                   int32_t *raw,int32_t *scaled,uint64_t *norm) {
    if (n>K2_MAX_NP || !bk_project(v,order,n,norm)) return 0;
    for (unsigned r=0;r<LAN_KEEP;++r) {
        for (unsigned i=0;i<n;++i) raw[r*n+i]=bk_word(r,n,i);
        if (!bk_extract(g_k2_x,n,r,norm[r])) return 0;
        /* Force all of the space due back to the matrix to be reused. */
        if (!r) for (unsigned i=0;i<K2_MAX_N;++i)
            for (unsigned j=0;j<K2_MAX_N;++j) g_k2_Y[i][j]=(int32_t)(i^j);
        for (unsigned i=0;i<n;++i) scaled[r*n+i]=g_k2_x[i];
    }
    for (unsigned r=0;r<LAN_KEEP;++r) {
        const int16_t *q=bk_read(r,n);
        if (!bk_checked(r,n,q)) return 0;
        for (unsigned i=0;i<n;++i) if (scaled[r*n+i]!=4*q[i]) return 0;
    }
    return 1;
}
