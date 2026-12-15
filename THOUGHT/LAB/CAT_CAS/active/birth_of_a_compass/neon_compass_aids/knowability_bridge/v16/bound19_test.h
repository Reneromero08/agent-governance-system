/* Test-only codec checks include every compact value and every raw sum
 * in the signed 25-bit domain. Also check refusal on corrupted metadata. */
int b19_exhaustive(void) {
    unsigned char low;
    for (int32_t x=-262144;x<=262143;++x) {
        unsigned n=0,k=0;
        int32_t out=0;
        CM.key[0]=(unsigned)x&DU_VALUE;
        if (!b19_put(0,&low,-x,&n) || b19_x(0)!=x ||
            !b19_get(0,&low,&out,&k,n) || k!=n || out!=-x) return 0;
    }
    for (int32_t y=-16777216;y<=16777215;++y) {
        unsigned n=0,k=0;
        int32_t out=0;
        CM.key[0]=(unsigned)(y>>7)&DU_VALUE;
        if (!b19_put(0,&low,y,&n) || b19_x(0)!=(y>>7) ||
            !b19_get(0,&low,&out,&k,n) || k!=n || out!=y ||
            n!=(unsigned)(y<=-262144 || y>262143)) return 0;
    }
    unsigned n=0,k=0;
    unsigned char lows[B19_MAX];
    int32_t out;
    for (unsigned i=0;i<B19_MAX;++i)
        if (!b19_put(i,&lows[i],-262144-(int32_t)i,&n)) return 0;
    if (n!=B19_MAX || b19_put(0,&low,262144,&n) || n!=B19_MAX ||
        b19_get(0,&lows[0],&out,&k,0U)) return 0;
    CM.reverse[0][0]^=1U;
    if (b19_get(0,&lows[0],&out,&k,n)) return 0;
    CM.reverse[0][0]^=1U;
    for (unsigned i=0;i<B19_MAX;++i)
        if (!b19_get(i,&lows[i],&out,&k,n) || out!=-262144-(int32_t)i) return 0;
    return k==n && !b19_get(0,&lows[0],&out,&k,n);
}
