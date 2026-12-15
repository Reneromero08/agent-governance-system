/* Private native checks. Exercise byte-stream exhaustion, exact escape
 * capacity, truncated prefixes and both halves of the signed range. */
int w_limits(void) {
    unsigned sample=0,off=0,read=0;
    for (int32_t v=-131072;v<=131072;++v) {
        WP.spills=0;
        WI.key[1]=W_N-1U;
        if (!w_put(1,v) || w_get(1)!=v || w_col(1)!=W_N-1U || !w_pack(&off,v)) return 0;
        int32_t value;
        if (!w_unpack(&read,off,&value) || value!=v || read!=off) return 0;
        ++sample;
    }
    if (w_put(1,131073) || w_put(1,-131073)) return 0;
    int32_t edges[]={INT32_MIN,INT32_MAX,-1921,-1920,-121,-120,119,120,1919,1920};
    for (unsigned k=0;k<sizeof edges/sizeof edges[0];++k) {
        int32_t y=edges[k],value;
        unsigned size=(y>=-120 && y<120)?1U:((y>=-1920 && y<1920)?2U:5U);
        off=W_STREAM-size;
        read=off;
        if (!w_pack(&off,y) || off!=W_STREAM || w_pack(&off,y)) return 0;
        for (unsigned x=read;x<W_STREAM;++x) {
            unsigned pos=read;
            if (w_unpack(&pos,x,&value)) return 0;
        }
        if (!w_unpack(&read,off,&value) || value!=y || read!=off) return 0;
        if (size>1U) {
            off=W_STREAM-size+1U;
            if (w_pack(&off,y)) return 0;
        }
    }
    WP.spills=0;
    for (unsigned i=0;i<W_OVER;++i) {
        WI.key[i]=i;
        if (!w_put(i,2560+(int32_t)i)) return 0;
    }
    if (w_put(W_OVER,2560) || WP.spills!=W_OVER) return 0;
    for (unsigned i=0;i<W_OVER;++i) if (w_get(i)!=2560+(int32_t)i) return 0;
    WP.at[1]=2;
    if (w_get(1)!=INT32_MIN) return 0;
    return (int)sample;
}
