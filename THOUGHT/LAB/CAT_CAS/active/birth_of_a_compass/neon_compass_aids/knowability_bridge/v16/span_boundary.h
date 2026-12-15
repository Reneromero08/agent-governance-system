/* Native test only. Check the packed field touching the array boundary
 * for each possible live prefix. Guard both sides of the command. */
unsigned span_boundary(unsigned *bins) {
    unsigned char *start=(unsigned char *)&CM;
    unsigned seed=0x32ddc0abU;
    for (unsigned i=0;i<3;++i) bins[i]=0;
    for (unsigned count=0;count<=CM_U;++count) {
        unsigned gap=4U*(CM_U-count),bytes=gap+4U*CM_U;
        unsigned cut=gap/3U;
        unsigned char *base=span_start(count);
        if (base!=start+4U*count || cut>CM_D || !span_room(count,cut+1U,0U)) return 0;
        unsigned pos=4U*count+3U*cut;
        if (pos!=4U*CM_U-gap%3U || pos==0U) return 0;
        start[pos-1U]=0xa5U; start[pos+3U]=0x5aU;
        seed=seed*1664525U+1013904223U;
        unsigned op=(seed%CM_U)|(((count&1U)?51U:205U)<<21)|((count&6U)<<29);
        uint32_t tag=DU_TAG;
        if (!u24_put(base,bytes,cut,51U,op,&tag) ||
            tag!=((DU_TAG^op)*DU_MUL) || u24_load(base,cut,51U)!=op ||
            start[pos-1U]!=0xa5U || start[pos+3U]!=0x5aU) return 0;
        ++bins[gap%3U];
        /* Tight admissible command and output counts at this prefix. */
        unsigned max=bytes/3U;
        if (max>CM_D) max=CM_D;
        unsigned other=(bytes-3U*max)/2U;
        if (other>count) other=count;
        if (!span_room(count,max,other) || span_room(count,max+1U,0U) ||
            span_room(count,max,other+1U)) return 0;
        uint32_t keep=tag;
        if (u24_put(base,bytes,max,51U,op,&tag) || tag!=keep) return 0;
        unsigned pc[5]={0U,cut,cut+1U,max/2U,max};
        for (unsigned k=0;k<5;++k) {
            uint64_t used=4ULL*count+3ULL*pc[k];
            uint64_t stage=4ULL*(CM_U+span_row(count,pc[k]));
            if (stage<used || stage>8ULL*CM_U || stage<4ULL*CM_U ||
                (stage>4ULL*CM_U && stage-4U>=used)) return 0;
        }
    }
    return !span_room(CM_U+1U,0,0) && !span_room(1U,UINT32_MAX,0) &&
           !span_room(1U,0,UINT32_MAX);
}
