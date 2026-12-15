/* Compile isolated edges of the symmetric pair graph as single
 * bidirectional instructions. Keep other rows as directed sums.
 * The tagged product representation temporarily takes over the columns.
 * Admission uses the old representation again on an unprofitable graph. */
#ifndef V16_DUPLEX_POWER_H
#define V16_DUPLEX_POWER_H
#define DU_INITIAL 0x07ffffffU
#define DU_LEFT 0x40000000U
#define DU_RIGHT 0x80000000U
#define DU_ROLES 0xc0000000U
#define DU_VALUE 0x3fffffffU
#define DU_TAG 0x13579bdfU
#define DU_MUL 16777619U
#define DU_LIMIT 29U
#define DU_STAGE 0x44555031U
#define DU_FIRST 30U
#define DU_SECOND 31U

static inline int32_t du_value(uint32_t x) { return (int32_t)(x<<2)>>2; }
static inline unsigned du_degree(unsigned p) { return CM.key[p]>>27; }
static inline int du_single(unsigned p) {
    unsigned degree=du_degree(p);
    return degree==1U || degree>=DU_FIRST;
}
static inline uint32_t du_initial(unsigned p) {
    return (uint32_t)((int32_t)(CM.key[p]<<5)>>21);
}
static inline unsigned du_room(unsigned pc,unsigned ordinary) {
    return pc<=CM_U && ordinary<=CM_U && 2U*ordinary<=4U*(CM_U-pc);
}

/* The 11-bit signed seed and column survive speculative compilation.
 * On a miss every key is recoverable without rerunning the random stream. */
static void du_reset(void) {
    for (unsigned p=0;p<CM.occupied;++p) {
        CM.key[p]=cm_col(p)|(du_initial(p)<<16);
        CM.high.y[p]=0;
    }
}

static int du_compile(unsigned n,unsigned terms) {
    CmVisit v={0};
    unsigned total=0;
    for (unsigned i=0;i<n;++i) {
        if (CM.row[i+1U]-CM.row[i]>4096U) return 2;
        int k=cm_scan(i,&v,CM_COUNT);
        if (k<0 || (unsigned)k>terms-total) return -1;
        total+=(unsigned)k;
    }
    if (total!=terms) return -1;
    for (unsigned p=0;p<CM.occupied;++p) {
        unsigned degree=CM.high.y[p];
        if (!degree) return -1;
        if (degree>DU_LIMIT) return 3;
        CM.key[p]=(CM.key[p]&DU_INITIAL)|(degree<<27);
    }

    unsigned pc=0,pairs=0,other=0,second=0;
    uint32_t symmetry=0;
    for (unsigned i=0;i<n;++i) {
        unsigned lo=CM.row[i],hi=CM.row[i+1U],end=pc;
        if (lo==hi) continue;
        /* Use the space for a short row's undo records as 4096 cursors.
         * The uncompressed current row temporarily fits above the prefix. */
        for (unsigned p=lo;p<hi;++p) {
            end+=du_degree(p);
            if (end>CM_U) return 4;
            DU_CURSOR(p-lo)=end;
        }
        v.lo=lo; v.hi=end;
        if (cm_scan(i,&v,DU_LINK)!=(int)(end-pc)) return -1;
        unsigned read=pc;
        for (unsigned p=lo;p<hi;++p) {
            unsigned degree=du_degree(p);
            if (read!=DU_CURSOR(p-lo) || degree>end-read) return -1;
            uint32_t op=CM.high.y[read];
            unsigned src=op&CM_SRC;
            if (src>=CM.occupied || src==p) return -1;
            if (degree==1U && du_single(src)) {
                /* Independently consume the omitted directed edge. */
                unsigned a=p<src?p:src,b=p<src?src:p;
                uint32_t edge=(a*0x9e3779b1U+b)*0x85ebca77U+(uint8_t)(op>>21);
                if (p<src) {
                    symmetry+=edge;
                    CM.high.y[pc++]=op|DU_LEFT|CM_STOP;
                    CM.key[p]=(CM.key[p]&DU_INITIAL)|(DU_FIRST<<27);
                    ++pairs;
                } else {
                    if (du_degree(src)!=DU_FIRST) return -1;
                    symmetry-=edge;
                    CM.key[p]=(CM.key[p]&DU_INITIAL)|(DU_SECOND<<27);
                    ++second;
                }
                ++read;
            } else {
                for (unsigned j=0;j<degree;++j) CM.high.y[pc++]=CM.high.y[read++];
                CM.high.y[pc-1U]|=CM_STOP;
                ++other;
            }
        }
        if (read!=end) return -1;
    }
    if (symmetry || second!=pairs || pc+pairs!=terms || other+2U*pairs!=CM.occupied) return -1;
    if (!du_room(pc,other)) return 5;
    uint32_t program=DU_TAG,roles=DU_TAG,state=0,columns=DU_TAG;
    for (unsigned k=0;k<pc;++k) program=(program^CM.high.y[k])*DU_MUL;
    for (unsigned p=0;p<CM.occupied;++p) {
        unsigned d=du_degree(p);
        uint32_t role=d==DU_FIRST?DU_LEFT:(d==DU_SECOND?DU_RIGHT:0U);
        columns=(columns^cm_col(p))*DU_MUL;
        CM.key[p]=(du_initial(p)&DU_VALUE)|role;
        state+=(2U*p+1U)*CM.key[p];
        roles=(roles^(role>>30))*DU_MUL;
    }
    CM.cut[0]=pc; CM.cut[1]=other;
    CM.cached[0]=pairs; CM.cached[1]=pc-pairs;
    CM.answer.values[19]=columns;
    CM.answer.values[20]=state;
    CM.answer.values[22]=program;
    CM.answer.values[23]=roles;
    return 1;
}

static int du_select(unsigned n,unsigned terms) {
    int used=0;
    CM.answer.values[18]=0;
    unsigned factor=DU_POLICY==3?4U:2U;
    if (DU_POLICY && terms && (DU_POLICY==2 || terms>factor*(CM_U-CM.occupied))) {
        used=du_compile(n,terms);
        if (used<0) return -1;
        CM.answer.values[18]=(unsigned)used;
        if (used!=1) { du_reset(); used=0; }
    }
    CM.answer.values[21]=used?DU_STAGE:0U;
    if (!used && !cm_prepare(n)) return -1;
    return used;
}

/* The normalized value needs 19 signed bits. Retain 21 in the low
 * part of an ordinary key for subsequent source reads. Bits 21..29
 * hold the high nine bits of the raw output. Its low 16 bits live
 * above the command array. The remaining two bits preserve the role.
 * 29 * 85 * 131072 / 32 fits in signed 25 bits including rounding. */
static inline void du_write(unsigned p,uint8_t *q,int32_t v) {
    q[0]=(uint8_t)v; q[1]=(uint8_t)((uint32_t)v>>8);
    CM.key[p]=(CM.key[p]&0x001fffffU)|(((uint32_t)v<<5)&0x3fe00000U);
}
static inline int32_t du_read(unsigned p,const uint8_t *q) {
    uint32_t x=(uint32_t)q[0]|((uint32_t)q[1]<<8)|((CM.key[p]&0x3fe00000U)>>5);
    return (int32_t)(x<<7)>>7;
}
static inline int du_add(uint64_t *total,int32_t v) {
    uint64_t square=(uint64_t)((int64_t)v*v);
    if (UINT64_MAX-*total<square) return 0;
    *total+=square;
    return 1;
}
static inline int32_t du_term(uint32_t op) {
    uint32_t coeff=(uint32_t)(int32_t)(int8_t)(op>>21);
    int32_t x=(int32_t)(CM.key[op&CM_SRC]<<11)>>11;
    return (int32_t)(coeff*(uint32_t)x)>>5;
}

/* Only a degree-one pair may overwrite its inputs in this pass. No
 * other command reads that pair. Ordinary rows stay live until the norm.
 * Both directions pass through distinct occupied words on the same tape. */
static int du_step(volatile uint32_t *t,unsigned iter) {
    unsigned limit=CM.cut[0],ordinary=CM.cut[1],pc=0,ng=0,pairs=0;
    if (CM.occupied>CM_U || !du_room(limit,ordinary) || CM.cached[0]>limit ||
        CM.cached[1]!=limit-CM.cached[0] || 2U*CM.cached[0]+ordinary!=CM.occupied) return 0;
    uint8_t *out=(uint8_t *)CM.high.y+4U*limit;
    uint32_t program=DU_TAG,roles=DU_TAG,state=0,raw_sum=0;
    uint64_t total=0;
    for (unsigned p=0;p<CM.occupied;++p) {
        uint32_t a=CM.key[p],role=a&DU_ROLES;
        roles=(roles^(role>>30))*DU_MUL;
        if (role==DU_RIGHT) continue;
        state+=(2U*p+1U)*a;
        if (pc>=limit) return 0;
        volatile uint32_t *slot=t+((p+377U*iter)%3999U);
        if (role==DU_LEFT) {
            uint32_t op=CM.high.y[pc++];
            program=(program^op)*DU_MUL;
            unsigned q=op&CM_SRC;
            if ((op&0xe0000000U)!=(DU_LEFT|CM_STOP) || q<=p || q>=CM.occupied ||
                (CM.key[q]&DU_ROLES)!=DU_RIGHT) return 0;
            int32_t w=(int8_t)(op>>21);
            uint32_t b=CM.key[q];
            state+=(2U*q+1U)*b;
            if (w< -85 || !w || w>85 ||
                (uint32_t)(du_value(a)+131072)>262144U ||
                (uint32_t)(du_value(b)+131072)>262144U) return 0;
            uint32_t left=slot[0],right=slot[1];
            slot[0]+=(uint32_t)((w*du_value(b))>>5);
            slot[1]+=(uint32_t)((w*du_value(a))>>5);
            int32_t x=(int32_t)(slot[0]-left),y=(int32_t)(slot[1]-right);
            slot[1]-=(uint32_t)((w*du_value(CM.key[p]))>>5);
            slot[0]-=(uint32_t)((w*du_value(CM.key[q]))>>5);
            if (slot[0]!=left || slot[1]!=right) {
                slot[0]=left; slot[1]=right;
                return 0;
            }
            if (x!=((w*du_value(b))>>5) || y!=((w*du_value(a))>>5) ||
                !du_add(&total,x) || !du_add(&total,y)) return 0;
            raw_sum+=(2U*p+1U)*(uint32_t)x+(2U*q+1U)*(uint32_t)y;
            CM.key[p]=DU_LEFT|((uint32_t)x&DU_VALUE);
            CM.key[q]=DU_RIGHT|((uint32_t)y&DU_VALUE);
            ++pairs;
        } else {
            if (role || ng>=ordinary) return 0;
            unsigned start=pc;
            uint32_t before=*slot,op;
            do {
                if (pc>=limit || pc-start>=DU_LIMIT) { *slot=before; return 0; }
                op=CM.high.y[pc++];
                program=(program^op)*DU_MUL;
                int32_t w=(int8_t)(op>>21);
                if ((op&0x60000000U) || (op&CM_SRC)>=CM.occupied || w< -85 || !w ||
                    w>85 || (CM.key[op&CM_SRC]&DU_ROLES)) { *slot=before; return 0; }
                *slot+=(uint32_t)du_term(op);
            } while (!(op&CM_STOP));
            int32_t y=(int32_t)(*slot-before);
            uint32_t sum=0;
            for (unsigned k=pc;k>start;--k) {
                uint32_t term=(uint32_t)du_term(CM.high.y[k-1U]);
                *slot-=term;
                sum+=term;
            }
            if (*slot!=before) { *slot=before; return 0; }
            if (sum!=(uint32_t)y || y< -16777216 || y>16777215 || !du_add(&total,y)) return 0;
            raw_sum+=(2U*p+1U)*sum;
            du_write(p,out+2U*ng++,y);
        }
    }
    if (ng!=ordinary || pairs!=CM.cached[0] || pc!=limit || state!=CM.answer.values[20] ||
        program!=CM.answer.values[22] || roles!=CM.answer.values[23]) return 0;
    unsigned norm=k2_isqrt64(total),sh=0;
    if (!norm) norm=1;
    while ((norm>>sh)>65535U) ++sh;
    unsigned inv=(65536U*1024U)/(norm>>sh);
    ng=0;
    state=0;
    for (unsigned p=0;p<CM.occupied;++p) {
        uint32_t role=CM.key[p]&DU_ROLES;
        int32_t raw=role?du_value(CM.key[p]):du_read(p,out+2U*ng++);
        raw_sum-=(2U*p+1U)*(uint32_t)raw;
        int64_t x=((int64_t)(raw>>sh)*inv)>>10;
        if (x< -131072 || x>131072) return 0;
        DU_CAPTURE(p,raw);
        CM.key[p]=role|((uint32_t)x&DU_VALUE);
        state+=(2U*p+1U)*CM.key[p];
    }
    CM.answer.values[20]=state;
    return !raw_sum && ng==ordinary;
}

/* Rebuild the canonical sorted columns once after all twelve rounds.
 * The original module then performs its weight conversion and solver. */
static int du_release(unsigned n) {
    CmMarks marks;
    marks.top=0;
    for (unsigned j=0;j<32;++j) marks.mid[j]=0;
    for (unsigned j=0;j<1024;++j) marks.leaf[j]=0;
    CmVisit v={0};
    v.marks=&marks;
    CM.spills=0;
    unsigned pos=0;
    uint32_t state=0;
    for (unsigned i=0;i<n;++i) {
        if (pos!=CM.row[i] || cm_scan(i,&v,CM_MARK)<0 ||
            !du_unroll(n,i,&marks,&pos,&state) || pos!=CM.row[i+1U]) return 0;
    }
    if (pos!=CM.occupied) return 0;
    uint32_t columns=DU_TAG;
    for (unsigned p=0;p<pos;++p) columns=(columns^cm_col(p))*DU_MUL;
    return columns==CM.answer.values[19] && state==CM.answer.values[20];
}
#endif
