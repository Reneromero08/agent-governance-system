/* Independent host-side certificate validation, never part of the guest.
 * No solver functions, no RNG from ProbSAT and no candidate index.
 * Group by stable byte passes and eliminate the highest column first. */
#include <stdint.h>
typedef struct {
    uint32_t keys[1536],aux[1536],basis[256][9],position[256];
    uint8_t seen[256];
} CertScratch;

uint32_t cert_space(void) { return (uint32_t)sizeof(CertScratch); }

void cert_tapes(uint32_t seed,uint32_t *primary,uint32_t *diagnostic) {
    for (unsigned k=0;k<4096U;++k) {
        seed=seed*1664525U+1013904223U;
        primary[k]=seed;
        diagnostic[k]=seed^0xa5a55a5aU;
    }
}

static uint32_t read4(const uint8_t *b) {
    return b[0]|(uint32_t)b[1]<<8|(uint32_t)b[2]<<16|(uint32_t)b[3]<<24;
}

static unsigned bit(const uint8_t *x,unsigned i) {
    return (x[i/8U]>>(i%8U))&1U;
}

static void sort_byte(const uint32_t *src,uint32_t *dst,unsigned n,unsigned shift,uint32_t *pos) {
    for (unsigned j=0;j<256;++j) pos[j]=0;
    for (unsigned j=0;j<n;++j) ++pos[(src[j]>>shift)&255U];
    unsigned total=0;
    for (unsigned j=0;j<256;++j) {
        unsigned v=pos[j];
        pos[j]=total;
        total+=v;
    }
    for (unsigned j=0;j<n;++j) dst[pos[(src[j]>>shift)&255U]++]=src[j];
}

static void parity_row(uint32_t *r,uint32_t v,unsigned rhs) {
    for (unsigned i=0;i<9;++i) r[i]=0;
    for (unsigned j=0;j<3;++j) {
        unsigned k=(v>>(8*j))&255U;
        r[k/32U]^=1U<<(k%32U);
    }
    r[8]=rhs;
}

static void insert_row(CertScratch *s,uint32_t v,unsigned rhs,uint32_t *rank,uint32_t *bad) {
    uint32_t r[9];
    parity_row(r,v,rhs);
    for (int j=7;j>=0;--j) {
        while (r[j]) {
            unsigned col=32U*(unsigned)j+31U-(unsigned)__builtin_clz(r[j]);
            if (!s->seen[col]) {
                s->seen[col]=1;
                for (unsigned k=0;k<9;++k) s->basis[col][k]=r[k];
                ++*rank;
                return;
            }
            for (unsigned k=0;k<9;++k) r[k]^=s->basis[col][k];
        }
    }
    *bad|=r[8];
}

/* verdict 1 = SAT witness, 2 = UNSAT parity proof, 3 = no decision.
 * UNKNOWN is never tallied as a solved input. The proof rows in the
 * guest transcript must be a subsequence of the extracted equations. */
int cert_check(const uint8_t *p,uint32_t bytes,unsigned verdict,const uint8_t *proof,
               unsigned length,uint32_t *stats) {
    if (bytes<20 || read4(p)!=0x31363557U || verdict<1 || verdict>3) return 0;
    unsigned n=read4(p+8), m=read4(p+12), flips=read4(p+16);
    if (n<3 || n>256 || !m || m>1536 || !flips || flips>6000 || bytes!=20U+m*4U) return 0;
    if (verdict==1) {
        if (length!=4U*((n+31U)/32U)) return 0;
        for (unsigned i=n;i<8U*length;++i) if (bit(proof,i)) return 0;
    } else if (verdict==2) {
        if (!length || (length&3U) || length>880U) return 0;
    } else if (length) return 0;

    CertScratch s;
    for (unsigned i=0;i<256;++i) s.seen[i]=0;
    for (unsigned i=0;i<m;++i) {
        const uint8_t *c=p+20+4*i;
        if (c[0]>=n || c[1]>=n || c[2]>=n || c[3]>=8) return 0;
        if (verdict==1 && (bit(proof,c[0])|(bit(proof,c[1])<<1)|(bit(proof,c[2])<<2))==c[3]) return 0;
        /* Sort by insertion, carrying each literal's sign. */
        unsigned a[3];
        for (unsigned j=0;j<3;++j) {
            unsigned t=2U*c[j]+((c[3]>>j)&1U),k=j;
            while (k>0 && a[k-1]>t) { a[k]=a[k-1]; --k; }
            a[k]=t;
        }
        unsigned f=(a[0]&1U)|((a[1]&1U)<<1)|((a[2]&1U)<<2);
        s.keys[i]=(a[0]>>1)|((a[1]>>1)<<8)|((a[2]>>1)<<16)|(f<<24);
    }
    sort_byte(s.keys,s.aux,m,0,s.position);
    sort_byte(s.aux,s.keys,m,8,s.position);
    sort_byte(s.keys,s.aux,m,16,s.position);
    unsigned used=0,rank=0,inconsistent=0,residual=0,cursor=0;
    uint32_t sum[9]={0};
    for (unsigned i=0;i<m;) {
        unsigned k=s.aux[i]&0xffffffU,j=i,patterns[2]={0,0};
        while (j<m && (s.aux[j]&0xffffffU)==k) {
            unsigned f=s.aux[j++]>>24;
            patterns[__builtin_parity(f)]|=1U<<f;
        }
        unsigned removed=0;
        if ((k&255U)<((k>>8)&255U) && ((k>>8)&255U)<(k>>16)) {
            for (unsigned a=0;a<2 && used<220;++a) {
                unsigned x=patterns[a];
                /* A parity class has exactly four distinct assignments. */
                unsigned count=0;
                while (x) { x&=x-1U; ++count; }
                if (count!=4U) continue;
                ++used;
                if (!removed) removed=patterns[a];
                insert_row(&s,k,1U-a,&rank,&inconsistent);
                if (verdict==2 && cursor<length && read4(proof+cursor)==(k|((1U-a)<<24))) {
                    uint32_t r[9];
                    parity_row(r,k,1U-a);
                    for (unsigned b=0;b<9;++b) sum[b]^=r[b];
                    cursor+=4;
                }
            }
        }
        for (;i<j;++i) if (!(removed&(1U<<(s.aux[i]>>24)))) ++residual;
    }
    if (verdict==2) {
        if (!inconsistent || cursor!=length || sum[8]!=1U) return 0;
        for (unsigned i=0;i<8;++i) if (sum[i]) return 0;
    } else if (inconsistent) return 0;
    stats[0]=used;
    stats[1]=rank;
    stats[2]=residual;
    return 1;
}
