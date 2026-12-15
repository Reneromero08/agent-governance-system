/* Experimental bounded rollback. The caller supplies the trusted entry
 * SHA-256 of the work prefix. Keep the last eight bus values separately.
 * Unknown damage beyond two other words can be detected but recovery
 * is not guaranteed. The production registry still uses its full image. */
#define MR_P 65537U
#define MR_TOTAL 4096U
#define MR_BUS 4000U
#define MR_TAIL 4008U
typedef struct { uint32_t m[2][4]; } MRCode;
typedef struct {
    MRCode code;
    uint32_t bus[8];
    uint8_t tail[32];
} MRBackup;
typedef struct { uint32_t idx,delta[2],old,next; } MRChange;
typedef struct { uint32_t n; MRChange slot[2]; } MRPlan;
_Static_assert(sizeof(MRBackup)==96U && sizeof(MRPlan)==44U,"Moment recovery sizes");

static inline uint32_t mr_sub(uint32_t x,uint32_t y) {
    return x>=y?x-y:x+MR_P-y;
}
static inline uint32_t mr_mul(uint32_t x,uint32_t y) {
    /* Both operands are reduced. Only (-1)*(-1) can reach 2^32. */
    return (x==65536U && y==65536U)?1U:(x*y)%MR_P;
}
static uint32_t mr_inv(uint32_t x) {
    /* In F_65537, x^(65535) is the inverse of every nonzero x. */
    uint32_t r=x;
    for (unsigned i=1;i<16U;++i) r=mr_mul(mr_mul(r,r),x);
    return r;
}
static inline uint32_t mr_fold(uint64_t x) {
    /* 2^16 = -1 mod P. No 64-bit division is needed on i386. */
    uint32_t a=(uint32_t)x,b=(uint32_t)(x>>32);
    return (2U*MR_P+(a&65535U)+(b&65535U)-(a>>16)-(b>>16))%MR_P;
}

/* Four successive prefix sums give weights 1, x, C(x+1,2), C(x+2,3)
 * at reverse position x=4096-i. Convert once to raw moments. */
static void mr_scan(const volatile uint32_t *t,MRCode *out) {
    uint64_t a[2]={0,0},b[2]={0,0},c[2]={0,0},d[2]={0,0};
    for (uint32_t i=0;i<MR_TOTAL;++i) {
        uint32_t word=i-MR_BUS<8U?0U:t[i];
        for (unsigned k=0;k<2U;++k) {
            a[k]+=(word>>(16U*k))&65535U;
            b[k]+=a[k]; c[k]+=b[k]; d[k]+=c[k];
        }
    }
    for (unsigned k=0;k<2U;++k) {
        uint32_t *m=out->m[k];
        m[0]=mr_fold(a[k]);
        m[1]=mr_fold(b[k]);
        m[2]=(2U*mr_fold(c[k])+MR_P-m[1])%MR_P;
        m[3]=(6U*mr_fold(d[k])+5U*MR_P-3U*m[2]-2U*m[1])%MR_P;
    }
}
static void mr_tail(const volatile uint32_t *t,uint8_t hash[32]) {
    v11_sha256_bytes((const uint8_t *)(t+MR_TAIL),4U*(MR_TOTAL-MR_TAIL),hash);
}
static void mr_save(const volatile uint32_t *t,MRBackup *copy) {
    mr_scan(t,&copy->code);
    for (unsigned b=0;b<8U;++b) copy->bus[b]=t[MR_BUS+b];
    mr_tail(t,copy->tail);
}
static int mr_add(MRPlan *plan,unsigned lane,uint32_t x,uint32_t delta) {
    if (!x || x>MR_TOTAL || !delta) return 0;
    uint32_t idx=MR_TOTAL-x;
    if (idx-MR_BUS<8U) return 0;
    uint32_t n=0;
    for (;n<plan->n;++n) if (plan->slot[n].idx==idx) break;
    if (n>=2U) return 0;
    if (n==plan->n) {
        plan->slot[n].idx=idx;
        plan->slot[n].delta[0]=plan->slot[n].delta[1]=0;
        ++plan->n;
    }
    if (plan->slot[n].delta[lane]) return 0;
    plan->slot[n].delta[lane]=delta;
    return 1;
}
static int mr_lane(MRPlan *plan,unsigned k,const uint32_t v[4]) {
    uint32_t det=mr_sub(mr_mul(v[0],v[2]),mr_mul(v[1],v[1]));
    if (!det) {
        if (!v[0]) return !(v[1]|v[2]|v[3]);
        uint32_t x=mr_mul(v[1],mr_inv(v[0]));
        return mr_mul(x,v[1])==v[2] && mr_mul(x,v[2])==v[3] && mr_add(plan,k,x,v[0]);
    }
    /* Two distinct errors satisfy M_(i+2)=(x+y)M_(i+1)-xy M_i. */
    uint32_t inv=mr_inv(det);
    uint32_t sum=mr_mul(inv,mr_sub(mr_mul(v[0],v[3]),mr_mul(v[1],v[2])));
    uint32_t product=mr_mul(inv,mr_sub(mr_mul(v[1],v[3]),mr_mul(v[2],v[2])));
    for (uint32_t x=1;x<=MR_TOTAL;++x) {
        uint32_t y=mr_sub(sum,x);
        if (mr_mul(x,y)!=product) continue;
        if (x==y || !y || y>MR_TOTAL) return 0;
        uint32_t a=mr_mul(mr_sub(v[1],mr_mul(y,v[0])),mr_inv(mr_sub(x,y)));
        return mr_add(plan,k,x,a) && mr_add(plan,k,y,mr_sub(v[0],a));
    }
    return 0;
}
static int mr_predict(const volatile uint32_t *t,const MRBackup *copy,MRPlan *plan) {
    MRCode current;
    mr_scan(t,&current);
    plan->n=0;
    for (unsigned k=0;k<2U;++k) {
        uint32_t v[4];
        for (unsigned p=0;p<4U;++p) v[p]=mr_sub(copy->code.m[k][p],current.m[k][p]);
        if (!mr_lane(plan,k,v)) return 0;
    }
    for (unsigned j=0;j<plan->n;++j) {
        MRChange *r=plan->slot+j;
        r->old=t[r->idx]; r->next=0;
        for (unsigned k=0;k<2U;++k) {
            uint32_t part=(((r->old>>(16U*k))&65535U)+r->delta[k])%MR_P;
            if (part>65535U) return 0;
            r->next|=part<<(16U*k);
        }
    }
    return 1;
}
/* Returns one only after full work and suffix verification and exact
 * bus readback. Failed proposals are reverted to the observed damaged
 * values. The bus is known exactly and always restored. */
static int mr_repair(volatile uint32_t *t,const MRBackup *copy,const uint8_t work[32]) {
    for (unsigned b=0;b<8U;++b) t[MR_BUS+b]=copy->bus[b];
    MRPlan plan;
    if (!mr_predict(t,copy,&plan)) return 0;
    for (unsigned j=0;j<plan.n;++j) t[plan.slot[j].idx]=plan.slot[j].next;
    uint8_t hash[32];
    v11_sha256_bytes((const uint8_t *)t,4U*MR_BUS,hash);
    int ok=v11_sha_eq(hash,work);
    mr_tail(t,hash);
    ok&=v11_sha_eq(hash,copy->tail);
    for (unsigned b=0;b<8U;++b) ok&=t[MR_BUS+b]==copy->bus[b];
    for (unsigned j=0;j<plan.n;++j) ok&=t[plan.slot[j].idx]==plan.slot[j].next;
    if (!ok) for (unsigned j=0;j<plan.n;++j) t[plan.slot[j].idx]=plan.slot[j].old;
    return ok;
}
