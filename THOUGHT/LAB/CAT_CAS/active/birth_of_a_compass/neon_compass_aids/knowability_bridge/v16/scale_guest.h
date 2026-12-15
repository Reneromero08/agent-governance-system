/* Standalone experimental OP63. Public body is S631, n, m, seed,
 * m signed int16 triples. Four-byte little-endian header fields.
 * This leaf never assumes backing memory past either physical tape. */
#ifndef V16_SCALE_GUEST_H
#define V16_SCALE_GUEST_H
#define S63_MAX_M 33282U
#define S63_CAP 1500000U
#define S63_WORDS (2U*32767U+1U+9U*S63_MAX_M)
static uint32_t s63_work[S63_WORDS];
static int16_t s63_lit[3*S63_MAX_M];
static PowerTerm s63_terms[S63_CAP];
static PowerCell s63_cells[S63_CAP];
static int8_t s63_witness[32767];
typedef struct {
    uint8_t packet[32],diagnostic[32],tail[32];
    uint32_t status,shape[3],values[24];
    uint8_t bits[4096];
} S63Answer;
_Static_assert(__builtin_offsetof(S63Answer,bits)==208U,"Packed proof header");
static S63Answer s63_answer;

static uint32_t s63_word(const uint8_t *p) {
    return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
}
static int s63_admit(const uint8_t *p,unsigned size) {
    if (size<16U || s63_word(p)!=0x31333653U) return 0;
    unsigned n=s63_word(p+4),m=s63_word(p+8);
    if (n<3 || n>32767 || m>S63_MAX_M || size!=16U+6U*m) return 0;
    for (unsigned i=0;i<3U*m;++i)
        s63_lit[i]=(int16_t)(p[16U+2U*i]+256U*(uint32_t)p[17U+2U*i]);
    int need=pp_size(n,m,s63_lit,6U*m,s63_work,S63_WORDS);
    return need>=0 && (uint32_t)need<=S63_CAP;
}
int v11_external_route_ok(uint32_t op,const uint8_t *p,uint32_t size) {
    return op!=63U || s63_admit(p,size);
}

/* A trusted primary seed describes the entry state in this restricted ABI.
 * Mode 0 checks both physical buffers before initializing the clean tails.
 * Mode 1 checks every primary word, diagnostic suffix and unused diagnostic.
 * Mode 2 regenerates the intentional diagnostic only, mode 3 both arrays,
 * and mode 4 verifies both completely. */
static int s63_state(volatile uint32_t *t,volatile uint32_t *d,unsigned n,uint32_t seed,unsigned mode) {
    unsigned length=n>4000U?n+96U:4096U;
    uint32_t diff=0;
    for (unsigned i=0;i<length;++i) {
        seed=1664525U*seed+1013904223U;
        uint32_t expected=seed^0xa5a55a5aU;
        volatile uint32_t *x=i<4096U?t+i:s63_extra[0]+(i-4096U);
        volatile uint32_t *y=i<4096U?d+i:s63_extra[1]+(i-4096U);
        if (mode==3 || (mode==0 && i>=4096U)) *x=seed;
        if (mode==2 || mode==3 || (mode==0 && i>=4096U)) *y=expected;
        diff|=*x^seed;
        if (mode!=1 || (i<4096U && (i>=4000U || i>=n))) diff|=*y^expected;
    }
    return !diff;
}
static void s63_reject(const char *reason) {
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":63,\"rejected\":true,\"error\":\"");
    v11_serial_puts(reason);
    v11_serial_puts("\"}");
    v11_emit_json_end();
}
static void s63_put_words(const uint32_t *v,unsigned n) {
    for (unsigned i=0;i<n;++i) {
        if (i) v11_serial_putc(',');
        v11_serial_put_u32(v[i]);
    }
}
static void s63_leaf(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *p,uint32_t size,
                     const uint8_t before[32],const uint8_t packet[32],const uint8_t holo[32],
                     uint32_t packet_size,const uint8_t abc[32]) {
    if (v11_get_in_pipeline()) { s63_reject("standalone_only"); return; }
    if (!v11_mb_magic_is_ok() || t!=(volatile uint32_t *)HOLO_V11_TAPE_ADDR ||
        d!=(volatile uint32_t *)HOLO_V11_KILL_ADDR || size+64U!=packet_size ||
        !s63_admit(p,size)) { s63_reject("invalid_body"); return; }
    unsigned n=s63_word(p+4),m=s63_word(p+8),seed=s63_word(p+12);
    unsigned length=n>4000U?n+96U:4096U;
    unsigned bytes=(n+7U)/8U;
    if (!s63_state(t,d,n,seed,0)) { s63_reject("entry_preimage"); return; }
    S63Answer *a=&s63_answer;
    int rc=sp_complete(n,m,s63_lit,6U*m,s63_work,S63_WORDS,s63_terms,s63_cells,S63_CAP,
                       a->shape,t,d,length,16U,16U,a->values,s63_witness,0);
    if (rc<1 || rc>3 || !s63_state(t,d,n,seed,1)) {
        int restored=s63_state(t,d,n,seed,3);
        s63_reject(restored?"computation_refused":"recovery_failed");
        return;
    }
    v11_sha256_bytes((const uint8_t *)d,16384U,a->diagnostic);
    v11_sha256_bytes((const uint8_t *)s63_extra[1],4U*(length-4096U),a->tail);
    if (!s63_state(t,d,n,seed,2) || !s63_state(t,d,n,seed,4)) {
        int restored=s63_state(t,d,n,seed,3);
        s63_reject(restored?"restore_refused":"recovery_failed");
        return;
    }
    uint8_t after[32],seal_hash[32];
    v11_sha256_bytes((const uint8_t *)t,16384U,after);
    if (!v11_sha_eq(after,before)) { s63_reject("wrong_digest"); return; }
    for (unsigned i=0;i<32;++i) a->packet[i]=packet[i];
    a->status=(uint32_t)(rc-1);
    for (unsigned i=0;i<bytes;++i) a->bits[i]=0;
    for (unsigned i=0;i<n;++i) {
        if (s63_witness[i]!=1 && s63_witness[i]!=-1) { s63_reject("nonbinary"); return; }
        if (s63_witness[i]>0) a->bits[i/8U]|=(uint8_t)(1U<<(i%8U));
    }
    v11_sha256_bytes((const uint8_t *)a,208U+bytes,seal_hash);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":63,\"mb_magic_ok\":true,\"sha_abc\":\""); v11_serial_put_sha(abc);
    v11_serial_puts("\",\"initrd_sha256\":\""); v11_serial_put_sha(packet);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(after);
    v11_serial_puts("\",\"tape_restored_exact\":true,\"diagnostic_restored_exact\":true");
    v11_serial_puts(",\"diagnostic_effect\":\""); v11_serial_put_sha(a->diagnostic);
    v11_serial_puts("\",\"extra_effect\":\""); v11_serial_put_sha(a->tail);
    v11_serial_puts("\",\"status\":"); v11_serial_put_u32(a->status);
    v11_serial_puts(",\"shape\":["); s63_put_words(a->shape,3);
    v11_serial_puts("],\"values\":["); s63_put_words(a->values,24);
    v11_serial_puts("],\"witness\":\"");
    static const char hex[]="0123456789abcdef";
    for (unsigned i=0;i<bytes;++i) {
        v11_serial_putc(hex[a->bits[i]>>4]);
        v11_serial_putc(hex[a->bits[i]&15U]);
    }
    v11_serial_puts("\",\"seal\":\""); v11_serial_put_sha(seal_hash);
    v11_serial_puts("\"}"); v11_emit_json_end();
    v11_leaf_complete();
}
#ifndef S63_HOST
void v11_register_external_modules(void) {
    const HoloModuleDesc desc={63U,"S631_SPARSE_K2",0U,3999U,4000U,0U,0U,
        HOLO_RET_EXACT_SHA256,HOLO_CAP_POLICY_NONE,0U,0U,s63_leaf};
    (void)v11_register_module(&desc);
}
#endif
#endif
