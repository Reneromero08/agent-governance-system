/* Full public V15.1 dimensions. The dispatcher runs one leaf at a time.
 * During projection the low rows and the upper basis bank are both live.
 * Only when all coordinates have been projected may the upper bank
 * switch to its matrix member. The residual vector always stays separate. */
#ifndef V16_PHASE_STORE_H
#define V16_PHASE_STORE_H
#define V16_LOW (2U*LAN_KEEP)
typedef struct {
    int32_t x[K2_MAX_NP];
    int32_t Y[K2_MAX_N][K2_MAX_N];
#if V16_KEEP_PLAIN
    int32_t Z[K2_MAX_N][K2_MAX_N];
#endif
} V16Reg;
typedef struct {
    int16_t first[V16_LOW][K2_MAX_NP];
    union {
        int16_t last[LAN_M-V16_LOW][K2_MAX_NP];
        V16Reg matrix;
    } upper;
} V16Basis;
typedef union {
    V16Basis basis;
    uint16_t and8[65536];
    uint16_t and10[1048576];
    uint8_t sl[500010];
} V16Phases;
_Static_assert(K2_MAX_VECS<=V16_LOW && LAN_KEEP<V16_LOW && V16_LOW<LAN_M,"Live rows");
_Static_assert(sizeof(V16Reg)<=sizeof(((V16Basis *)0)->upper.last),"Upper bank too small");
_Static_assert(sizeof(V16Phases)==2U*LAN_M*K2_MAX_NP,"Unexpected arena growth");
static V16Phases v16_store;
#define g_s2m_ftab (v16_store.and8)
#define g_t10_ftab (v16_store.and10)
#define g_v8_sl_bits (v16_store.sl)
#define g_k2_x (v16_store.basis.upper.matrix.x)
#define g_k2_Y (v16_store.basis.upper.matrix.Y)
#if V16_KEEP_PLAIN
#define g_k2_Z (v16_store.basis.upper.matrix.Z)
#endif

static inline int16_t *v16_row(unsigned j) {
    if (j<V16_LOW) return v16_store.basis.first[j];
    return v16_store.basis.upper.last[j-V16_LOW];
}
#endif
