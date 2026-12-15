/* All phase transitions are serial. The first 29 planes and the first
 * eight side streams survive while the matrix and vector are live. */
#ifndef V16_BASIS_STORE
#define V16_BASIS_STORE
#define BK_SMALL (K2_MAX_NP/2U)
#define BK_FIXED 29U
#define BK_TILE 64U
#define BK_BITMAP (BK_METHOD>=2 && BK_METHOD!=5)
#define BK_FUSE (BK_METHOD&1)
#define BK_SLOTS (BK_BITMAP?16640U:18248U)
#define BK_MASKS ((K2_MAX_NP+31U)/32U)
_Static_assert(LAN_M==36 && LAN_KEEP==8 && K2_MAX_NP==134940 && !V16_KEEP_PLAIN,"Layout");
_Static_assert(K2_MAX_VECS==8 && K2_MAX_NP%2==0,"Deflation and small rows");

typedef union { int16_t raw[BK_SMALL]; uint8_t code[K2_MAX_NP]; } BLine;
typedef struct {
    uint32_t used,tag;
#if BK_BITMAP
    uint32_t mask[BK_MASKS];
#endif
    uint8_t spill[BK_SLOTS];
} BSide;

typedef struct {
    union {
        struct { BLine row[BK_FIXED]; BSide keep[LAN_KEEP]; } base;
        int16_t deflated[K2_MAX_VECS][K2_MAX_NP];
    } low;
    union {
        struct { BLine row[LAN_M-BK_FIXED]; int16_t hot[K2_MAX_NP]; } work;
        int32_t Y[K2_MAX_N][K2_MAX_N];
    } mat;
    union { BSide side[LAN_M-LAN_KEEP]; int32_t x[K2_MAX_NP]; } next;
} BBasis;

typedef union {
    BBasis basis;
    uint16_t and8[65536];
    uint16_t and10[1048576];
    uint8_t sl[500010];
} V16Phases;
_Static_assert(sizeof(BLine)==K2_MAX_NP && sizeof(V16Phases)==sizeof(BBasis),"Reservation");
_Static_assert(sizeof(V16Phases)<6400000U,"Budget");
static V16Phases v16_store;
#define g_s2m_ftab (v16_store.and8)
#define g_t10_ftab (v16_store.and10)
#define g_v8_sl_bits (v16_store.sl)
#define BK_BANK (v16_store.basis)
#define g_k2_x (BK_BANK.next.x)
#define g_k2_Y (BK_BANK.mat.Y)
#define BK_HOT (BK_BANK.mat.work.hot)

static inline BLine *bk_row(unsigned j) {
    return j<BK_FIXED ? &BK_BANK.low.base.row[j] : &BK_BANK.mat.work.row[j-BK_FIXED];
}
static inline BSide *bk_side(unsigned j) {
    return j<LAN_KEEP ? &BK_BANK.low.base.keep[j] : &BK_BANK.next.side[j-LAN_KEEP];
}
#endif
