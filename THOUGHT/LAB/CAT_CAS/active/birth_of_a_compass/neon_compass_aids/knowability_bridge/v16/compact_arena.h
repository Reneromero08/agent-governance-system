/* One serialized leaf at a time. Only the legacy leaf or the S631 leaf
 * owns this space. The two translation units share this declaration. */
#ifndef V16_COMPACT_ARENA_H
#define V16_COMPACT_ARENA_H
#include <stdint.h>
#define CM_N 32767U
#define CM_M 33282U
#define CM_D 1500000U
/* Two thirds of the directed terms are crossed pairs. Each of the
 * remaining targets belongs to the three residual pairs of a clause. */
#define CM_U (2U*CM_D/3U+3U*CM_M)
#define CM_SPILL 32U
typedef struct {
    int16_t v[CM_M][3];
    int8_t s[CM_M][3],bc[CM_M];
    int16_t soft[CM_N];
    uint32_t base[CM_N];
    int32_t u[3U*CM_M],H[CM_N],Hprior[CM_N],Hreinf[CM_N],h3[CM_N];
    int8_t hard[CM_N],best[CM_N],witness[CM_N];
    int32_t extreme[2][CM_N],nu[CM_N],inv[CM_N];
    int64_t sum[CM_N];
} CmLater;

typedef struct {
    uint8_t packet[32],diagnostic[32],tail[32];
    uint32_t status,shape[3],values[24];
    uint8_t bits[4096];
} S63Answer;
_Static_assert(__builtin_offsetof(S63Answer,bits)==208U,"Proof header");

typedef struct {
    uint32_t key[CM_U];
    union { uint32_t y[CM_U]; CmLater solve; } high;
    uint32_t head[CM_N+1],row[CM_N+1];
    uint16_t occ[3*CM_M];
    int16_t lit[3*CM_M];
    volatile uint32_t extra[2][CM_N-4000U];
    uint32_t spill_id[CM_SPILL],spills;
    int32_t spill_value[CM_SPILL];
    unsigned cut[2],cached[2],occupied;
    /* Short inverse programs use space below the existing bank limit. */
    uint32_t reverse[2048][2];
    uint32_t hint[1024];
    S63Answer answer;
} CmStorage;
_Static_assert(sizeof(CmLater)<=sizeof(((CmStorage *)0)->high.y),"Overlapping phases");
_Static_assert(sizeof(CmStorage)<=9715680U,"Exceeds legacy basis");
_Static_assert(CM_U < (1U<<21) && CM_M<65536U,"Index width");
_Static_assert(2*CM_N+1+4*CM_M<=CM_U,"Consumed keys must fit witness search");
#endif
