/* Optional S641 operation. Each phase has exclusive use of its members.
 * Keep columns alive through the two extreme-vector passes. Defer both
 * clean high tails until the power workspace is dead. */
#ifndef V16_WIDE_ARENA_H
#define V16_WIDE_ARENA_H
#include <stdint.h>
#define W_N 524287U
#define W_M 524287U
#define W_D 9437184U
#define W_U (2U*W_D/3U+3U*W_M)
#define W_DEG 16U
#define W_ROW (6U*W_DEG*(W_DEG-1U))
#define W_STREAM (10U*1024U*1024U)
#define W_OVER 3072U
#define W_WORK (2U*W_N+1U+4U*W_M)
typedef int32_t WLit __attribute__((aligned(1),may_alias));
_Static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__,"S641 wire order");
_Static_assert(W_U<(1U<<23) && W_N<(1U<<19) && W_ROW<4000U,"Packed widths");
typedef struct {
    int32_t v[W_M][3];
    int8_t s[W_M][3],bc[W_M];
    int16_t soft[W_N];
    uint32_t base[W_N];
    int32_t u[3U*W_M],H[W_N],Hprior[W_N],Hreinf[W_N],h3[W_N];
    int8_t hard[W_N],best[W_N],witness[W_N];
} WRefine;
typedef struct {
    uint32_t head[W_N+1],occ[3U*W_M];
    uint8_t bytes[W_STREAM];
    uint32_t jump[3U*1024U+128U][2];
    uint32_t at[W_OVER];
    int32_t spill[W_OVER];
    uint32_t hint[1024];
    unsigned spills;
} WPlan;
typedef struct {
    int32_t extreme[2][W_N],nu[W_N],inv[W_N];
    int64_t sum[W_N];
} WVectors;
typedef struct {
    union { WVectors vec; uint32_t repair[W_WORK]; } tmp;
    volatile uint32_t extra[2][W_N-4000U];
} WLate;
typedef struct {
    uint8_t packet[32],diagnostic[32],tail[32];
    uint32_t status,shape[3],values[24];
    uint8_t bits[(W_N+7U)/8U];
} WAnswer;
typedef struct {
    union { struct { uint32_t key[W_U],row[W_N+1]; } index; WRefine solve; } low;
    union { WPlan plan; WLate late; } high;
    WAnswer answer;
} WideMemory;
_Static_assert(sizeof(WRefine)<=4U*(W_U+W_N+1U) && sizeof(WLate)<=sizeof(WPlan),"Phase fit");
_Static_assert(sizeof(WideMemory)<=53U*1024U*1024U && __builtin_offsetof(WAnswer,bits)==208U,"Bank");
#endif
