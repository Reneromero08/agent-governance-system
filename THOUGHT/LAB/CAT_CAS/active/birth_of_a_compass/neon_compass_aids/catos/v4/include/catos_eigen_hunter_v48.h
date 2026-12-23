/*
 * catos_eigen_hunter_v48.h - ABI for CatOS v4.8 Plugin #13:
 *   1. Turbo Single-Launch GPU-Resident 4-Shear SL(2d) Trainer (In-Register w0 + CE + Zero-Eq
 *      Prototype Centroid Pull + O(1)-RAM Algebraic Reverse + Continuous Group Polish for L=256..1024!)
 *   2. GPU-Resident Parallel-Tempering / Simulated Annealing C-Wall 3 Nonlinear Gate Hunter:
 *      - Mode 1: Exact-restoring peeled-branch nonlinear S_{2^{s+1}} Metropolis SA
 *      - Mode 2: Unrestricted arbitrary nonlinear S_16 slice permutation SA on OPEN S_32 (4d+1c, t=5)!
 *      - Mode 3: RTX 3060 4x3 slice hunter + exact GL(4, F_2) lift into 32/32-bijective S_32 (t=6) witnesses!
 *
 * Pure 7-bit ASCII, zero nvcc, zero PyTorch CUDA dependency, zero AVX/AVX2/BMI1/BMI2.
 */
#ifndef CATOS_EIGEN_HUNTER_V48_H
#define CATOS_EIGEN_HUNTER_V48_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define V48_MAX_DHALF       16u
#define V48_MAX_TOKENS      16u
#define V48_MAX_CLASSES     128u
#define V48_MAX_HITS        256u
#define V48_MAX_T           8u
#define V48_MAX_STATES      32u

typedef struct {
    uint64_t seed;
    uint32_t chain_id;
    uint32_t s_bits;
    uint32_t t_calls;
    uint32_t restore_errors;
    uint32_t and_contra;
    uint32_t gate_count;
    uint8_t  gates[V48_MAX_T + 1u][V48_MAX_STATES];
} v48_wall3_hit_t;

typedef struct {
    uint64_t total_evals;
    uint64_t total_accepted;
    uint64_t zero_contra_hits;
    uint32_t n_chains;
    uint32_t sa_steps;
    uint32_t best_restore_err;
    uint32_t best_and_contra;
    uint32_t num_hits_stored;
    double   kernel_ms;
    int32_t  used_gpu;
} v48_sa_summary_t;

typedef struct {
    uint32_t tid;
    uint32_t lifted_ok;
    uint8_t  B1s[5][4];    /* 5 lifted 4x4 GL(4) shift matrices (4 rows of 4 bits each) */
    uint8_t  gates[7][32]; /* Explicit 32/32 bijective S_32 gates U_0..U_6 (t=6) */
} v48_s32_t6_witness_t;

typedef struct {
    uint64_t total_slices;
    uint64_t zero_contra_slices;
    uint32_t lifted_witnesses;
    uint32_t min_contra;
    double   kernel_ms;
    double   lift_ms;
    int32_t  used_gpu;
} v48_slice_summary_t;

int v48_gpu_available(void);

/*
 * 1. Turbo Single-Launch GPU-Resident 4-Shear SL(2*dh) Trainer + Zero-Eq Prototype Pull
 *    + High-Precision Continuous Group Polish (drives ortho & eq err < 1e-6 for L=256..1024!).
 */
int v48_sl4_train_turbo(
    double *s1,
    double *s2,
    double *s3,
    double *s4,
    double *e_init,
    double *w_head,
    double *b_head,
    const uint32_t *train_words,
    const uint32_t *train_lens,
    const uint8_t  *train_targets,
    const uint32_t *train_class_ids,
    uint32_t n_total_classes,
    uint32_t n_train,
    uint32_t max_len,
    uint32_t n_tokens,
    uint32_t d_half,
    uint32_t n_slots,
    uint32_t n_classes,
    const uint32_t *eq_word_a,
    const uint32_t *eq_len_a,
    const uint32_t *eq_word_b,
    const uint32_t *eq_len_b,
    uint32_t n_eq_pairs,
    uint32_t eq_max_len,
    uint32_t epochs,
    uint32_t polish_steps,
    double lr,
    double ortho_weight,
    double eq_weight,
    double proto_weight,
    double tape_std,
    uint64_t seed,
    int use_gpu,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    int n_threads,
    double *out_final_loss,
    double *out_ortho_err,
    double *out_eq_err,
    double *out_max_restore_err,
    double *out_elapsed_ms
);

/*
 * 2. GPU-Resident Unrestricted Nonlinear S_16 Slice Permutation SA on OPEN S_32 (4d+1c, t=5, L=4)
 *    and S_32 (t=6, L=5)! Runs `n_chains` parallel Metropolis chains x `sa_steps` transpositions
 *    directly inside RTX 3060 PTX 7.0 (with bit-exact OpenMP CPU fallback).
 */
int v48_cpu_wall3_nl_slice_sa(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_chains,
    uint32_t sa_steps,
    uint32_t max_hits,
    int n_threads,
    v48_wall3_hit_t *hits_out,
    v48_sa_summary_t *summary_out
);

int v48_gpu_wall3_nl_slice_sa(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_chains,
    uint32_t sa_steps,
    uint32_t max_hits,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    v48_wall3_hit_t *hits_out,
    v48_sa_summary_t *summary_out
);

/*
 * 3. RTX 3060 PTX 4x3 Linear-Slice Hunter + Exact GL(4, F_2) Lift into 32/32-Bijective
 *    Degree-2 S_32 (4d+1c, t=6) Witnesses (plus open t=5 4x3 slice sweep)!
 */
int v48_cpu_wall3_s32_slice_lift(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_slices,
    uint32_t max_witnesses,
    int n_threads,
    v48_s32_t6_witness_t *witnesses_out,
    v48_slice_summary_t *summary_out
);

int v48_gpu_wall3_s32_slice_lift(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_slices,
    uint32_t max_witnesses,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    v48_s32_t6_witness_t *witnesses_out,
    v48_slice_summary_t *summary_out
);

#ifdef __cplusplus
}
#endif

#endif /* CATOS_EIGEN_HUNTER_V48_H */
