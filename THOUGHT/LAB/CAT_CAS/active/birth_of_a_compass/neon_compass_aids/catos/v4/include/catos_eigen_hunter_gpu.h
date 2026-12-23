/*
 * catos_eigen_hunter_gpu.h - ABI for CatOS v4.7 Plugin #12:
 *   Fused RTX 3060 PTX 7.0 + Zero-AVX OpenMP Neural 4-Shear SL Engine & C-Wall 3 Gate Hunter.
 *
 * Pure 7-bit ASCII, zero nvcc, zero PyTorch CUDA dependency, zero AVX/AVX2/BMI1/BMI2.
 */
#ifndef CATOS_EIGEN_HUNTER_GPU_H
#define CATOS_EIGEN_HUNTER_GPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EH_MAX_DHALF      16u
#define EH_MAX_TOKENS     16u
#define EH_Q16_SCALE      65536.0
#define EH_HUNT_MAX_HITS  1024u
#define EH_HUNT_MAX_T     8u
#define EH_HUNT_MAX_STATES 32u

typedef struct {
    uint64_t seed;
    uint32_t tid;
    uint32_t s_bits;
    uint32_t t_calls;
    uint32_t restore_errors;
    uint32_t and_contra;
    uint32_t nonlinear_flags;
    uint32_t gate_count;
    uint8_t  gates[EH_HUNT_MAX_T + 1u][EH_HUNT_MAX_STATES];
} eh_wall3_hit_t;

typedef struct {
    uint64_t total_candidates;
    uint64_t exact_restoring;
    uint64_t zero_contra_hits;
    uint32_t min_contra_restoring;
    uint32_t num_hits_stored;
    double   kernel_ms;
    int32_t  used_gpu;
} eh_wall3_summary_t;

/*
 * 1. Exact Q16 4-Shear Universal SL(2*dh) 2-Pass Catalytic Rollout + Exact Algebraic Reverse.
 *    Layout:
 *      m1..m4: [n_tokens, dh, dh] row-major float64 bounded shear matrices (M = 3*tanh(S))
 *      e_q:    [2*dh] Q16-quantized probe vector
 *      w0:     [n_batch, 2*dh] Q16-quantized dirty tapes
 *      words:  [n_batch, seq_len] uint32 token ids in [0, n_tokens-1]
 *    Outputs (all [n_batch, 2*dh] float64):
 *      delta_out  = w1_end - w2_end (exact dirty-tape cancellation!)
 *      w1_end_out = end of Pass 1 (may be NULL)
 *      w_rec1_out = exact algebraic reverse of Pass 1 minus e_q (may be NULL)
 *      w_rec2_out = exact algebraic reverse of Pass 2 (may be NULL)
 */
int eh_cpu_sl4_rollout_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    int run_uncompute,
    double *delta_out,
    double *w1_end_out,
    double *w_rec1_out,
    double *w_rec2_out,
    int n_threads
);

int eh_gpu_sl4_rollout_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    int run_uncompute,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    double *delta_out,
    double *w1_end_out,
    double *w_rec1_out,
    double *w_rec2_out,
    double *out_kernel_ms
);

/*
 * 2. Fused O(1)-RAM Algebraic-Reverse Backprop for 4-Shear SL(2*dh) Catalytic Core.
 *    Forward runs on w1 = w0 + e_q and w2 = w0 (storing ONLY w1_end, w2_end - O(1) RAM!),
 *    receives upstream gradient d_delta [n_batch, 2*dh], and runs exact algebraic reverse
 *    t = L-1 .. 0 to accumulate exact analytical STE gradients wrt m1..m4 and e_q!
 *    Bit-exact CPU OpenMP === RTX 3060 PTX parity (float64, no FMA contraction).
 */
int eh_cpu_sl4_o1_grad_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    const double *d_delta,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    double *gm1_out,
    double *gm2_out,
    double *gm3_out,
    double *gm4_out,
    double *ge_out,
    double *max_restore_err_out,
    int n_threads
);

int eh_gpu_sl4_o1_grad_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    const double *d_delta,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    double *gm1_out,
    double *gm2_out,
    double *gm3_out,
    double *gm4_out,
    double *ge_out,
    double *max_restore_err_out,
    double *out_kernel_ms
);

/*
 * 3. Fused End-to-End Multi-Epoch 4-Shear SL(2*dh) Catalytic Trainer (Adam + O(1)-RAM Reverse).
 *    Trains S1..S4 [n_tokens, dh, dh], e_init [2*dh], W_head [n_out, 2*dh], b_head [n_out]
 *    for multi-head 5-way permutation cross-entropy (n_slots x 5 logits, e.g. S_5: 5x5=25)
 *    plus orthogonality regularization ||R(g)^T R(g) - I||^2 and optional training-only
 *    equivalence-pair regularization (n_eq_pairs == 0 disables equivalence pairs cleanly!).
 *    Runs on CPU OpenMP or RTX 3060 PTX (`use_gpu = 1`), keeping device buffers resident
 *    across all epochs for maximum throughput!
 */
int eh_sl4_train_s5_fused(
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
    double lr,
    double ortho_weight,
    double eq_weight,
    double tape_std,
    uint64_t seed,
    int use_gpu,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    int n_threads,
    double *out_final_loss,
    double *out_max_restore_err,
    double *out_elapsed_ms
);

/*
 * 4. Fused C-Wall 3 Nonlinear Catalytic Gate Hunter (CPU OpenMP & RTX 3060 PTX 7.0).
 *    Tests millions of globally bijective nonlinear S_{2^{s+1}} (s=3 -> S_16, s=4 -> S_32)
 *    catalytic circuits in registers for exact 100% restoration AND AND_s realizability.
 *    hunt_mode:
 *      0 = general c-branched nonlinear GL(s, F_2) + arbitrary f_j(r) + Toffoli shear
 *      1 = peeled-branch nonlinear piecewise-affine S_{2^{s+1}} manifold (fast exact witness discovery)
 */
int eh_cpu_wall3_hunt(
    uint32_t s_bits,
    uint32_t t_calls,
    uint32_t hunt_mode,
    uint64_t base_seed,
    uint32_t n_candidates,
    uint32_t max_hits,
    int n_threads,
    eh_wall3_hit_t *hits_out,
    eh_wall3_summary_t *summary_out
);

int eh_gpu_wall3_hunt(
    uint32_t s_bits,
    uint32_t t_calls,
    uint32_t hunt_mode,
    uint64_t base_seed,
    uint32_t n_candidates,
    uint32_t max_hits,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    eh_wall3_hit_t *hits_out,
    eh_wall3_summary_t *summary_out
);

int eh_gpu_available(void);

#ifdef __cplusplus
}
#endif

#endif /* CATOS_EIGEN_HUNTER_GPU_H */
