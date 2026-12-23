#ifndef CATOS_WALL2_GPU_H
#define CATOS_WALL2_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact S_5 + nonlinear bit table descriptor passed straight from core_wall2_harness.S5 */
typedef struct {
    uint8_t mul[120 * 120];
    uint8_t nlL[120];
    uint8_t nlR[120];
    uint32_t id_elem;
    uint32_t gL0;
    uint32_t gL1;
    uint32_t gR0;
    uint32_t gR1;
    uint32_t inv_gL0;
    uint32_t inv_gL1;
    uint32_t inv_gR0;
    uint32_t inv_gR1;
} w2_s5_table_t;

/*
 * CPU OpenMP exact balanced_s5_pingpong batch evaluator (w <= 32 bits packed in uint32_t).
 * If do_reverse != 0, also executes exact algebraic backward step_rl^-1 / step_lr^-1
 * and writes restored tapes to restored_tapes_out and restored q to restored_q_out.
 * Returns 0 on success.
 */
int w2_cpu_s5_pingpong_batch(
    const w2_s5_table_t *tbl,
    const uint32_t *init_tapes,
    uint32_t n_tapes,
    uint32_t width_w,
    uint32_t t_sweeps,
    int do_reverse,
    uint32_t *final_tapes_out,
    uint8_t *final_q_out,
    uint32_t *restored_tapes_out,
    uint8_t *restored_q_out,
    int n_threads
);

/*
 * RTX 3060 native CUDA Driver API + PTX 7.0 exact balanced_s5_pingpong batch evaluator.
 * Strictly respects granted_vram_mib and yield_us (desktop-safe).
 * Bit-for-bit identical to w2_cpu_s5_pingpong_batch and core_wall2_harness.oracle_balanced_s5_pingpong.
 * Returns 0 on success, < 0 if GPU unavailable or budget exceeded.
 */
int w2_gpu_s5_pingpong_batch(
    const w2_s5_table_t *tbl,
    const uint32_t *init_tapes,
    uint32_t n_tapes,
    uint32_t width_w,
    uint32_t t_sweeps,
    int do_reverse,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    uint32_t *final_tapes_out,
    uint8_t *final_q_out,
    uint32_t *restored_tapes_out,
    uint8_t *restored_q_out,
    double *out_kernel_ms
);

/*
 * CPU OpenMP & RTX 3060 PTX exact tall_skinny_treeeval batch evaluator (n_leaves <= 16, b <= 4).
 * Each input entry packs n_leaves b-bit values in a uint64_t: leaf i is at bits [i*b .. (i+1)*b-1].
 */
int w2_cpu_treeeval_batch(
    const w2_s5_table_t *tbl,
    const uint64_t *packed_leaves,
    uint32_t n_instances,
    uint32_t n_leaves,
    uint32_t height_h,
    uint32_t bits_b,
    uint8_t *root_out,
    int n_threads
);

int w2_gpu_treeeval_batch(
    const w2_s5_table_t *tbl,
    const uint64_t *packed_leaves,
    uint32_t n_instances,
    uint32_t n_leaves,
    uint32_t height_h,
    uint32_t bits_b,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    uint8_t *root_out,
    double *out_kernel_ms
);

#ifdef __cplusplus
}
#endif

#endif /* CATOS_WALL2_GPU_H */
