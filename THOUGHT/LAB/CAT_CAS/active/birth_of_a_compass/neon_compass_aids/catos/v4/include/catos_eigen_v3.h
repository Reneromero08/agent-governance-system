#ifndef CATOS_EIGEN_V3_H
#define CATOS_EIGEN_V3_H

/*
 * catos_eigen_v3.h - CatOS v4.3 Zero-AVX C11 Exact Q15 Reversible Feistel Plugin (#9)
 *
 * Strictly zero AVX/AVX2/BMI1/BMI2 instructions (100% Phenom-safe C11).
 * Provides mathematically 0-bit-error integer Q15 complex Feistel forward/inverse
 * catalytic tape operations and native Q15 complex phase-product interference.
 */

#include <stddef.h>
#include <stdint.h>

#define EV3_OK                0
#define EV3_ERR_ARG          -1
#define EV3_ERR_RESTORE     -14

#define EV3_MAX_DIM          64U
#define EV3_Q15_SHIFT        15

/* Single exact Q15 complex Feistel layer forward on complex vector (re[d], im[d])
 * conditioned on read-only step token (tok_re[d], tok_im[d]) and weights (w_f, w_g).
 * Exact integer addition mod 2^32 guarantees ZERO drift on inverse! */
int ev3_feistel_q15_forward(
    int32_t *w_re,
    int32_t *w_im,
    const int32_t *tok_re,
    const int32_t *tok_im,
    const int16_t *wf_re,
    const int16_t *wf_im,
    const int16_t *wg_re,
    const int16_t *wg_im,
    uint32_t d,
    uint32_t rounds
);

/* Exact algebraic inverse of ev3_feistel_q15_forward (bit-for-bit 0-error restoration). */
int ev3_feistel_q15_inverse(
    int32_t *w_re,
    int32_t *w_im,
    const int32_t *tok_re,
    const int32_t *tok_im,
    const int16_t *wf_re,
    const int16_t *wf_im,
    const int16_t *wg_re,
    const int16_t *wg_im,
    uint32_t d,
    uint32_t rounds
);

/* Full streaming catalytic borrow -> disturb -> capture -> exact uncompute over T steps.
 * Outputs:
 *   - disturbed_re/im: final disturbed tape W_T (length d)
 *   - restored_re/im : uncomputed tape W_rec (MUST match input W_0 bit-for-bit!)
 *   - returns EV3_OK iff exact bit-for-bit restoration holds (0-bit error), else EV3_ERR_RESTORE. */
int ev3_catalytic_stream_run(
    const int32_t *w0_re,
    const int32_t *w0_im,
    const int32_t *toks_re,   /* T * d */
    const int32_t *toks_im,   /* T * d */
    const int16_t *wf_re,     /* (d/2) * d */
    const int16_t *wf_im,
    const int16_t *wg_re,
    const int16_t *wg_im,
    uint32_t T,
    uint32_t d,
    uint32_t rounds,
    int32_t *disturbed_re_out,
    int32_t *disturbed_im_out,
    int32_t *restored_re_out,
    int32_t *restored_im_out
);

/* Native Q15 complex phase-product interference: out = (a * b) >> 15 */
int ev3_complex_phase_mul_q15(
    const int32_t *a_re,
    const int32_t *a_im,
    const int32_t *b_re,
    const int32_t *b_im,
    uint32_t d,
    int32_t *out_re,
    int32_t *out_im
);

/* ============================================================================
 * Megabyte-Scale Multi-Core OpenMP Exact Catalytic RAM Engine (v4.4)
 * Operates in-place on arbitrary-size dirty buffers (256 B .. 64+ MiB)
 * as paired 32-bit half-words (L[i], R[i]) for i in 0..n_pairs-1.
 * Guarantees 0-bit exact restoration across ANY n_pairs and ANY T steps!
 * ========================================================================== */
int ev3_omp_feistel_borrow(
    uint32_t *tape_u32,           /* 2 * n_pairs uint32_t cells (in-place!) */
    size_t n_pairs,
    const uint32_t *step_keys,    /* T keys */
    uint32_t T,
    const uint32_t *inject_idx,   /* Optional K orthogonal slot indices (NULL if K==0) */
    const int32_t *inject_delta,  /* Optional K signed clean deltas */
    size_t K,
    int n_threads
);

int ev3_omp_feistel_uncompute(
    uint32_t *tape_u32,           /* 2 * n_pairs uint32_t cells (in-place -> restores W_0 exact!) */
    size_t n_pairs,
    const uint32_t *step_keys,    /* Same T keys */
    uint32_t T,
    const uint32_t *inject_idx,   /* Same K indices (or NULL if K==0) */
    const int32_t *inject_delta,  /* Same K deltas (or NULL if K==0) */
    size_t K,
    int n_threads
);

/* Fast zero-copy catalytic bit-capacity test:
 * Borrows tape_u32, injects K clean payload bits via additive phase modulation INSIDE T
 * full-tape Feistel scramble rounds, extracts clean difference on K slots before reverse
 * uncomputation, and verifies exact 0-bit restoration of ALL 2*n_pairs cells! */
int ev3_omp_catalytic_capacity_roundtrip(
    uint32_t *tape_u32,
    size_t n_pairs,
    const uint32_t *step_keys,
    uint32_t T,
    const uint8_t *clean_bits_in,   /* length K (0 or 1) */
    uint8_t *clean_bits_out,        /* length K recovered strictly via catalytic cancellation */
    size_t K,
    int n_threads
);

#endif /* CATOS_EIGEN_V3_H */
