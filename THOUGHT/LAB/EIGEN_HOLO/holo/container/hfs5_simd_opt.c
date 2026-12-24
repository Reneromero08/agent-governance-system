/*
 * hfs5_simd_opt.c - Strictly Opt-In Native AVX2+FMA Compute Kernel for HFS5
 *
 * IMPORTANT BOUNDARY:
 *   This file is compiled into a SEPARATE optional shared library (`libhfs5_simd_opt.so`)
 *   ONLY when explicitly requested (`use_simd_opt=True`). The golden reference library
 *   `hfs5_accel.c` (`libhfs5_accel.so`) remains 100% zero-AVX / zero-BMI.
 *
 *   Because AVX2+FMA uses 8-lane horizontal reduction and fused multiply-add, outputs
 *   differ from left-to-right scalar IEEE-754 addition by ~1e-6 (ULP rounding order).
 *   Callers can verify every matvec against the zero-AVX golden oracle explicitly.
 */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>

static inline void hfs5_simd_decode_row_to_f32(
    const uint8_t *sf_bytes,
    const uint8_t *exp_stream,
    const uint8_t *palette14,
    uint32_t count,
    float *out_f32
) {
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    size_t byte_pos = 0;

    for (uint32_t i = 0; i < count; ++i) {
        if (bitcnt < 12) {
            bitbuf |= ((uint64_t)exp_stream[byte_pos++]) << bitcnt;
            bitcnt += 8;
            bitbuf |= ((uint64_t)exp_stream[byte_pos++]) << bitcnt;
            bitcnt += 8;
        }
        uint32_t code = (uint32_t)(bitbuf & 7u);
        bitbuf >>= 3;
        bitcnt -= 3;
        uint32_t exp8;
        if (code < 7u) {
            exp8 = (uint32_t)palette14[code];
        } else {
            uint32_t code2 = (uint32_t)(bitbuf & 7u);
            bitbuf >>= 3;
            bitcnt -= 3;
            if (code2 < 7u) {
                exp8 = (uint32_t)palette14[7u + code2];
            } else {
                if (bitcnt < 8) {
                    bitbuf |= ((uint64_t)exp_stream[byte_pos++]) << bitcnt;
                    bitcnt += 8;
                }
                exp8 = (uint32_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bitcnt -= 8;
            }
        }
        uint32_t sf = (uint32_t)sf_bytes[i];
        uint32_t sign = (sf >> 7) & 1u;
        uint32_t frac = sf & 0x7Fu;
        uint32_t bf16 = (sign << 15) | (exp8 << 7) | frac;
        union { uint32_t u; float f; } cv;
        cv.u = bf16 << 16;
        out_f32[i] = cv.f;
    }
}

static inline float hfs5_avx2_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

/*
 * Batch AVX2+FMA matvec across all `n_rows` palette-compressed BF16 rows in a single C call.
 * `sf_ptrs[r]` and `exp_ptrs[r]` point directly to zero-copy 4K/64B mmap payloads in HFS5!
 */
int hfs5_simd_bf16_palette_matvec_f32(
    uint32_t n_rows,
    uint32_t cols,
    const uint8_t * const *sf_ptrs,
    const uint8_t * const *exp_ptrs,
    const uint8_t *palette14,
    const float *x_f32,
    float *y_out,
    float *scratch_row
) {
    if (!sf_ptrs || !exp_ptrs || !palette14 || !x_f32 || !y_out || !scratch_row) {
        return -2;
    }
    for (uint32_t r = 0; r < n_rows; ++r) {
        hfs5_simd_decode_row_to_f32(sf_ptrs[r], exp_ptrs[r], palette14, cols, scratch_row);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        uint32_t c = 0;
        for (; c + 16u <= cols; c += 16u) {
            __m256 w0 = _mm256_loadu_ps(scratch_row + c);
            __m256 x0 = _mm256_loadu_ps(x_f32 + c);
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            __m256 w1 = _mm256_loadu_ps(scratch_row + c + 8u);
            __m256 x1 = _mm256_loadu_ps(x_f32 + c + 8u);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        }
        __m256 acc = _mm256_add_ps(acc0, acc1);
        for (; c + 8u <= cols; c += 8u) {
            __m256 w0 = _mm256_loadu_ps(scratch_row + c);
            __m256 x0 = _mm256_loadu_ps(x_f32 + c);
            acc = _mm256_fmadd_ps(w0, x0, acc);
        }
        float sum = hfs5_avx2_hsum256(acc);
        for (; c < cols; ++c) {
            sum += scratch_row[c] * x_f32[c];
        }
        y_out[r] = sum;
    }
    return 0;
}
