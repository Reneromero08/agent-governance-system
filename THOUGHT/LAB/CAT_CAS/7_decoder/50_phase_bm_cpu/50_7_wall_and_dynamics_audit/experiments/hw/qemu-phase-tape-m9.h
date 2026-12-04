/*
 * qemu-phase-tape-m9.h - mode 9 limb arithmetic for the phase/pi tape.
 *
 * Pure integer code, no QEMU dependency, so the exact functions used by the
 * device can be compiled and tested standalone.
 *
 * Convention: limbs are little-endian uint32_t. L includes one spare top limb
 * so a doubled value cannot overflow. N has its spare top limb zero and no
 * bits above n. All values are < N.
 */
#ifndef QEMU_PHASE_TAPE_M9_H
#define QEMU_PHASE_TAPE_M9_H

#include <stdint.h>
#include <string.h>

#define M9_MAX_LIMBS (2048 / 32 + 2)

static inline int m9_cmp(const uint32_t *a, const uint32_t *b, uint32_t L)
{
    for (int i = (int)L - 1; i >= 0; i--) {
        if (a[i] != b[i]) {
            return a[i] < b[i] ? -1 : 1;
        }
    }
    return 0;
}

static inline void m9_add_raw(uint32_t *a, const uint32_t *b, uint32_t L)
{
    uint64_t carry = 0;
    for (uint32_t i = 0; i < L; i++) {
        uint64_t t = (uint64_t)a[i] + b[i] + carry;
        a[i] = (uint32_t)t;
        carry = t >> 32;
    }
}

static inline void m9_sub_raw(uint32_t *a, const uint32_t *b, uint32_t L)
{
    uint64_t borrow = 0;
    for (uint32_t i = 0; i < L; i++) {
        uint64_t t = (uint64_t)a[i] - b[i] - borrow;
        a[i] = (uint32_t)t;
        borrow = (t >> 32) & 1;
    }
}

static inline void m9_add_mod(uint32_t *a, const uint32_t *b,
                              const uint32_t *N, uint32_t L)
{
    m9_add_raw(a, b, L);
    if (m9_cmp(a, N, L) >= 0) {
        m9_sub_raw(a, N, L);
    }
}

static inline void m9_sub_mod(uint32_t *a, const uint32_t *b,
                              const uint32_t *N, uint32_t L)
{
    if (m9_cmp(a, b, L) >= 0) {
        m9_sub_raw(a, b, L);
    } else {
        m9_add_raw(a, N, L);
        m9_sub_raw(a, b, L);
    }
}

/* out = a * x mod N, for a 32-bit multiplier a. */
static inline void m9_mul_small_mod(uint32_t *out, const uint32_t *x,
                                    uint32_t a, const uint32_t *N, uint32_t L)
{
    uint32_t base[M9_MAX_LIMBS];
    memcpy(base, x, (size_t)L * sizeof(uint32_t));
    memset(out, 0, (size_t)L * sizeof(uint32_t));
    for (int i = 0; i < 32; i++) {
        if ((a >> i) & 1u) {
            m9_add_mod(out, base, N, L);
        }
        m9_add_mod(base, base, N, L);
    }
}

/* out = c * x mod N, for a full n-bit c (nbits <= 2048). */
static inline void m9_mul_mod(uint32_t *out, const uint32_t *x,
                              const uint32_t *c, const uint32_t *N,
                              uint32_t L, uint32_t nbits)
{
    uint32_t base[M9_MAX_LIMBS];
    memcpy(base, x, (size_t)L * sizeof(uint32_t));
    memset(out, 0, (size_t)L * sizeof(uint32_t));
    for (uint32_t i = 0; i < nbits; i++) {
        if ((c[i >> 5] >> (i & 31)) & 1u) {
            m9_add_mod(out, base, N, L);
        }
        m9_add_mod(base, base, N, L);
    }
}

static inline void m9_bits_to_limbs(const uint8_t *bits, uint32_t n,
                                    uint32_t *out, uint32_t L)
{
    memset(out, 0, (size_t)L * sizeof(uint32_t));
    for (uint32_t i = 0; i < n; i++) {
        if (bits[i] & 1u) {
            out[i >> 5] |= 1u << (i & 31);
        }
    }
}

static inline void m9_limbs_to_bits(const uint32_t *limbs, uint32_t n,
                                    uint8_t *bits)
{
    for (uint32_t i = 0; i < n; i++) {
        bits[i] = (uint8_t)((limbs[i >> 5] >> (i & 31)) & 1u);
    }
}

#endif
