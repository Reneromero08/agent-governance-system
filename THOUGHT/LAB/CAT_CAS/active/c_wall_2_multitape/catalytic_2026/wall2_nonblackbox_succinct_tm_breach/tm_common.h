#ifndef TM_COMMON_H
#define TM_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define TM_TAPE_LEN 4096
#define TM_NUM_MACHINES 4

typedef enum {
    TM_BINARY_COUNTER = 0,
    TM_BITONIC_SORT = 1,
    TM_UNIVERSAL_INTERP = 2,
    TM_ADVERSARIAL_FEISTEL = 3
} TmKind;

typedef struct {
    TmKind kind;
    uint32_t q;
    int32_t pos0;
    int32_t pos1;
    uint8_t tape0[TM_TAPE_LEN];
    uint8_t tape1[TM_TAPE_LEN];
} TmState;

static inline const char *tm_kind_name(TmKind k) {
    switch (k) {
        case TM_BINARY_COUNTER: return "binary_counter_arith";
        case TM_BITONIC_SORT: return "bitonic_merge_sort";
        case TM_UNIVERSAL_INTERP: return "universal_tm_interpreter";
        case TM_ADVERSARIAL_FEISTEL: return "adversarial_feistel_expander_tm";
        default: return "unknown";
    }
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* GF(2^8) multiplication modulo x^8 + x^4 + x^3 + x + 1 (0x11B) */
static inline uint8_t gf256_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1u) {
            p ^= a;
        }
        uint8_t hi = (uint8_t)(a & 0x80u);
        a = (uint8_t)(a << 1);
        if (hi) {
            a ^= 0x1bu;
        }
        b = (uint8_t)(b >> 1);
    }
    return p;
}

/* GF(2^8) multiplicative inverse (0 -> 0), algebraic degree 7 over GF(2) */
static inline uint8_t gf256_inv(uint8_t x) {
    if (x == 0) {
        return 0;
    }
    uint8_t r = 1;
    uint8_t base = x;
    uint8_t exp = 254;
    while (exp > 0) {
        if (exp & 1u) {
            r = gf256_mul(r, base);
        }
        base = gf256_mul(base, base);
        exp = (uint8_t)(exp >> 1);
    }
    return r;
}

static uint8_t g_aes_sbox[256];
static int g_aes_sbox_init = 0;

static inline void tm_ensure_sbox(void) {
    if (g_aes_sbox_init) {
        return;
    }
    for (int i = 0; i < 256; i++) {
        uint8_t s = gf256_inv((uint8_t)i);
        uint8_t y = s ^ (uint8_t)((s << 1) | (s >> 7))
                      ^ (uint8_t)((s << 2) | (s >> 6))
                      ^ (uint8_t)((s << 3) | (s >> 5))
                      ^ (uint8_t)((s << 4) | (s >> 4))
                      ^ 0x63u;
        g_aes_sbox[i] = y;
    }
    g_aes_sbox_init = 1;
}

static inline void tm_init(TmState *st, TmKind kind) {
    tm_ensure_sbox();
    memset(st, 0, sizeof(*st));
    st->kind = kind;
    st->q = 0;
    st->pos0 = 0;
    st->pos1 = 0;

    if (kind == TM_BINARY_COUNTER) {
        /* Tape 0: binary counter LSB at 0; Tape 1: running parity accumulator */
        st->q = 0;
        st->pos0 = 0;
        st->pos1 = 0;
    } else if (kind == TM_BITONIC_SORT) {
        /* Tape 0[0..63]: unsorted 64-byte array; Tape 1[0..5]: sort control */
        uint64_t rng = 0x13579bdf2468ace0ULL;
        for (int i = 0; i < 64; i++) {
            st->tape0[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
        }
        /* tape1[0]=k (starts 2), tape1[1]=j (starts 1), tape1[2]=i (starts 0),
           tape1[3]=val_a, tape1[4]=val_b, tape1[5]=dir */
        st->tape1[0] = 2;
        st->tape1[1] = 1;
        st->tape1[2] = 0;
        st->tape1[3] = 0;
        st->tape1[4] = 0;
        st->tape1[5] = 0;
        st->q = 0;
        st->pos0 = 0;
        st->pos1 = 0;
    } else if (kind == TM_UNIVERSAL_INTERP) {
        /* Tape 0[0..31]: 16-instruction bytecode program (2 bytes each)
           Tape 0[32..63]: 32-byte data memory
           Tape 1[0..7]: CPU registers (PC, ACC, REG, PTR, OP, ARG, CYC_L, CYC_H) */
        const uint8_t prog[32] = {
            0x08, 0x00, /* 0: LOAD_IND() */
            0x02, 0x13, /* 1: ADD_IMM(0x13) */
            0x03, 0x00, /* 2: XOR_REG() */
            0x04, 0x03, /* 3: ROTL(3) */
            0x09, 0x00, /* 4: STORE_IND() */
            0x06, 0x00, /* 5: SWAP_REG() */
            0x07, 0x00, /* 6: INC_PTR() */
            0x01, 0x05, /* 7: LOAD_MEM(5) */
            0x02, 0x07, /* 8: ADD_IMM(7) */
            0x03, 0x00, /* 9: XOR_REG() */
            0x05, 0x05, /* 10: STORE_MEM(5) */
            0x08, 0x00, /* 11: LOAD_IND() */
            0x04, 0x05, /* 12: ROTL(5) */
            0x09, 0x00, /* 13: STORE_IND() */
            0x07, 0x00, /* 14: INC_PTR() */
            0x0A, 0x00  /* 15: JMP(0) */
        };
        memcpy(st->tape0, prog, 32);
        uint64_t rng = 0xfeedfacecafebeefULL;
        for (int i = 0; i < 32; i++) {
            st->tape0[32 + i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
        }
        st->tape1[0] = 0;    /* PC */
        st->tape1[1] = 0x5Au;/* ACC */
        st->tape1[2] = 0xA5u;/* REG */
        st->tape1[3] = 0;    /* PTR */
        st->q = 0;
        st->pos0 = 0;
        st->pos1 = 0;
    } else if (kind == TM_ADVERSARIAL_FEISTEL) {
        uint64_t rng = 0x20261218deadbeefULL;
        for (int i = 0; i < TM_TAPE_LEN; i++) {
            st->tape0[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
            st->tape1[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
        }
        st->pos0 = TM_TAPE_LEN / 2;
        st->pos1 = TM_TAPE_LEN / 2;
        st->q = 0x05u; /* encodes (dir0, dir1, run_len) */
    }
}

static inline int32_t tm_step_dir(int32_t cur, int32_t target) {
    if (cur < target) return 1;
    if (cur > target) return -1;
    return 0;
}

/* Single deterministic 2-tape TM step with |d0| <= 1, |d1| <= 1 */
static inline void tm_step(TmState *st) {
    if (st->kind == TM_BINARY_COUNTER) {
        if (st->q == 0) {
            uint8_t b = st->tape0[st->pos0] & 1u;
            st->tape1[st->pos1] ^= 1u;
            if (b == 1u) {
                st->tape0[st->pos0] = 0u;
                if (st->pos0 + 1 < TM_TAPE_LEN) {
                    st->pos0 += 1;
                    st->pos1 += 1;
                }
            } else {
                st->tape0[st->pos0] = 1u;
                if (st->pos0 > 0) {
                    st->pos0 -= 1;
                    st->pos1 -= 1;
                    st->q = 1;
                }
            }
        } else {
            if (st->pos0 > 0) {
                st->pos0 -= 1;
                st->pos1 -= 1;
            }
            if (st->pos0 == 0) {
                st->q = 0;
            }
        }
        return;
    }

    if (st->kind == TM_BITONIC_SORT) {
        int32_t k = (int32_t)st->tape1[0];
        int32_t j = (int32_t)st->tape1[1];
        int32_t i = (int32_t)st->tape1[2];
        int32_t partner = i ^ j;
        uint8_t dir = st->tape1[5] & 1u;

        if (st->q == 0) {
            int32_t d0 = tm_step_dir(st->pos0, i);
            int32_t d1 = tm_step_dir(st->pos1, 3);
            st->pos0 += d0;
            st->pos1 += d1;
            if (st->pos0 == i && st->pos1 == 3) {
                st->tape1[3] = st->tape0[st->pos0];
                st->q = 1;
            }
        } else if (st->q == 1) {
            int32_t d0 = tm_step_dir(st->pos0, partner);
            int32_t d1 = tm_step_dir(st->pos1, 4);
            st->pos0 += d0;
            st->pos1 += d1;
            if (st->pos0 == partner && st->pos1 == 4) {
                uint8_t va = st->tape1[3];
                uint8_t vb = st->tape0[st->pos0];
                int ascending = (((i & k) == 0) ? 1 : 0) ^ (int)dir;
                int do_swap = ascending ? (va > vb) : (va < vb);
                if (do_swap) {
                    st->tape0[st->pos0] = va;
                    st->tape1[4] = vb;
                    st->q = 2;
                } else {
                    st->q = 3;
                }
            }
        } else if (st->q == 2) {
            int32_t d0 = tm_step_dir(st->pos0, i);
            int32_t d1 = tm_step_dir(st->pos1, 4);
            st->pos0 += d0;
            st->pos1 += d1;
            if (st->pos0 == i && st->pos1 == 4) {
                st->tape0[st->pos0] = st->tape1[4];
                st->q = 3;
            }
        } else {
            /* Advance (i, j, k) to next valid pair with i < (i ^ j) */
            int32_t d1 = tm_step_dir(st->pos1, 2);
            st->pos1 += d1;
            if (st->pos1 == 2) {
                do {
                    i += 1;
                    if (i >= 64) {
                        i = 0;
                        j >>= 1;
                        if (j == 0) {
                            k <<= 1;
                            if (k > 64) {
                                k = 2;
                                st->tape1[5] ^= 1u;
                            }
                            j = k >> 1;
                        }
                    }
                } while (i > (i ^ j));
                st->tape1[0] = (uint8_t)k;
                st->tape1[1] = (uint8_t)j;
                st->tape1[2] = (uint8_t)i;
                st->q = 0;
            }
        }
        return;
    }

    if (st->kind == TM_UNIVERSAL_INTERP) {
        uint8_t pc = st->tape1[0] & 15u;
        if (st->q == 0) {
            /* Fetch opcode at tape0[2*pc] into tape1[4] */
            int32_t target0 = (int32_t)(pc * 2u);
            int32_t d0 = tm_step_dir(st->pos0, target0);
            int32_t d1 = tm_step_dir(st->pos1, 4);
            st->pos0 += d0;
            st->pos1 += d1;
            if (st->pos0 == target0 && st->pos1 == 4) {
                st->tape1[4] = st->tape0[st->pos0];
                st->q = 1;
            }
        } else if (st->q == 1) {
            /* Fetch operand at tape0[2*pc+1] into tape1[5] */
            int32_t target0 = (int32_t)(pc * 2u + 1u);
            int32_t d0 = tm_step_dir(st->pos0, target0);
            int32_t d1 = tm_step_dir(st->pos1, 5);
            st->pos0 += d0;
            st->pos1 += d1;
            if (st->pos0 == target0 && st->pos1 == 5) {
                st->tape1[5] = st->tape0[st->pos0];
                st->tape1[0] = (uint8_t)((pc + 1u) & 15u);
                st->q = 2;
            }
        } else if (st->q == 2) {
            /* Seek data address if memory op */
            uint8_t op = st->tape1[4];
            uint8_t arg = st->tape1[5];
            int32_t target0 = st->pos0;
            if (op == 0x01u || op == 0x05u) {
                target0 = 32 + (int32_t)(arg & 31u);
            } else if (op == 0x08u || op == 0x09u) {
                target0 = 32 + (int32_t)(st->tape1[3] & 31u);
            }
            int32_t d0 = tm_step_dir(st->pos0, target0);
            int32_t d1 = tm_step_dir(st->pos1, 1);
            st->pos0 += d0;
            st->pos1 += d1;
            if (st->pos0 == target0 && st->pos1 == 1) {
                st->q = 3;
            }
        } else {
            /* Execute instruction */
            uint8_t op = st->tape1[4];
            uint8_t arg = st->tape1[5];
            uint8_t acc = st->tape1[1];
            uint8_t reg = st->tape1[2];
            if (op == 0x01u || op == 0x08u) {
                st->tape1[1] = st->tape0[st->pos0];
            } else if (op == 0x02u) {
                st->tape1[1] = (uint8_t)(acc + arg);
            } else if (op == 0x03u) {
                st->tape1[1] = (uint8_t)(acc ^ reg);
            } else if (op == 0x04u) {
                uint8_t r = arg & 7u;
                st->tape1[1] = (uint8_t)((acc << r) | (acc >> (8u - r)));
            } else if (op == 0x05u || op == 0x09u) {
                st->tape0[st->pos0] = acc;
            } else if (op == 0x06u) {
                st->tape1[1] = reg;
                st->tape1[2] = acc;
            } else if (op == 0x07u) {
                st->tape1[3] = (uint8_t)((st->tape1[3] + 1u) & 31u);
            } else if (op == 0x0Au) {
                st->tape1[0] = arg & 15u;
            }
            uint16_t cyc = (uint16_t)((uint16_t)st->tape1[6] | ((uint16_t)st->tape1[7] << 8));
            cyc = (uint16_t)(cyc + 1u);
            st->tape1[6] = (uint8_t)(cyc & 0xFFu);
            st->tape1[7] = (uint8_t)((cyc >> 8) & 0xFFu);
            st->q = 0;
        }
        return;
    }

    if (st->kind == TM_ADVERSARIAL_FEISTEL) {
        uint8_t s0 = st->tape0[st->pos0];
        uint8_t s1 = st->tape1[st->pos1];
        uint8_t rot1 = (uint8_t)((s1 << 3) | (s1 >> 5));
        uint8_t mix0 = g_aes_sbox[(uint8_t)(s0 ^ rot1 ^ (uint8_t)(st->q & 0xFFu))];
        uint8_t rot0 = (uint8_t)((mix0 << 5) | (mix0 >> 3));
        uint8_t mix1 = g_aes_sbox[(uint8_t)(s1 ^ rot0 ^ (uint8_t)((st->q * 37u) & 0xFFu))];

        st->tape0[st->pos0] = mix0;
        st->tape1[st->pos1] = mix1;

        uint32_t run = st->q & 0x0Fu;
        uint32_t d0_bit = (st->q >> 4) & 1u;
        uint32_t d1_bit = (st->q >> 5) & 1u;

        if (run == 0) {
            uint8_t h = (uint8_t)(mix0 ^ (uint8_t)((mix1 << 1) | (mix1 >> 7)));
            d0_bit = h & 1u;
            d1_bit = (h >> 1) & 1u;
            run = 4u + ((h >> 2) & 0x0Bu); /* run length 4..15 for wide expansion */
        } else {
            run -= 1u;
        }

        int32_t d0 = d0_bit ? 1 : -1;
        int32_t d1 = d1_bit ? 1 : -1;
        if (st->pos0 + d0 < 0 || st->pos0 + d0 >= TM_TAPE_LEN) {
            d0 = -d0;
            d0_bit ^= 1u;
        }
        if (st->pos1 + d1 < 0 || st->pos1 + d1 >= TM_TAPE_LEN) {
            d1 = -d1;
            d1_bit ^= 1u;
        }
        st->pos0 += d0;
        st->pos1 += d1;
        st->q = (d1_bit << 5) | (d0_bit << 4) | (run & 0x0Fu);
    }
}

static inline int tm_states_equal(const TmState *a, const TmState *b) {
    if (a->kind != b->kind || a->q != b->q || a->pos0 != b->pos0 || a->pos1 != b->pos1) {
        return 0;
    }
    if (memcmp(a->tape0, b->tape0, TM_TAPE_LEN) != 0) {
        return 0;
    }
    if (memcmp(a->tape1, b->tape1, TM_TAPE_LEN) != 0) {
        return 0;
    }
    return 1;
}

#endif /* TM_COMMON_H */
