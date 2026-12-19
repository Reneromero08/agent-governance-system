/*
 * MOONSHOT_BRANCH: wall3_m6_s14_mitm
 * CORE_TARGET: Strike A - Exhaustive C99 MITM for Z_7(3+3) on br3=0 at m=6, t=22 (7+7+7+1)
 * BRANCH_STATUS: OPEN
 *
 * Exact algebraic reduction:
 *   For br3=0 (3x3 zero bottom-right block), det_6(A) = det_3(X)*det_3(Y).
 *   All 400 minors with |I_2|+|J_2| = k depend ONLY on (X, Y) via
 *     sum_{A in S} u_{X(A)} (x) u_{Y(A)} = e_19 (x) e_19 in F_2^400.
 *   This is NECESSARY for ALL br3=0 witnesses (arbitrary W) and SUFFICIENT
 *   for W=0 (block anti-diagonal) witnesses.
 *   Combined with our exact double-counting lower bound t >= 20 (since t*(3)=6),
 *   testing t=22 = 7+7+7+1 exhaustively across all 12 canonical Z_7(3+3) actions
 *   resolves Strike A completely.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror strike_a_br3_mitm.c -o strike_a_br3_mitm -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/* 400-bit vector stored in 7 x uint64_t (bits 0..399, bit 399 = det_6) */
typedef struct {
    uint64_t w[7];
} Vec400;

static uint32_t U3[512]; /* 20-bit minor vector for each X in M_3(F_2) */
static uint64_t HASH_ROW[20][20]; /* F_2-linear 64-bit hash weights for each of 400 bits */

static int det_f2_small(int n, const uint8_t m[3][3]) {
    if (n == 0) return 1;
    uint8_t a[3][3];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            a[i][j] = m[i][j];
    int r = 0;
    for (int c = 0; c < n; c++) {
        int piv = -1;
        for (int i = r; i < n; i++) {
            if (a[i][c]) { piv = i; break; }
        }
        if (piv < 0) return 0;
        if (piv != r) {
            for (int j = c; j < n; j++) {
                uint8_t tmp = a[r][j]; a[r][j] = a[piv][j]; a[piv][j] = tmp;
            }
        }
        for (int i = r + 1; i < n; i++) {
            if (a[i][c]) {
                for (int j = c; j < n; j++) a[i][j] ^= a[r][j];
            }
        }
        r++;
    }
    return 1;
}

static void init_u3_and_hash(void) {
    /* Enumerate combinations of size 1, 2, 3 from {0,1,2} */
    static const int C1[3][1] = {{0},{1},{2}};
    static const int C2[3][2] = {{0,1},{0,2},{1,2}};
    static const int C3[1][3] = {{0,1,2}};

    for (int x = 0; x < 512; x++) {
        uint8_t M[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                M[r][c] = (uint8_t)((x >> (3 * r + c)) & 1);
        uint32_t v = 1U; /* bit 0: k=0 */
        int bit = 1;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                if (M[C1[i][0]][C1[j][0]]) v |= (1U << bit);
                bit++;
            }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                uint8_t sub[3][3];
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 2; b++)
                        sub[a][b] = M[C2[i][a]][C2[j][b]];
                if (det_f2_small(2, sub)) v |= (1U << bit);
                bit++;
            }
        {
            uint8_t sub[3][3];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    sub[a][b] = M[C3[0][a]][C3[0][b]];
            if (det_f2_small(3, sub)) v |= (1U << bit);
            bit++;
        }
        U3[x] = v;
    }

    /* SplitMix64 deterministic F_2-linear hash weights; reserve bit 63 for det_6 (bit 399) */
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
            s += 0x9e3779b97f4a7c15ULL;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            if (i == 19 && j == 19) {
                HASH_ROW[i][j] = (1ULL << 63);
            } else {
                HASH_ROW[i][j] = z & ~(1ULL << 63);
            }
        }
    }
}

static void mat3_mul(const uint8_t A[3][3], const uint8_t B[3][3], uint8_t C[3][3]) {
    uint8_t T[3][3] = {{0}};
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
            if (A[i][k])
                for (int j = 0; j < 3; j++)
                    T[i][j] ^= B[k][j];
    memcpy(C, T, sizeof(T));
}

static void build_perm3(const uint8_t Pl[3][3], const uint8_t Pr[3][3], uint16_t perm[512]) {
    for (int x = 0; x < 512; x++) {
        uint8_t X[3][3], T[3][3], Y[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                X[r][c] = (uint8_t)((x >> (3 * r + c)) & 1);
        mat3_mul(Pl, X, T);
        mat3_mul(T, Pr, Y);
        uint16_t y = 0;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                if (Y[r][c]) y |= (uint16_t)(1U << (3 * r + c));
        perm[x] = y;
    }
}

static inline void xor_tensor_400(Vec400 *v, uint32_t ux, uint32_t uy) {
    for (int i = 0; i < 20; i++) {
        if ((ux >> i) & 1U) {
            int base = 20 * i;
            int widx = base >> 6;
            int sh = base & 63;
            v->w[widx] ^= ((uint64_t)uy << sh);
            if (sh > 44) {
                v->w[widx + 1] ^= ((uint64_t)uy >> (64 - sh));
            }
        }
    }
}

static inline uint64_t hash_vec400(const Vec400 *v) {
    uint64_t h = 0;
    for (int i = 0; i < 20; i++) {
        int base = 20 * i;
        int widx = base >> 6;
        int sh = base & 63;
        uint32_t chunk = (uint32_t)((v->w[widx] >> sh) & 0xFFFFFU);
        if (sh > 44) {
            chunk |= (uint32_t)((v->w[widx + 1] << (64 - sh)) & 0xFFFFFU);
        }
        while (chunk) {
            int j = __builtin_ctz(chunk);
            h ^= HASH_ROW[i][j];
            chunk &= chunk - 1;
        }
    }
    return h;
}

typedef struct {
    uint64_t h;
    Vec400 v;
    uint16_t x0, y0; /* canonical representative */
} OrbitRec;

typedef struct {
    uint64_t key; /* 0 means empty; we store key | 1 or use a separate used flag? Use key^1 trick or 64-bit key + idx with idx=-1 empty */
    int32_t idx;  /* index into rhs array, -1 if empty */
} HTEntry;

typedef struct {
    uint64_t h;
    uint32_t orb_idx;
    uint16_t fix_idx;
} RhsEntry;

static int cmp_orbit_by_v(const void *a, const void *b) {
    const OrbitRec *oa = (const OrbitRec *)a;
    const OrbitRec *ob = (const OrbitRec *)b;
    for (int i = 0; i < 7; i++) {
        if (oa->v.w[i] < ob->v.w[i]) return -1;
        if (oa->v.w[i] > ob->v.w[i]) return 1;
    }
    return 0;
}

static int run_action(const char *label, const uint8_t P3p[7][3][3],
                      int a1, int b2, int a2, int b1) {
    clock_t t0 = clock();
    uint16_t px[512], py[512];
    build_perm3(P3p[a1], P3p[b2], px);
    build_perm3(P3p[a2], P3p[b1], py);

    /* Partition all 512*512 = 262144 pairs into fixed points and size-7 orbits */
    uint8_t *seen = (uint8_t *)calloc(262144, 1);
    OrbitRec *orbs = (OrbitRec *)malloc(40000 * sizeof(OrbitRec));
    OrbitRec *fixs = (OrbitRec *)malloc(4096 * sizeof(OrbitRec));
    if (!seen || !orbs || !fixs) { fprintf(stderr, "OOM\n"); exit(1); }

    int n_orb = 0, n_fix = 0;
    for (int x = 0; x < 512; x++) {
        for (int y = 0; y < 512; y++) {
            int id = (x << 9) | y;
            if (seen[id]) continue;
            int cx = x, cy = y, len = 0;
            Vec400 v;
            memset(&v, 0, sizeof(v));
            while (!seen[(cx << 9) | cy]) {
                seen[(cx << 9) | cy] = 1;
                xor_tensor_400(&v, U3[cx], U3[cy]);
                cx = px[cx];
                cy = py[cy];
                len++;
            }
            OrbitRec rec;
            rec.v = v;
            rec.h = hash_vec400(&v);
            rec.x0 = (uint16_t)x;
            rec.y0 = (uint16_t)y;
            if (len == 1) {
                fixs[n_fix++] = rec;
            } else if (len == 7) {
                orbs[n_orb++] = rec;
            } else {
                fprintf(stderr, "Unexpected orbit length %d\n", len);
                exit(1);
            }
        }
    }
    free(seen);

    /* Deduplicate identical 400-bit orbit vectors (keep up to 2 copies? No: in Z_2 sum,
       two distinct orbits with identical v cancel to 0, which reduces t=22 to t=8, impossible by t>=20!
       So all 3 orbits MUST have distinct 400-bit vectors!) */
    qsort(orbs, (size_t)n_orb, sizeof(OrbitRec), cmp_orbit_by_v);
    int u_orb = 0;
    for (int i = 0; i < n_orb; i++) {
        if (u_orb == 0 || memcmp(&orbs[i].v, &orbs[u_orb - 1].v, sizeof(Vec400)) != 0) {
            orbs[u_orb++] = orbs[i];
        }
    }

    /* Target 400-bit vector: bit 399 = 1 -> w[6] = 1ULL << (399 - 384) = 1ULL << 15 */
    Vec400 target_v;
    memset(&target_v, 0, sizeof(target_v));
    target_v.w[6] = (1ULL << 15);
    uint64_t target_h = hash_vec400(&target_v);

    /* Build RHS table: all (o3, f) -> h(o3) ^ h(f) ^ target_h */
    size_t n_rhs = (size_t)u_orb * (size_t)n_fix;
    RhsEntry *rhs = (RhsEntry *)malloc(n_rhs * sizeof(RhsEntry));
    size_t ht_size = 1;
    while (ht_size < n_rhs * 2 + 16) ht_size <<= 1;
    HTEntry *ht = (HTEntry *)malloc(ht_size * sizeof(HTEntry));
    if (!rhs || !ht) { fprintf(stderr, "OOM ht\n"); exit(1); }
    for (size_t i = 0; i < ht_size; i++) ht[i].idx = -1;

    size_t mask = ht_size - 1;
    size_t rpos = 0;
    for (int f = 0; f < n_fix; f++) {
        uint64_t fh = fixs[f].h ^ target_h;
        for (int o = 0; o < u_orb; o++) {
            uint64_t kh = orbs[o].h ^ fh;
            rhs[rpos].h = kh;
            rhs[rpos].orb_idx = (uint32_t)o;
            rhs[rpos].fix_idx = (uint16_t)f;
            size_t slot = (size_t)(kh ^ (kh >> 33)) & mask;
            while (ht[slot].idx != -1) slot = (slot + 1) & mask;
            ht[slot].key = kh;
            ht[slot].idx = (int32_t)rpos;
            rpos++;
        }
    }

    /* Stream all pairs (o1, o2) with 0 <= o1 < o2 < u_orb */
    int found = 0;
    uint64_t pairs_checked = 0;
    for (int i = 0; i < u_orb; i++) {
        uint64_t hi = orbs[i].h;
        for (int j = i + 1; j < u_orb; j++) {
            uint64_t need = hi ^ orbs[j].h;
            pairs_checked++;
            size_t slot = (size_t)(need ^ (need >> 33)) & mask;
            while (ht[slot].idx != -1) {
                if (ht[slot].key == need) {
                    RhsEntry re = rhs[ht[slot].idx];
                    int k = (int)re.orb_idx;
                    int f = (int)re.fix_idx;
                    if (k != i && k != j) {
                        /* Exact 400-bit verification */
                        int ok = 1;
                        for (int w = 0; w < 7; w++) {
                            if ((orbs[i].v.w[w] ^ orbs[j].v.w[w] ^ orbs[k].v.w[w] ^ fixs[f].v.w[w]) != target_v.w[w]) {
                                ok = 0;
                                break;
                            }
                        }
                        if (ok) {
                            found++;
                            printf("  [HIT!!!] %s: O1=(0x%03x,0x%03x) O2=(0x%03x,0x%03x) O3=(0x%03x,0x%03x) F=(0x%03x,0x%03x)\n",
                                   label, orbs[i].x0, orbs[i].y0, orbs[j].x0, orbs[j].y0,
                                   orbs[k].x0, orbs[k].y0, fixs[f].x0, fixs[f].y0);
                        }
                    }
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t total_sets = (uint64_t)n_orb * (uint64_t)(n_orb - 1) / 2ULL * (uint64_t)(n_orb - 2) / 3ULL * (uint64_t)n_fix;
    printf("[Strike A] %-24s | n_orb=%5d (uniq=%5d) n_fix=%2d | pairs=%9llu | sets=%14llu | hits=%d | %.2fs\n",
           label, n_orb, u_orb, n_fix, (unsigned long long)pairs_checked,
           (unsigned long long)total_sets, found, elapsed);
    fflush(stdout);

    free(ht);
    free(rhs);
    free(orbs);
    free(fixs);
    return found;
}

int main(void) {
    init_u3_and_hash();

    uint8_t P3[3][3] = {{0,0,1},{1,0,1},{0,1,0}};
    uint8_t P3p[7][3][3];
    memset(P3p, 0, sizeof(P3p));
    P3p[0][0][0] = P3p[0][1][1] = P3p[0][2][2] = 1;
    for (int e = 1; e < 7; e++) mat3_mul(P3p[e - 1], P3, P3p[e]);

    printf("=== Strike A: Exhaustive Z_7(3+3) br3=0 MITM at t=22 (7+7+7+1) ===\n");
    printf("Testing all 12 canonical nontrivial (X,Y) Z_7-action classes...\n");

    struct { const char *name; int a1, b2, a2, b1; } cases[12] = {
        {"(1,0)-(1,0) left-left",   1, 0, 1, 0},
        {"(1,0)-(3,0) left-left*",  1, 0, 3, 0},
        {"(1,0)-(1,1) left-same",   1, 0, 1, 1},
        {"(1,0)-(3,3) left-same*",  1, 0, 3, 3},
        {"(1,0)-(1,6) left-conj",   1, 0, 1, 6},
        {"(1,0)-(3,4) left-conj*",  1, 0, 3, 4},
        {"(1,1)-(1,1) same-same",   1, 1, 1, 1},
        {"(1,1)-(3,3) same-same*",  1, 1, 3, 3},
        {"(1,1)-(1,6) same-conj",   1, 1, 1, 6},
        {"(1,1)-(3,4) same-conj*",  1, 1, 3, 4},
        {"(1,6)-(1,6) conj-conj",   1, 6, 1, 6},
        {"(1,6)-(3,4) conj-conj*",  1, 6, 3, 4},
    };

    int total_hits = 0;
    for (int c = 0; c < 12; c++) {
        total_hits += run_action(cases[c].name, P3p,
                                 cases[c].a1, cases[c].b2, cases[c].a2, cases[c].b1);
    }
    printf("=== Strike A Complete: total_hits = %d ===\n", total_hits);
    return 0;
}
