#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/*
 * Exhaustive check: can ANY 3-dimensional subspace V = span(M1, M2, M3) in F_2^{4x4}
 * satisfy sum_{A in V} det(A + B) = 1 for all B in F_2^{4x4}?
 * Since sum_{A in V} det(A) = 1, V must contain at least one invertible matrix;
 * by GL_4 x GL_4, WLOG M1 = I_4. By Stab(I_4) (similarity + transpose), WLOG M2
 * is one of the 32 canonical orbit representatives. Loop over all 65536 M3.
 */

static uint32_t m3_tab[65536];
static uint8_t  m4_tab[65536];

static uint8_t det2(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint8_t)((a & d) ^ (b & c));
}

static uint8_t det3(uint16_t mat, int r0, int r1, int r2, int c0, int c1, int c2) {
    uint8_t m[3][3];
    int rs[3] = {r0, r1, r2};
    int cs[3] = {c0, c1, c2};
    for (int i = 0; i < 3; i++) {
        uint8_t row = (uint8_t)((mat >> (4 * rs[i])) & 0xF);
        for (int j = 0; j < 3; j++) m[i][j] = (row >> cs[j]) & 1;
    }
    return (uint8_t)(
        (m[0][0] & det2(m[1][1], m[1][2], m[2][1], m[2][2])) ^
        (m[0][1] & det2(m[1][0], m[1][2], m[2][0], m[2][2])) ^
        (m[0][2] & det2(m[1][0], m[1][1], m[2][0], m[2][1]))
    );
}

static uint8_t det4(uint16_t mat) {
    uint8_t r[4];
    for (int i = 0; i < 4; i++) r[i] = (uint8_t)((mat >> (4 * i)) & 0xF);
    for (int col = 0; col < 4; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int i = col; i < 4; i++) if (r[i] & bit) { piv = i; break; }
        if (piv == -1) return 0;
        if (piv != col) { uint8_t tmp = r[col]; r[col] = r[piv]; r[piv] = tmp; }
        for (int i = col + 1; i < 4; i++) if (r[i] & bit) r[i] ^= r[col];
    }
    return 1;
}

static uint16_t mul4(uint16_t A, uint16_t B) {
    uint16_t C = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t rowA = (uint8_t)((A >> (4 * i)) & 0xF);
        uint8_t rowC = 0;
        for (int k = 0; k < 4; k++)
            if ((rowA >> k) & 1) rowC ^= (uint8_t)((B >> (4 * k)) & 0xF);
        C |= (uint16_t)(rowC << (4 * i));
    }
    return C;
}

static uint16_t transpose4(uint16_t A) {
    uint16_t T = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            if ((A >> (4 * i + j)) & 1) T |= (uint16_t)(1u << (4 * j + i));
    return T;
}

int main(void) {
    for (uint32_t x = 0; x < 65536; x++) {
        uint16_t mat = (uint16_t)x;
        uint32_t m3 = 0;
        int idx3 = 0;
        for (int rskip = 0; rskip < 4; rskip++) {
            int rs[3], ri = 0;
            for (int r = 0; r < 4; r++) if (r != rskip) rs[ri++] = r;
            for (int cskip = 0; cskip < 4; cskip++) {
                int cs[3], ci = 0;
                for (int c = 0; c < 4; c++) if (c != cskip) cs[ci++] = c;
                if (det3(mat, rs[0], rs[1], rs[2], cs[0], cs[1], cs[2]))
                    m3 |= (1u << idx3);
                idx3++;
            }
        }
        m3_tab[x] = m3;
        m4_tab[x] = det4(mat);
    }

    uint16_t I4 = 0x8421;
    uint16_t genE[12];
    int ngen = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            if (i != j) genE[ngen++] = I4 ^ (uint16_t)(1u << (4 * i + j));

    static uint8_t vis[65536];
    static uint16_t q[65536];
    uint16_t reps[128];
    int nreps = 0;
    memset(vis, 0, sizeof(vis));
    vis[0] = 1; vis[I4] = 1;
    for (uint32_t x = 1; x < 65536; x++) {
        if (vis[x]) continue;
        reps[nreps++] = (uint16_t)x;
        int h = 0, t = 0;
        vis[x] = 1; q[t++] = (uint16_t)x;
        while (h < t) {
            uint16_t cur = q[h++];
            uint16_t tr = transpose4(cur);
            if (!vis[tr]) { vis[tr] = 1; q[t++] = tr; }
            for (int g = 0; g < ngen; g++) {
                uint16_t nxt = mul4(mul4(genE[g], cur), genE[g]);
                if (!vis[nxt]) { vis[nxt] = 1; q[t++] = nxt; }
            }
        }
    }
    printf("Found %d similarity+transpose orbits of M2.\n", nreps);

    long long m3_zero = 0, both = 0;
    for (int oi = 0; oi < nreps; oi++) {
        uint16_t M2 = reps[oi];
        uint16_t M12 = I4 ^ M2;
        uint32_t base_m3 = m3_tab[I4] ^ m3_tab[M2] ^ m3_tab[M12];
        uint8_t  base_m4 = m4_tab[I4] ^ m4_tab[M2] ^ m4_tab[M12];
        for (uint32_t m3 = 1; m3 < 65536; m3++) {
            uint16_t M3 = (uint16_t)m3;
            if (M3 == I4 || M3 == M2 || M3 == M12) continue;
            uint32_t s3 = base_m3 ^ m3_tab[M3] ^ m3_tab[I4 ^ M3] ^ m3_tab[M2 ^ M3] ^ m3_tab[M12 ^ M3];
            if (s3 == 0) {
                m3_zero++;
                uint8_t s4 = base_m4 ^ m4_tab[M3] ^ m4_tab[I4 ^ M3] ^ m4_tab[M2 ^ M3] ^ m4_tab[M12 ^ M3];
                if (s4 == 1) {
                    both++;
                    printf("COUNTEREXAMPLE: M2=0x%04x M3=0x%04x\n", M2, M3);
                }
            }
        }
    }
    printf("EXHAUSTIVE 3-dim subspace check in F_2^{4x4}:\n");
    printf("  Total (M2_orbit, M3) with all sum(m3)=0: %lld\n", m3_zero);
    printf("  Total with BOTH all sum(m3)=0 AND sum(det)=1: %lld\n", both);
    return 0;
}
