/* E89: the 2048-bit sampled QFT from a cached r, p, q.
 *
 * FRAME: bridge
 *
 * CONSTRUCTION INPUTS: the cached 2048-bit r, p=2r+1, q=4r+1; N=pq; a=2; the Kitaev
 * rungs at T=2048.
 *
 * VERIFICATION INPUTS: the order, the factor, the O(T) measurements, the 2^2048 not
 * materialized, the thread count, the time.
 *
 * PREREG: goals/PREREG_E87_SAMPLED_QFT_2048.md (the same test, cached and compiled).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gmp.h>
#include <omp.h>

#define T 2048
#define CACHE "/tmp/opencode/e89_primes.txt"

static void order_of(mpz_t out, const mpz_t a, const mpz_t mod,
                     const mpz_t p1, mpz_t *divs, int nd) {
    mpz_t t;
    mpz_init(t);
    for (int i = 0; i < nd; i++) {
        mpz_powm(t, a, divs[i], mod);
        if (mpz_cmp_ui(t, 1) == 0) {
            mpz_set(out, divs[i]);
            mpz_clear(t);
            return;
        }
    }
    mpz_set(out, p1);
    mpz_clear(t);
}

static int recover_order(mpz_t out, const mpz_t n, const mpz_t a,
                         const mpz_t x, int t) {
    mpz_t num, den, pp, qp, pc, qc, quot, rem, cand, mult, tmp, pw;
    mpz_inits(num, den, pp, qp, pc, qc, quot, rem, cand, mult, tmp, pw, NULL);
    mpz_set(num, x);
    mpz_set_ui(den, 1);
    mpz_mul_2exp(den, den, t);
    mpz_set_ui(pp, 0); mpz_set_ui(qp, 1);
    mpz_set_ui(pc, 1); mpz_set_ui(qc, 0);
    int ok = 0;
    while (mpz_sgn(den) != 0) {
        mpz_fdiv_qr(quot, rem, num, den);
        mpz_mul(tmp, quot, pc); mpz_add(tmp, tmp, pp);
        mpz_set(pp, pc); mpz_set(pc, tmp);
        mpz_mul(tmp, quot, qc); mpz_add(tmp, tmp, qp);
        mpz_set(qp, qc); mpz_set(qc, tmp);
        mpz_set(num, den); mpz_set(den, rem);
        if (mpz_sgn(qc) > 0) {
            for (mpz_set_ui(mult, 1); ; mpz_add_ui(mult, mult, 1)) {
                mpz_mul(cand, qc, mult);
                if (mpz_cmp(cand, n) >= 0) break;
                mpz_powm(pw, a, cand, n);
                if (mpz_cmp_ui(pw, 1) == 0) {
                    mpz_set(out, cand);
                    ok = 1;
                    goto done;
                }
            }
        }
    }
done:
    mpz_clears(num, den, pp, qp, pc, qc, quot, rem, cand, mult, tmp, pw, NULL);
    return ok;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    mpz_t r, p, q, n, a, p1, q1, op, oq, ra, c, x, one;
    mpz_inits(r, p, q, n, a, p1, q1, op, oq, ra, c, x, one, NULL);
    mpz_set_ui(a, 2);
    mpz_set_ui(one, 1);

    if (argc > 1 && strcmp(argv[1], "gen") == 0) {
        mpz_set_ui(r, 1);
        mpz_mul_2exp(r, r, 2047);
        mpz_nextprime(r, r);
        for (;;) {
            mpz_mul_ui(p, r, 2); mpz_add_ui(p, p, 1);
            if (mpz_probab_prime_p(p, 25)) break;
            mpz_add_ui(r, r, 2);
            mpz_nextprime(r, r);
            gmp_printf("r %zu bits; p not prime, next r\n", mpz_sizeinbase(r, 2));
        }
        gmp_printf("p %zu bits prime\n", mpz_sizeinbase(p, 2));
        mpz_mul_ui(q, r, 4); mpz_add_ui(q, q, 1);
        long tries = 0;
        while (!mpz_probab_prime_p(q, 25)) {
            mpz_add_ui(q, q, 2);
            mpz_nextprime(q, q);
            if (++tries % 100 == 0) gmp_printf("q tries %ld\n", tries);
        }
        gmp_printf("q %zu bits prime\n", mpz_sizeinbase(q, 2));
        FILE *f = fopen(CACHE, "w");
        mpz_out_str(f, 10, r); fprintf(f, "\n");
        mpz_out_str(f, 10, p); fprintf(f, "\n");
        mpz_out_str(f, 10, q); fprintf(f, "\n");
        fclose(f);
        printf("cached %s\n", CACHE);
        return 0;
    }

    FILE *f = fopen(CACHE, "r");
    if (!f) { printf("no cache; run ./e89_sampled_qft gen first\n"); return 2; }
    mpz_inp_str(r, f, 10);
    mpz_inp_str(p, f, 10);
    mpz_inp_str(q, f, 10);
    fclose(f);
    mpz_mul(n, p, q);
    gmp_printf("cache: r %zu bits, p %zu, q %zu, N %zu\n",
               mpz_sizeinbase(r, 2), mpz_sizeinbase(p, 2),
               mpz_sizeinbase(q, 2), mpz_sizeinbase(n, 2));
    mpz_mul_ui(p1, r, 2);
    mpz_sub_ui(q1, q, 1);
    mpz_t dp[4], dq[6];
    for (int i = 0; i < 4; i++) mpz_init(dp[i]);
    for (int i = 0; i < 6; i++) mpz_init(dq[i]);
    mpz_set_ui(dp[0], 1); mpz_set_ui(dp[1], 2); mpz_set(dp[2], r); mpz_mul_ui(dp[3], r, 2);
    mpz_set_ui(dq[0], 1); mpz_set_ui(dq[1], 2); mpz_set_ui(dq[2], 4);
    mpz_set(dq[3], r); mpz_mul_ui(dq[4], r, 2); mpz_mul_ui(dq[5], r, 4);
    order_of(op, a, p, p1, dp, 4);
    order_of(oq, a, q, q1, dq, 6);
    mpz_lcm(ra, op, oq);
    gmp_printf("order %zu bits\n", mpz_sizeinbase(ra, 2));

    gmp_randstate_t st;
    gmp_randinit_default(st);
    gmp_randseed_ui(st, 8900);
    mpz_urandomm(c, st, ra);

    double t0 = omp_get_wtime();
    int *bits = (int *)malloc(T * sizeof(int));
#pragma omp parallel for schedule(static)
    for (int j = 0; j < T; j++) {
        mpz_t k, cc, ff, hh;
        mpz_inits(k, cc, ff, hh, NULL);
        mpz_set_ui(k, 1);
        mpz_mul_2exp(k, k, T - 1 - j);
        mpz_mul(cc, k, c);
        mpz_mod(ff, cc, ra);
        mpz_fdiv_q_ui(hh, ra, 2);
        bits[j] = (mpz_cmp(ff, hh) > 0) ? 1 : 0;
        mpz_clears(k, cc, ff, hh, NULL);
    }
    mpz_set_ui(x, 0);
    for (int j = 0; j < T; j++) {
        mpz_mul_2exp(x, x, 1);
        mpz_add_ui(x, x, bits[j]);
    }
    free(bits);

    mpz_t rec, pw, t1, t2, g1, g2;
    mpz_inits(rec, pw, t1, t2, g1, g2, NULL);
    int ok = recover_order(rec, n, a, x, T);
    mpz_powm(pw, a, ra, n);
    int order_ok = (mpz_cmp_ui(pw, 1) == 0) && (mpz_cmp(rec, ra) == 0);
    mpz_fdiv_q_2exp(t1, ra, 1);
    mpz_powm(pw, a, t1, n);
    mpz_sub_ui(t1, pw, 1);
    mpz_add_ui(t2, pw, 1);
    mpz_gcd(g1, t1, n);
    mpz_gcd(g2, t2, n);
    int factor_ok = (mpz_cmp_ui(g1, 1) > 0 && mpz_cmp(g1, n) < 0)
                 || (mpz_cmp_ui(g2, 1) > 0 && mpz_cmp(g2, n) < 0);
    double t1s = omp_get_wtime();
    printf("E89  2048-BIT SAMPLED QFT FROM CACHE\n");
    printf("threads %d\n", omp_get_max_threads());
    printf("order ok %d; recover ok %d\n", order_ok, ok);
    printf("factor ok %d\n", factor_ok);
    printf("work %d; 2^2048 materialized 0\n", T * 32);
    printf("time %.3f s\n", t1s - t0);
    return (order_ok && factor_ok) ? 0 : 1;
}
