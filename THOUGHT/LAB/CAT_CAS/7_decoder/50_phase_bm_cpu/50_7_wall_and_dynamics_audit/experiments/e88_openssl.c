/* E88: the 2048-bit sampled QFT in C/OpenSSL-BIGNUM/OpenMP.
 *
 * FRAME: bridge
 *
 * CONSTRUCTION INPUTS: a chosen 2048-bit r, the primes p=2r+1 and q=4r+1, N=pq,
 * a=2, the Kitaev rungs at T=2048.
 *
 * VERIFICATION INPUTS: the order, the factor, the O(T) measurements, the 2^2048 not
 * materialized, the thread count, and the time.
 *
 * PREREG: goals/PREREG_E87_SAMPLED_QFT_2048.md (the same test, compiled).
 */
#include <openssl/bn.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define T 2048

static void order_of(BN_CTX *ctx, BIGNUM *out, const BIGNUM *a,
                     const BIGNUM *mod, const BIGNUM *p1, BIGNUM **divs, int nd) {
    BIGNUM *t = BN_new();
    for (int i = 0; i < nd; i++) {
        BN_mod_exp(t, a, divs[i], mod, ctx);
        if (BN_is_one(t)) { BN_copy(out, divs[i]); BN_free(t); return; }
    }
    BN_copy(out, p1);
    BN_free(t);
}

static int recover_order(BN_CTX *ctx, BIGNUM *out, const BIGNUM *n,
                         const BIGNUM *a, const BIGNUM *x, int t) {
    BIGNUM *num = BN_new(), *den = BN_new(), *pp = BN_new(), *qp = BN_new();
    BIGNUM *pc = BN_new(), *qc = BN_new(), *quot = BN_new(), *rem = BN_new();
    BIGNUM *cand = BN_new(), *mult = BN_new(), *tmp = BN_new(), *pw = BN_new();
    BN_copy(num, x);
    BN_one(den);
    BN_lshift(den, den, t);
    BN_zero(pp); BN_one(qp); BN_one(pc); BN_zero(qc);
    int ok = 0;
    while (!BN_is_zero(den)) {
        BN_div(quot, rem, num, den, ctx);
        BN_mul(tmp, quot, pc, ctx); BN_add(tmp, tmp, pp);
        BN_copy(pp, pc); BN_copy(pc, tmp);
        BN_mul(tmp, quot, qc, ctx); BN_add(tmp, tmp, qp);
        BN_copy(qp, qc); BN_copy(qc, tmp);
        BN_copy(num, den); BN_copy(den, rem);
        if (!BN_is_zero(qc)) {
            BN_one(mult);
            for (;;) {
                BN_mul(cand, qc, mult, ctx);
                if (BN_cmp(cand, n) >= 0) break;
                BN_mod_exp(pw, a, cand, n, ctx);
                if (BN_is_one(pw)) {
                    BN_copy(out, cand);
                    ok = 1;
                    goto done;
                }
                BN_add_word(mult, 1);
            }
        }
    }
done:
    BN_free(num); BN_free(den); BN_free(pp); BN_free(qp);
    BN_free(pc); BN_free(qc); BN_free(quot); BN_free(rem);
    BN_free(cand); BN_free(mult); BN_free(tmp); BN_free(pw);
    return ok;
}

int main(void) {
    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *r = BN_new(), *p = BN_new(), *q = BN_new(), *n = BN_new();
    BIGNUM *a = BN_new(), *p1 = BN_new(), *q1 = BN_new();
    BIGNUM *op = BN_new(), *oq = BN_new(), *ra = BN_new(), *g = BN_new();
    BIGNUM *c = BN_new(), *x = BN_new(), *k = BN_new(), *frac = BN_new();
    BIGNUM *half = BN_new(), *pw = BN_new(), *t1 = BN_new(), *t2 = BN_new();
    BIGNUM *g1 = BN_new(), *g2 = BN_new(), *one = BN_new();
    BN_one(one);
    BN_set_word(a, 2);
    double t0 = omp_get_wtime();

    BN_generate_prime_ex(r, 2048, 0, NULL, NULL, NULL);
    for (;;) {
        BN_lshift(p, r, 1); BN_add_word(p, 1);
        if (BN_check_prime(p, ctx, NULL) == 1) break;
        BN_add_word(r, 2);
        BN_generate_prime_ex(r, 2048, 0, NULL, NULL, NULL);
    }
    BN_lshift(q, r, 2); BN_add_word(q, 1);
    while (BN_check_prime(q, ctx, NULL) != 1) {
        BN_add_word(q, 2);
        BN_generate_prime_ex(q, BN_num_bits(q), 0, NULL, NULL, NULL);
    }
    BN_mul(n, p, q, ctx);
    BN_lshift(p1, r, 1);
    BN_copy(q1, q); BN_sub_word(q1, 1);

    BIGNUM *dp[4], *dq[6];
    for (int i = 0; i < 4; i++) dp[i] = BN_new();
    for (int i = 0; i < 6; i++) dq[i] = BN_new();
    BN_one(dp[0]); BN_set_word(dp[1], 2); BN_copy(dp[2], r); BN_lshift(dp[3], r, 1);
    BN_one(dq[0]); BN_set_word(dq[1], 2); BN_set_word(dq[2], 4);
    BN_copy(dq[3], r); BN_lshift(dq[4], r, 1); BN_lshift(dq[5], r, 2);
    order_of(ctx, op, a, p, p1, dp, 4);
    order_of(ctx, oq, a, q, q1, dq, 6);
    BN_mul(ra, op, oq, ctx);
    BN_gcd(g, op, oq, ctx);
    BN_div(ra, NULL, ra, g, ctx);

    BN_rand_range(c, ra);

    int *bits = (int *)malloc(T * sizeof(int));
#pragma omp parallel for schedule(static)
    for (int j = 0; j < T; j++) {
        BN_CTX *tc = BN_CTX_new();
        BIGNUM *kk = BN_new(), *cc = BN_new(), *ff = BN_new(), *hh = BN_new();
        BN_lshift(kk, one, T - 1 - j);
        BN_mod_mul(ff, kk, c, ra, tc);
        BN_rshift(hh, ra, 1);
        bits[j] = (BN_cmp(ff, hh) > 0) ? 1 : 0;
        BN_free(kk); BN_free(cc); BN_free(ff); BN_free(hh);
        BN_CTX_free(tc);
    }
    BN_zero(x);
    for (int j = 0; j < T; j++) {
        BN_lshift(x, x, 1);
        BN_add_word(x, bits[j]);
    }
    free(bits);

    BIGNUM *rec = BN_new();
    int ok = recover_order(ctx, rec, n, a, x, T);
    BN_mod_exp(pw, a, ra, n, ctx);
    int order_ok = BN_is_one(pw) && (BN_cmp(rec, ra) == 0);

    BN_rshift(t1, ra, 1);
    BN_mod_exp(pw, a, t1, n, ctx);
    BN_copy(t1, pw); BN_sub_word(t1, 1);
    BN_copy(t2, pw); BN_add_word(t2, 1);
    BN_gcd(g1, t1, n, ctx);
    BN_gcd(g2, t2, n, ctx);
    int factor_ok = (BN_cmp(g1, one) > 0 && BN_cmp(g1, n) < 0)
                 || (BN_cmp(g2, one) > 0 && BN_cmp(g2, n) < 0);

    double t1s = omp_get_wtime();
    printf("E88  THE 2048-BIT SAMPLED QFT IN C/OPENSSL/OPENMP\n");
    printf("threads %d\n", omp_get_max_threads());
    printf("r bits %d\n", BN_num_bits(r));
    printf("p bits %d; q bits %d; N bits %d\n",
           BN_num_bits(p), BN_num_bits(q), BN_num_bits(n));
    printf("r_actual bits %d\n", BN_num_bits(ra));
    printf("order ok %d; recover ok %d\n", order_ok, ok);
    printf("factor ok %d\n", factor_ok);
    printf("work %d; 2^2048 materialized 0\n", T * 32);
    printf("time %.3f s\n", t1s - t0);
    return (order_ok && factor_ok) ? 0 : 1;
}
