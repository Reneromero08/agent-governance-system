/* E90: the RSA-2048-shaped sampled QFT, correct scale.
 *
 * FRAME: bridge
 *
 * CONSTRUCTION INPUTS: two 1023-bit primes R1, R2 with p=2R1+1 and q=2R2+1 prime;
 * N=pq (2048 bits); a base a with ord_p(a)=R1 (odd) and ord_q(a)=2R2 (even), so the
 * order is r=2*R1*R2 (2047 bits, r<N); the phase c/r with gcd(c,r)=1; the Kitaev
 * bits b_j=[2^j c mod r > r/2] for j=0..T-1, T=4096.
 *
 * VERIFICATION INPUTS: the recovered order, pow(a,r,N)=1, the factor from
 * gcd(a^(r/2)-1,N), the measurement count T, the 2^2048 state not materialized.
 *
 * WHY T=4096: the continued-fraction lemma needs |x/2^T - c/r| < 1/(2r^2); with
 * r < 2^2047 this needs T > 4094. T=2048 recovers only ~1024-bit orders.
 *
 * PREREG: goals/PREREG_E90_RSA2048_QFT.md
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <gmp.h>
#include <omp.h>

#ifndef T
#define T 4096
#endif
#define RBITS 1023

static volatile int g_found = 0;

/* One 1023-bit prime R with p=2R+1 prime. 24 threads search independent seeds. */
static int find_safe(mpz_t p_out, mpz_t R_out, unsigned long seed) {
    gmp_randstate_t st;
    gmp_randinit_mt(st);
    gmp_randseed_ui(st, seed);
    mpz_t R, p;
    mpz_inits(R, p, NULL);
    int ok = 0;
    while (!g_found) {
        mpz_urandomb(R, st, RBITS);
        mpz_setbit(R, RBITS - 1);
        mpz_setbit(R, 0);
        if (!mpz_probab_prime_p(R, 1)) continue;
        mpz_mul_ui(p, R, 2);
        mpz_add_ui(p, p, 1);
        if (!mpz_probab_prime_p(p, 1)) continue;
        if (mpz_probab_prime_p(R, 25) && mpz_probab_prime_p(p, 25)) {
            int take = 0;
#pragma omp critical
            {
                if (!g_found) {
                    mpz_set(p_out, p);
                    mpz_set(R_out, R);
                    g_found = 1;
                    take = 1;
                }
            }
            if (take) { ok = 1; break; }
        }
    }
    mpz_clears(R, p, NULL);
    gmp_randclear(st);
    return ok;
}

/* b_j = [2^j c mod r > r/2], j=0..T-1, assembled MSB-first: x = sum b_j 2^(T-1-j).
 * The recurrence u <- 2u mod r carries the bit in the comparison 2u > r. */
static void sample_x(mpz_t x, const mpz_t c, const mpz_t r, int t) {
    mpz_t u, u2;
    mpz_inits(u, u2, NULL);
    mpz_mod(u, c, r);
    mpz_set_ui(x, 0);
    for (int j = 0; j < t; j++) {
        mpz_mul_2exp(u2, u, 1);
        int bit = (mpz_cmp(u2, r) > 0);
        if (bit) mpz_sub(u, u2, r); else mpz_set(u, u2);
        mpz_mul_2exp(x, x, 1);
        if (bit) mpz_add_ui(x, x, 1);
    }
    mpz_clears(u, u2, NULL);
}

/* Convergents of x/2^t; the first denominator q with q<N and a^q=1 mod N.
 * Also tries 2q (the even part). Stops once q>=N: denominators are nondecreasing. */
static int cf_order(mpz_t out, const mpz_t a, const mpz_t n, const mpz_t x, int t,
                    long *tested) {
    mpz_t num, den, pp, qp, pc, qc, quot, rem, tmp, pw, cand;
    mpz_inits(num, den, pp, qp, pc, qc, quot, rem, tmp, pw, cand, NULL);
    mpz_set(num, x);
    mpz_set_ui(den, 1);
    mpz_mul_2exp(den, den, t);
    mpz_set_ui(pp, 0); mpz_set_ui(qp, 1);
    mpz_set_ui(pc, 1); mpz_set_ui(qc, 0);
    int ok = 0;
    *tested = 0;
    while (mpz_sgn(den) != 0) {
        mpz_fdiv_qr(quot, rem, num, den);
        mpz_mul(tmp, quot, pc); mpz_add(tmp, tmp, pp);
        mpz_set(pp, pc); mpz_set(pc, tmp);
        mpz_mul(tmp, quot, qc); mpz_add(tmp, tmp, qp);
        mpz_set(qp, qc); mpz_set(qc, tmp);
        mpz_set(num, den); mpz_set(den, rem);
        if (mpz_sgn(qc) <= 0) continue;
        if (mpz_cmp(qc, n) >= 0) break;
        (*tested)++;
        mpz_powm(pw, a, qc, n);
        if (mpz_cmp_ui(pw, 1) == 0) { mpz_set(out, qc); ok = 1; break; }
        mpz_mul_2exp(cand, qc, 1);
        if (mpz_cmp(cand, n) < 0) {
            mpz_powm(pw, a, cand, n);
            if (mpz_cmp_ui(pw, 1) == 0) { mpz_set(out, cand); ok = 1; break; }
        }
    }
    mpz_clears(num, den, pp, qp, pc, qc, quot, rem, tmp, pw, cand, NULL);
    return ok;
}

static int selftest(void) {
    mpz_t p, q, n, a, r, c, x, rec, e, g1, g2, pw;
    mpz_inits(p, q, n, a, r, c, x, rec, e, g1, g2, pw, NULL);
    mpz_set_ui(p, 11); mpz_set_ui(q, 23);
    mpz_mul(n, p, q);
    mpz_set_ui(a, 5); mpz_set_ui(r, 110); mpz_set_ui(c, 7);
    int t = 16;
    sample_x(x, c, r, t);
    long tested = 0;
    int ok = cf_order(rec, a, n, x, t, &tested);
    mpz_powm(pw, a, r, n);
    int order_ok = ok && (mpz_cmp(rec, r) == 0) && (mpz_cmp_ui(pw, 1) == 0);
    mpz_fdiv_q_2exp(e, r, 1);
    mpz_powm(e, a, e, n);
    mpz_sub_ui(g1, e, 1);
    mpz_add_ui(g2, e, 1);
    mpz_gcd(g1, g1, n);
    mpz_gcd(g2, g2, n);
    int fac_ok = (mpz_cmp_ui(g1, 1) > 0 && mpz_cmp(g1, n) < 0)
              || (mpz_cmp_ui(g2, 1) > 0 && mpz_cmp(g2, n) < 0);
    gmp_printf("selftest N=%Zd x=%Zd convergent-tests=%ld\n", n, x, tested);
    gmp_printf("selftest order %Zd (want 110) ok=%d; factor %Zd ok=%d\n",
               rec, order_ok, (mpz_cmp_ui(g1, 1) > 0 ? g1 : g2), fac_ok);
    mpz_clears(p, q, n, a, r, c, x, rec, e, g1, g2, pw, NULL);
    return (order_ok && fac_ok) ? 0 : 1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc > 1 && strcmp(argv[1], "selftest") == 0) return selftest();

    double t0 = omp_get_wtime();
    mpz_t R1, R2, p, q, n, a, r, op, oq, tmp, pw, c, x, rec, e, g1, g2, g;
    mpz_inits(R1, R2, p, q, n, a, r, op, oq, tmp, pw, c, x, rec, e, g1, g2, g, NULL);
    int nthreads = omp_get_max_threads();

    g_found = 0;
#pragma omp parallel num_threads(nthreads)
    {
        unsigned long seed = (unsigned long)time(NULL)
                           ^ (0x9e3779b97f4a7c15UL * (unsigned long)(omp_get_thread_num() + 1));
        find_safe(p, R1, seed);
    }
    double t1 = omp_get_wtime();
    do {
        g_found = 0;
#pragma omp parallel num_threads(nthreads)
        {
            unsigned long seed = (unsigned long)time(NULL)
                               ^ (0x9e3779b97f4a7c15UL * (unsigned long)(omp_get_thread_num() + 101));
            find_safe(q, R2, seed);
        }
        if (mpz_cmp(p, q) == 0) continue;
        mpz_mul(n, p, q);
    } while (mpz_sizeinbase(n, 2) != 2048);
    double t2 = omp_get_wtime();
    if (mpz_cmp(p, q) == 0) { printf("p==q, rerun\n"); return 3; }

    gmp_randstate_t st;
    gmp_randinit_mt(st);
    gmp_randseed_ui(st, (unsigned long)time(NULL) ^ 0x5deece66dUL);
    mpz_t ap, aq, pm1, qm1;
    mpz_inits(ap, aq, pm1, qm1, NULL);
    mpz_sub_ui(pm1, p, 1);
    mpz_sub_ui(qm1, q, 1);
    int found_a = 0;
    for (int tries = 0; tries < 1000 && !found_a; tries++) {
        mpz_urandomm(a, st, n);
        if (mpz_cmp_ui(a, 2) < 0) continue;
        mpz_mod(ap, a, p);
        mpz_mod(aq, a, q);
        if (mpz_cmp_ui(ap, 1) == 0 || mpz_cmp(ap, pm1) == 0) continue;
        if (mpz_cmp_ui(aq, 1) == 0 || mpz_cmp(aq, qm1) == 0) continue;
        mpz_powm(pw, a, R1, p);
        int op_is_R1 = (mpz_cmp_ui(pw, 1) == 0);
        mpz_powm(pw, a, R2, q);
        int oq_is_R2 = (mpz_cmp_ui(pw, 1) == 0);
        if (op_is_R1 == oq_is_R2) continue;   /* need exactly one odd order */
        if (op_is_R1) { mpz_set(op, R1); mpz_mul_ui(oq, R2, 2); }
        else          { mpz_mul_ui(op, R1, 2); mpz_set(oq, R2); }
        found_a = 1;
    }
    mpz_clears(ap, aq, pm1, qm1, NULL);
    if (!found_a) { printf("no base found\n"); return 4; }
    mpz_lcm(r, op, oq);
    mpz_powm(pw, a, r, n);
    int order_ok = (mpz_cmp_ui(pw, 1) == 0);
    double t3 = omp_get_wtime();

    /* phase c/r, gcd(c,r)=1 */
    int got_c = 0;
    for (int tries = 0; tries < 1000 && !got_c; tries++) {
        mpz_urandomm(c, st, r);
        if (mpz_cmp_ui(c, 2) < 0) continue;
        mpz_gcd(g, c, r);
        if (mpz_cmp_ui(g, 1) == 0) got_c = 1;
    }
    if (!got_c) { printf("no phase\n"); return 5; }

    sample_x(x, c, r, T);
    double t4 = omp_get_wtime();
    long tested = 0;
    int rec_ok = cf_order(rec, a, n, x, T, &tested);
    double t5 = omp_get_wtime();
    int order_match = rec_ok && (mpz_cmp(rec, r) == 0);

    /* Control 1: the old pre-registered scale T=2048 cannot carry a 2047-bit order. */
    mpz_t xc, recc;
    mpz_inits(xc, recc, NULL);
    long tested_c = 0;
    sample_x(xc, c, r, 2048);
    int rec_c = cf_order(recc, a, n, xc, 2048, &tested_c);
    int control_t = !(rec_c && mpz_cmp(recc, r) == 0);

    /* Control 2: the classical MSB stream of the orbit c*2^j mod N, not the
     * eigenphase c/r. The same CF must fail to recover r. */
    long tested_n = 0;
    sample_x(xc, c, n, T);
    int rec_n = cf_order(recc, a, n, xc, T, &tested_n);
    int control_n = !(rec_n && mpz_cmp(recc, r) == 0);
    mpz_clears(xc, recc, NULL);

    mpz_fdiv_q_2exp(e, r, 1);
    mpz_powm(e, a, e, n);
    mpz_sub_ui(g1, e, 1);
    mpz_add_ui(g2, e, 1);
    mpz_gcd(g1, g1, n);
    mpz_gcd(g2, g2, n);
    int factor_ok = 0;
    mpz_t fac, cof;
    mpz_inits(fac, cof, NULL);
    if (mpz_cmp_ui(g1, 1) > 0 && mpz_cmp(g1, n) < 0) { mpz_set(fac, g1); factor_ok = 1; }
    else if (mpz_cmp_ui(g2, 1) > 0 && mpz_cmp(g2, n) < 0) { mpz_set(fac, g2); factor_ok = 1; }
    if (factor_ok) {
        mpz_divexact(cof, n, fac);
        mpz_mul(tmp, fac, cof);
        if (mpz_cmp(tmp, n) != 0) factor_ok = 0;
        if (!mpz_probab_prime_p(fac, 25) || !mpz_probab_prime_p(cof, 25)) factor_ok = 0;
    }

    printf("E90  RSA-2048-SHAPED SAMPLED QFT (C/GMP/OpenMP)\n");
    printf("threads %d\n", nthreads);
    printf("R1 %zu bits; R2 %zu bits; p %zu; q %zu; N %zu\n",
           mpz_sizeinbase(R1, 2), mpz_sizeinbase(R2, 2),
           mpz_sizeinbase(p, 2), mpz_sizeinbase(q, 2), mpz_sizeinbase(n, 2));
    gmp_printf("N %Zd\n", n);
    gmp_printf("a %Zd\n", a);
    printf("order r %zu bits; r<N %d; pow(a,r,N)=1 %d\n",
           mpz_sizeinbase(r, 2), mpz_cmp(r, n) < 0, order_ok);
    printf("T %d; phase bits %d; convergent tests %ld\n", T, T, tested);
    printf("order recovered %d; match %d\n", rec_ok, order_match);
    gmp_printf("r %Zd\n", r);
    gmp_printf("c %Zd\n", c);
    gmp_printf("x %Zx\n", x);
    printf("control T=2048 fails %d (convergents tested %ld)\n", control_t, tested_c);
    printf("control orbit-MSB fails %d (convergents tested %ld)\n", control_n, tested_n);
    printf("factor ok %d", factor_ok);
    if (factor_ok) {
        printf("; factor %zu bits; cofactor %zu bits; product==N %d; both prime %d\n",
               mpz_sizeinbase(fac, 2), mpz_sizeinbase(cof, 2),
               mpz_cmp(tmp, n) == 0, factor_ok);
        gmp_printf("factor %Zd\ncofactor %Zd\n", fac, cof);
    } else {
        printf("\n");
    }
    printf("2^2048 state materialized 0; stored integers ~4*2048 bits\n");
    printf("time: primes %.2f s, base/order %.2f s, bits %.2f s, CF %.2f s, total %.2f s\n",
           t1 - t0, t3 - t2, t4 - t3, t5 - t4, t5 - t0);
    return (order_ok && order_match && factor_ok && control_t && control_n) ? 0 : 1;
}
