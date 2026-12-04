/*
 * gen5_cli.c
 *
 * Stage N10 Track T0 — Clean Standalone DIMACS CLI Wrapper for Unmodified GEN5_UNIFIED
 *
 * Strictly wraps ../n9a_gen5_sat_frontier/gen5_solver.c (#define GEN5_NO_MAIN)
 * with ZERO changes to GEN5_UNIFIED algorithms, routing, preprocessing, or heuristics.
 * Provides a streaming arbitrary-line-length DIMACS CNF reader and standard
 * SAT Competition output format (exit 10=SAT, 20=UNSAT, 0=UNKNOWN; s/v lines).
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra gen5_cli.c -lm -o gen5_cli
 */

#define _POSIX_C_SOURCE 200809L
#define GEN5_NO_MAIN

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../n9a_gen5_sat_frontier/gen5_solver.c"
#pragma GCC diagnostic pop

#include <ctype.h>
#include <limits.h>
#include <errno.h>

/* Streaming buffered DIMACS reader (handles arbitrarily long lines/comments safely) */
typedef struct {
    FILE *fp;
    unsigned char *buf;
    size_t cap;
    size_t pos;
    size_t len;
} FastReader;

static int fr_open(FastReader *fr, const char *path) {
    memset(fr, 0, sizeof(*fr));
    fr->fp = fopen(path, "rb");
    if (!fr->fp) return -1;
    fr->cap = 1u << 20; /* 1 MiB read buffer */
    fr->buf = (unsigned char*)malloc(fr->cap);
    if (!fr->buf) { fclose(fr->fp); fr->fp = NULL; return -1; }
    return 0;
}

static void fr_close(FastReader *fr) {
    if (fr->fp) fclose(fr->fp);
    free(fr->buf);
    memset(fr, 0, sizeof(*fr));
}

static inline int fr_getc(FastReader *fr) {
    if (fr->pos >= fr->len) {
        fr->len = fread(fr->buf, 1, fr->cap, fr->fp);
        fr->pos = 0;
        if (fr->len == 0) return EOF;
    }
    return (int)fr->buf[fr->pos++];
}

static void fr_skip_line(FastReader *fr) {
    int ch;
    while ((ch = fr_getc(fr)) != EOF && ch != '\n') {}
}

static int t0_load_dimacs_streaming(CNF *cnf, const char *path, int *hdr_n_out, int *hdr_m_out) {
    memset(cnf, 0, sizeof(*cnf));
    FastReader fr;
    if (fr_open(&fr, path) != 0) return -1;

    CnfBuilder b;
    cb_init(&b, 0);
    int header_n = 0, header_m = 0;
    int cur_cap = 256, cur_len = 0;
    int *cur = (int*)malloc((size_t)cur_cap * sizeof(int));
    if (!cur) { fr_close(&fr); return -2; }

    int at_line_start = 1;
    int ch;
    while ((ch = fr_getc(&fr)) != EOF) {
        if (ch == '\n' || ch == '\r') {
            at_line_start = 1;
            continue;
        }
        if (ch == ' ' || ch == '\t') {
            continue;
        }
        if (at_line_start && ch == 'c') {
            fr_skip_line(&fr);
            at_line_start = 1;
            continue;
        }
        if (at_line_start && ch == 'p') {
            /* Parse header: p cnf <n> <m> */
            char hbuf[256];
            int hi = 0;
            hbuf[hi++] = 'p';
            while ((ch = fr_getc(&fr)) != EOF && ch != '\n' && ch != '\r') {
                if (hi < 254) hbuf[hi++] = (char)ch;
            }
            hbuf[hi] = '\0';
            if (sscanf(hbuf, "p cnf %d %d", &header_n, &header_m) != 2) {
                free(cur); free(b.cl_off); free(b.lits); fr_close(&fr);
                return -3;
            }
            if (header_n > b.n) b.n = header_n;
            at_line_start = 1;
            continue;
        }
        if (ch == '%') {
            /* Standard SATLIB end-of-formula marker */
            break;
        }
        at_line_start = 0;

        /* Parse signed integer literal */
        int neg = 0;
        if (ch == '-') {
            neg = 1;
            ch = fr_getc(&fr);
        } else if (ch == '+') {
            ch = fr_getc(&fr);
        }
        if (ch < '0' || ch > '9') {
            /* Unexpected token; skip rest of line */
            fr_skip_line(&fr);
            at_line_start = 1;
            continue;
        }
        int64_t val = 0;
        while (ch >= '0' && ch <= '9') {
            val = val * 10 + (ch - '0');
            if (val > 500000000LL) {
                free(cur); free(b.cl_off); free(b.lits); fr_close(&fr);
                return -4; /* variable index exceeds int32 lit encoding */
            }
            ch = fr_getc(&fr);
        }
        if (ch == '\n' || ch == '\r') at_line_start = 1;

        if (val == 0) {
            /* Check int32 literal pool overflow before appending */
            if ((int64_t)b.l_len + (int64_t)cur_len > 2000000000LL) {
                free(cur); free(b.cl_off); free(b.lits); fr_close(&fr);
                return -5; /* total_lits exceeds int32 */
            }
            cb_add_clause_lits(&b, cur, cur_len);
            cur_len = 0;
        } else {
            int v = (int)val;
            if (v > b.n) b.n = v;
            if (cur_len >= cur_cap) {
                cur_cap *= 2;
                int *nc = (int*)realloc(cur, (size_t)cur_cap * sizeof(int));
                if (!nc) { free(cur); free(b.cl_off); free(b.lits); fr_close(&fr); return -2; }
                cur = nc;
            }
            int d = neg ? -v : v;
            cur[cur_len++] = lit_from_dimacs(d);
        }
    }
    if (cur_len > 0) {
        cb_add_clause_lits(&b, cur, cur_len);
    }

    free(cur);
    fr_close(&fr);
    cb_finish(&b, cnf);
    if (hdr_n_out) *hdr_n_out = header_n;
    if (hdr_m_out) *hdr_m_out = header_m;
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--time <sec>] [--seed <u64>] [--no-model] <input.cnf>\n",
            prog);
}

int main(int argc, char **argv) {
    double timeout_sec = 300.0;
    uint64_t seed = 0x6E5FFFFFULL;
    int print_model = 1;
    const char *cnf_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--time") == 0 && i + 1 < argc) {
            timeout_sec = atof(argv[++i]);
        } else if (strncmp(argv[i], "--time=", 7) == 0) {
            timeout_sec = atof(argv[i] + 7);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--no-model") == 0) {
            print_model = 0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            cnf_path = argv[i];
        } else {
            fprintf(stderr, "c error: unknown option %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!cnf_path) {
        print_usage(argv[0]);
        return 2;
    }

    double t_parse0 = sat_now_sec();
    CNF cnf;
    int hdr_n = 0, hdr_m = 0;
    int rc = t0_load_dimacs_streaming(&cnf, cnf_path, &hdr_n, &hdr_m);
    double t_parse = sat_now_sec() - t_parse0;
    if (rc != 0) {
        fprintf(stderr, "c parse_error rc=%d errno=%d path=%s\n", rc, errno, cnf_path);
        return 3;
    }

    /* Check structural routing stats (read-only diagnostic, same call GEN5_UNIFIED makes) */
    G5StructStats st;
    g5_analyze_structure(&cnf, &st);
    printf("c solver GEN5_UNIFIED (unmodified ../n9a_gen5_sat_frontier/gen5_solver.c)\n");
    printf("c cnf header_n=%d header_m=%d n=%d m=%d total_lits=%d max_cl_len=%d parse_sec=%.6f\n",
           hdr_n, hdr_m, cnf.n, cnf.m, cnf.total_lits, cnf.max_cl_len, t_parse);
    printf("c struct is_structured=%d n_unit=%d n_bin=%d n_tri=%d n_long=%d n_and=%d n_xor3=%d bin_ratio=%.4f xor_ratio=%.4f\n",
           st.is_structured, st.n_unit, st.n_bin, st.n_tri, st.n_long,
           st.n_and_gates, st.n_xor3, st.bin_ratio, st.xor_cl_ratio);
    fflush(stdout);

    int8_t *assign = (int8_t*)calloc((size_t)(cnf.n > 0 ? cnf.n : 1), 1);
    if (!assign) {
        fprintf(stderr, "c oom allocating assignment array of size %d\n", cnf.n);
        cnf_free(&cnf);
        return 4;
    }

    /* Subtract parse time so total budget does not exceed timeout_sec unfairly */
    double rem_tmo = timeout_sec - t_parse;
    if (rem_tmo < 0.001) rem_tmo = 0.001;

    SolveResult res = solve_gen5_unified(&cnf, assign, rem_tmo, seed);

    printf("c solve_sec=%.6f total_sec=%.6f steps=%llu best_unsat=%d verified_unsat=%d\n",
           res.elapsed_sec, t_parse + res.elapsed_sec,
           (unsigned long long)res.steps, res.best_unsat, res.verified_unsat);

    int exit_code = 0;
    if (res.solved) {
        printf("s SATISFIABLE\n");
        if (print_model) {
            int col = 0;
            for (int v = 0; v < cnf.n; ++v) {
                if (col == 0) fputs("v", stdout);
                int lit = (assign[v] >= 0) ? (v + 1) : -(v + 1);
                printf(" %d", lit);
                col++;
                if (col >= 16) {
                    fputc('\n', stdout);
                    col = 0;
                }
            }
            if (col == 0) fputs("v 0\n", stdout);
            else fputs(" 0\n", stdout);
        }
        exit_code = 10;
    } else if (res.unsat_proven) {
        printf("s UNSATISFIABLE\n");
        exit_code = 20;
    } else {
        printf("s UNKNOWN\n");
        exit_code = 0;
    }

    fflush(stdout);
    free(assign);
    cnf_free(&cnf);
    return exit_code;
}
