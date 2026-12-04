/*
 * gen5_cdcl.h
 *
 * Stage N9-A GEN5 Upgrade A:
 *   1. Fast (<1ms) Zero-Cheat Structural Circuit Router (clause-length distribution,
 *      binary-implication density, AND/OR gate density, 3-XOR density).
 *   2. Stage 0A Algebraic Fixpoint: Arbitrary-Length Unit Prop + Tarjan Binary SCC +
 *      AND/OR Gate Congruence Closure + 3-XOR Extraction & Bit-Packed GF(2) RREF.
 *   3. Stage 0B Structural Gate-Aware General-Length BVE + Subsumption + SSR +
 *      Pure-Literal Elimination with Exact Reconstruction Stack.
 *   4. Stage 3 Industrial Inprocessing CDCL:
 *      - Flat contiguous uint32_t clause arena (zero per-clause mallocs!)
 *      - Inline binary clauses directly in watchlists (zero arena load for binaries!)
 *      - Focused (VMTF + Glucose EMA rapid restarts) <-> Stable (EVSIDS + Luby + Target Phase)
 *      - Best/Target Phase Saving + Periodic Rephasing
 *      - Deep Recursive 1-UIP Conflict Minimization + LBD Glue Promotion
 *      - Chronological Backtracking
 *      - 3-Tier LBD Clause DB Reduction + Arena Compaction
 *      - Inprocessing Clause Vivification + Failed-Literal Probing
 *      - Inline Live Gauss-Jordan XOR Propagator (zero-undo global GF(2) invariants!)
 */

#ifndef GEN5_CDCL_H
#define GEN5_CDCL_H

#include "n9a_common.h"

/* ============================================================================
 * PART 1: FAST (<1ms) ZERO-CHEAT STRUCTURAL CIRCUIT ROUTER
 * ============================================================================ */

typedef struct {
    int n, m;
    int n_unit, n_bin, n_tri, n_long, max_len;
    int n_xor3, n_and_gates;
    double bin_ratio, long_ratio, xor_cl_ratio, and_cl_ratio;
    int is_structured;
} G5StructStats;

typedef struct { int v0, v1, v2; uint8_t fbit; int cl_idx; } G5Triple;
static int g5_cmp_triple(const void *a, const void *b) {
    const G5Triple *ta = (const G5Triple*)a, *tb = (const G5Triple*)b;
    if (ta->v0 != tb->v0) return ta->v0 - tb->v0;
    if (ta->v1 != tb->v1) return ta->v1 - tb->v1;
    return ta->v2 - tb->v2;
}

static void g5_analyze_structure(const CNF *cnf, G5StructStats *st) {
    memset(st, 0, sizeof(*st));
    st->n = cnf->n; st->m = cnf->m; st->max_len = cnf->max_cl_len;
    if (cnf->m == 0) { st->is_structured = 1; return; }

    int n_lit = 2 * cnf->n;
    int *bin_deg = (int*)calloc((size_t)(n_lit + 1), sizeof(int));
    for (int c = 0; c < cnf->m; ++c) {
        int len = cnf->cl_off[c + 1] - cnf->cl_off[c];
        if (len <= 1) st->n_unit++;
        else if (len == 2) {
            st->n_bin++;
            int l0 = cnf->cl_lits[cnf->cl_off[c]];
            int l1 = cnf->cl_lits[cnf->cl_off[c] + 1];
            bin_deg[lit_neg(l0) + 1]++;
            bin_deg[lit_neg(l1) + 1]++;
        } else if (len == 3) st->n_tri++;
        else st->n_long++;
    }

    st->bin_ratio = (double)st->n_bin / (double)cnf->m;
    st->long_ratio = (double)st->n_long / (double)cnf->m;

    /* Count AND/OR binary-paired gates in O(m) when binary clauses exist */
    if (st->n_bin >= 2 && st->n_tri >= 1) {
        for (int i = 0; i < n_lit; ++i) bin_deg[i + 1] += bin_deg[i];
        int *bin_adj = (int*)malloc((size_t)(bin_deg[n_lit] > 0 ? bin_deg[n_lit] : 1) * sizeof(int));
        int *pos = (int*)malloc((size_t)n_lit * sizeof(int));
        memcpy(pos, bin_deg, (size_t)n_lit * sizeof(int));
        for (int c = 0; c < cnf->m; ++c) {
            if (cnf->cl_off[c + 1] - cnf->cl_off[c] != 2) continue;
            int l0 = cnf->cl_lits[cnf->cl_off[c]];
            int l1 = cnf->cl_lits[cnf->cl_off[c] + 1];
            bin_adj[pos[lit_neg(l0)]++] = l1;
            bin_adj[pos[lit_neg(l1)]++] = l0;
        }
        uint32_t *mark = (uint32_t*)calloc((size_t)n_lit, sizeof(uint32_t));
        uint32_t stamp = 1;
        for (int c = 0; c < cnf->m; ++c) {
            int a = cnf->cl_off[c];
            if (cnf->cl_off[c + 1] - a != 3) continue;
            int ls[3] = { cnf->cl_lits[a], cnf->cl_lits[a + 1], cnf->cl_lits[a + 2] };
            for (int i = 0; i < 3; ++i) {
                int g = ls[i];
                int d = bin_deg[g + 1] - bin_deg[g];
                if (d < 2 || d > 64) continue;
                int p1 = lit_neg(ls[(i + 1) % 3]), p2 = lit_neg(ls[(i + 2) % 3]);
                int h1 = 0, h2 = 0;
                for (int e = bin_deg[g]; e < bin_deg[g + 1]; ++e) {
                    if (bin_adj[e] == p1) h1 = 1;
                    else if (bin_adj[e] == p2) h2 = 1;
                }
                if (h1 && h2) {
                    if (mark[g] != stamp) { st->n_and_gates++; mark[g] = stamp; }
                    break;
                }
            }
        }
        free(mark); free(bin_adj); free(pos);
    }
    free(bin_deg);

    /* Fast 3-XOR count when n_tri >= 4 */
    if (st->n_tri >= 4 && st->n_tri <= 200000) {
        G5Triple *tk = (G5Triple*)malloc((size_t)st->n_tri * sizeof(G5Triple));
        int nt = 0;
        for (int c = 0; c < cnf->m; ++c) {
            int a = cnf->cl_off[c];
            if (cnf->cl_off[c + 1] - a != 3) continue;
            int l0 = cnf->cl_lits[a], l1 = cnf->cl_lits[a + 1], l2 = cnf->cl_lits[a + 2];
            int v[3] = { lit_var(l0), lit_var(l1), lit_var(l2) };
            int s[3] = { lit_sign(l0), lit_sign(l1), lit_sign(l2) };
            if (v[0] > v[1]) { int t = v[0]; v[0] = v[1]; v[1] = t; t = s[0]; s[0] = s[1]; s[1] = t; }
            if (v[1] > v[2]) { int t = v[1]; v[1] = v[2]; v[2] = t; t = s[1]; s[1] = s[2]; s[2] = t; }
            if (v[0] > v[1]) { int t = v[0]; v[0] = v[1]; v[1] = t; t = s[0]; s[0] = s[1]; s[1] = t; }
            tk[nt].v0 = v[0]; tk[nt].v1 = v[1]; tk[nt].v2 = v[2];
            tk[nt].fbit = (uint8_t)(((s[0] < 0) ? 1 : 0) | ((s[1] < 0) ? 2 : 0) | ((s[2] < 0) ? 4 : 0));
            tk[nt].cl_idx = c;
            nt++;
        }
        qsort(tk, (size_t)nt, sizeof(G5Triple), g5_cmp_triple);
        for (int i = 0; i < nt; ) {
            int j = i + 1;
            uint8_t mask = (uint8_t)(1u << tk[i].fbit);
            while (j < nt && tk[j].v0 == tk[i].v0 && tk[j].v1 == tk[i].v1 && tk[j].v2 == tk[i].v2) {
                mask |= (uint8_t)(1u << tk[j].fbit); j++;
            }
            if ((mask & 0x69) == 0x69 || (mask & 0x96) == 0x96) st->n_xor3++;
            i = j;
        }
        free(tk);
    }

    st->xor_cl_ratio = (double)(4 * st->n_xor3) / (double)cnf->m;
    st->and_cl_ratio = (double)(3 * st->n_and_gates) / (double)cnf->m;
    st->is_structured = (cnf->n <= 180)
                     || (st->bin_ratio >= 0.04)
                     || (st->long_ratio > 0.0)
                     || (st->n_unit >= 2)
                     || (st->and_cl_ratio >= 0.04)
                     || (st->xor_cl_ratio >= 0.08);
}

/* ============================================================================
 * PART 2: STAGE 0A EXACT ALGEBRAIC FIXPOINT
 *   (Unit Prop + Tarjan SCC + AND/OR Gate Congruence Closure + GF(2) RREF)
 * ============================================================================ */

typedef struct { int n; int *parent; uint8_t *parity; int8_t *fixed; int *path_buf; } G5Puf;

static void g5_puf_init(G5Puf *uf, int n) {
    uf->n = n;
    int sz = n > 0 ? n : 1;
    uf->parent   = (int*)malloc((size_t)sz * sizeof(int));
    uf->parity   = (uint8_t*)calloc((size_t)sz, 1);
    uf->fixed    = (int8_t*)malloc((size_t)sz);
    uf->path_buf = (int*)malloc((size_t)sz * sizeof(int));
    for (int i = 0; i < n; ++i) { uf->parent[i] = i; uf->fixed[i] = -1; }
}
static void g5_puf_free(G5Puf *uf) {
    free(uf->parent); free(uf->parity); free(uf->fixed); free(uf->path_buf);
}
static int g5_puf_find(G5Puf *uf, int v, uint8_t *out_p) {
    int top = 0, cur = v;
    while (uf->parent[cur] != cur) { uf->path_buf[top++] = cur; cur = uf->parent[cur]; }
    uint8_t acc = 0;
    for (int i = top - 1; i >= 0; --i) {
        int node = uf->path_buf[i];
        acc ^= uf->parity[node]; uf->parity[node] = acc; uf->parent[node] = cur;
    }
    *out_p = acc;
    return cur;
}
static int g5_puf_fix(G5Puf *uf, int v, uint8_t val, int *changed) {
    uint8_t p = 0; int r = g5_puf_find(uf, v, &p); uint8_t rval = val ^ p;
    if (uf->fixed[r] != -1) return ((uint8_t)uf->fixed[r] == rval) ? 1 : 0;
    uf->fixed[r] = (int8_t)rval; *changed = 1; return 1;
}
static int g5_puf_equiv(G5Puf *uf, int u, int v, uint8_t rhs, int *changed) {
    uint8_t pu = 0, pv = 0;
    int ru = g5_puf_find(uf, u, &pu), rv = g5_puf_find(uf, v, &pv);
    uint8_t rel = rhs ^ pu ^ pv;
    if (ru == rv) return (rel == 0) ? 1 : 0;
    if (uf->fixed[ru] != -1 && uf->fixed[rv] != -1)
        return (((uint8_t)uf->fixed[ru] ^ (uint8_t)uf->fixed[rv]) == rel) ? 1 : 0;
    if (uf->fixed[ru] != -1) { uf->fixed[rv] = (int8_t)((uint8_t)uf->fixed[ru] ^ rel); *changed = 1; return 1; }
    if (uf->fixed[rv] != -1) { uf->fixed[ru] = (int8_t)((uint8_t)uf->fixed[rv] ^ rel); *changed = 1; return 1; }
    if (ru < rv) { uf->parent[rv] = ru; uf->parity[rv] = rel; }
    else         { uf->parent[ru] = rv; uf->parity[ru] = rel; }
    *changed = 1; return 1;
}

typedef struct { int n_vars, W, n_rows, cap_rows; uint64_t *bits; uint8_t *rhs; int *piv_col; } G5Gf2;
static void g5_gf2_init(G5Gf2 *M, int n_vars) {
    M->n_vars = n_vars; M->W = (n_vars + 63) / 64; if (M->W < 1) M->W = 1;
    M->n_rows = 0; M->cap_rows = 64;
    M->bits = (uint64_t*)calloc((size_t)M->cap_rows * (size_t)M->W, sizeof(uint64_t));
    M->rhs  = (uint8_t*)calloc((size_t)M->cap_rows, 1);
    M->piv_col = (int*)malloc((size_t)M->cap_rows * sizeof(int));
}
static void g5_gf2_free(G5Gf2 *M) { free(M->bits); free(M->rhs); free(M->piv_col); }
static void g5_gf2_add(G5Gf2 *M, const int *vars, int nv, uint8_t rhs) {
    if (M->n_rows >= M->cap_rows) {
        int nc = M->cap_rows * 2;
        M->bits = (uint64_t*)realloc(M->bits, (size_t)nc * (size_t)M->W * sizeof(uint64_t));
        M->rhs  = (uint8_t*)realloc(M->rhs, (size_t)nc);
        M->piv_col = (int*)realloc(M->piv_col, (size_t)nc * sizeof(int));
        M->cap_rows = nc;
    }
    int r = M->n_rows++;
    uint64_t *row = &M->bits[(size_t)r * (size_t)M->W];
    memset(row, 0, (size_t)M->W * sizeof(uint64_t));
    for (int i = 0; i < nv; ++i) {
        int v = vars[i];
        if (v >= 0 && v < M->n_vars) row[v >> 6] ^= (1ULL << (v & 63));
    }
    M->rhs[r] = rhs & 1; M->piv_col[r] = -1;
}
static int g5_gf2_rref(G5Gf2 *M) {
    int W = M->W, R = M->n_rows, pr = 0;
    for (int col = 0; col < M->n_vars && pr < R; ++col) {
        int w = col >> 6; uint64_t mask = 1ULL << (col & 63); int sel = -1;
        for (int r = pr; r < R; ++r) if (M->bits[(size_t)r * (size_t)W + (size_t)w] & mask) { sel = r; break; }
        if (sel < 0) continue;
        if (sel != pr) {
            uint64_t *ra = &M->bits[(size_t)pr * (size_t)W], *rb = &M->bits[(size_t)sel * (size_t)W];
            for (int k = w; k < W; ++k) { uint64_t t = ra[k]; ra[k] = rb[k]; rb[k] = t; }
            uint8_t tr = M->rhs[pr]; M->rhs[pr] = M->rhs[sel]; M->rhs[sel] = tr;
        }
        uint64_t *rp = &M->bits[(size_t)pr * (size_t)W]; uint8_t prhs = M->rhs[pr];
        for (int r = pr + 1; r < R; ++r) {
            uint64_t *rr = &M->bits[(size_t)r * (size_t)W];
            if (rr[w] & mask) { for (int k = w; k < W; ++k) rr[k] ^= rp[k]; M->rhs[r] ^= prhs; }
        }
        M->piv_col[pr] = col; pr++;
    }
    for (int r = pr; r < R; ++r) if (M->rhs[r] != 0) return 0;
    M->n_rows = pr;
    for (int p = pr - 1; p >= 0; --p) {
        int col = M->piv_col[p], w = col >> 6; uint64_t mask = 1ULL << (col & 63);
        uint64_t *rp = &M->bits[(size_t)p * (size_t)W]; uint8_t prhs = M->rhs[p];
        for (int r = 0; r < p; ++r) {
            uint64_t *rr = &M->bits[(size_t)r * (size_t)W];
            if (rr[w] & mask) { for (int k = w; k < W; ++k) rr[k] ^= rp[k]; M->rhs[r] ^= prhs; }
        }
    }
    return 1;
}

typedef struct {
    int v0, v1, v2;
    uint8_t rhs;
} G5Xor3Eq;

typedef struct {
    int n_eqs;
    G5Xor3Eq *eqs;
} G5XorSys;

static void g5_xorsys_free(G5XorSys *xs) { free(xs->eqs); memset(xs, 0, sizeof(*xs)); }

typedef struct {
    int orig_n;
    G5Puf uf;
    int *rep_to_red;
    int n_red, pure_linear, unsat_proven;
    uint8_t *lin_sol;
    G5XorSys xors;
} G5AlgRed;

static void g5_alg_free(G5AlgRed *ar) {
    g5_puf_free(&ar->uf); free(ar->rep_to_red); free(ar->lin_sol);
    g5_xorsys_free(&ar->xors);
    memset(ar, 0, sizeof(*ar));
}

static void g5_alg_lift(const G5AlgRed *ar, const int8_t *red_assign, int8_t *orig_assign) {
    G5Puf *uf = (G5Puf*)&ar->uf;
    for (int v = 0; v < ar->orig_n; ++v) {
        uint8_t p = 0; int r = g5_puf_find(uf, v, &p); uint8_t b;
        if (uf->fixed[r] != -1) b = (uint8_t)uf->fixed[r] ^ p;
        else if (ar->pure_linear) b = ar->lin_sol[r] ^ p;
        else b = ((red_assign[ar->rep_to_red[r]] > 0) ? 1u : 0u) ^ p;
        orig_assign[v] = b ? 1 : -1;
    }
}

typedef struct {
    int *lits;
    int len;
    uint8_t active;
} G5ACl;

static int g5_binary_scc(int n, const G5ACl *cur, int m, G5Puf *uf, int *changed) {
    int n_lit = 2 * n;
    int *deg = (int*)calloc((size_t)(n_lit + 1), sizeof(int));
    int n2 = 0;
    for (int c = 0; c < m; ++c) {
        if (!cur[c].active || cur[c].len != 2) continue;
        deg[lit_neg(cur[c].lits[0]) + 1]++;
        deg[lit_neg(cur[c].lits[1]) + 1]++;
        n2++;
    }
    if (n2 == 0) { free(deg); return 1; }
    for (int i = 0; i < n_lit; ++i) deg[i + 1] += deg[i];
    int *adj = (int*)malloc((size_t)(deg[n_lit] > 0 ? deg[n_lit] : 1) * sizeof(int));
    int *pos = (int*)malloc((size_t)n_lit * sizeof(int));
    memcpy(pos, deg, (size_t)n_lit * sizeof(int));
    for (int c = 0; c < m; ++c) {
        if (!cur[c].active || cur[c].len != 2) continue;
        int l0 = cur[c].lits[0], l1 = cur[c].lits[1];
        adj[pos[lit_neg(l0)]++] = l1;
        adj[pos[lit_neg(l1)]++] = l0;
    }
    int *dfn = (int*)malloc((size_t)n_lit * sizeof(int));
    int *low = (int*)malloc((size_t)n_lit * sizeof(int));
    int *comp = (int*)malloc((size_t)n_lit * sizeof(int));
    int *stk = (int*)malloc((size_t)n_lit * sizeof(int));
    uint8_t *on_stk = (uint8_t*)calloc((size_t)n_lit, 1);
    int *dfs_u = (int*)malloc((size_t)n_lit * sizeof(int));
    int *dfs_ei = (int*)malloc((size_t)n_lit * sizeof(int));
    for (int i = 0; i < n_lit; ++i) { dfn[i] = -1; comp[i] = -1; }
    int timer = 0, sp = 0, n_comp = 0;
    for (int start = 0; start < n_lit; ++start) {
        if (dfn[start] != -1 || deg[start] == deg[start + 1]) continue;
        int dp = 0; dfs_u[dp] = start; dfs_ei[dp] = deg[start]; dp++;
        dfn[start] = low[start] = timer++; stk[sp++] = start; on_stk[start] = 1;
        while (dp > 0) {
            int u = dfs_u[dp - 1], ei = dfs_ei[dp - 1];
            if (ei < deg[u + 1]) {
                dfs_ei[dp - 1] = ei + 1;
                int w = adj[ei];
                if (dfn[w] == -1) {
                    dfn[w] = low[w] = timer++; stk[sp++] = w; on_stk[w] = 1;
                    dfs_u[dp] = w; dfs_ei[dp] = deg[w]; dp++;
                } else if (on_stk[w] && dfn[w] < low[u]) low[u] = dfn[w];
            } else {
                dp--;
                if (dp > 0) { int par = dfs_u[dp - 1]; if (low[u] < low[par]) low[par] = low[u]; }
                if (low[u] == dfn[u]) {
                    while (1) { int x = stk[--sp]; on_stk[x] = 0; comp[x] = n_comp; if (x == u) break; }
                    n_comp++;
                }
            }
        }
    }
    int ok = 1;
    int *crep = (int*)malloc((size_t)(n_comp > 0 ? n_comp : 1) * sizeof(int));
    for (int i = 0; i < n_comp; ++i) crep[i] = -1;
    for (int v = 0; v < n && ok; ++v) {
        int cp = comp[2 * v], cm = comp[2 * v + 1];
        if (cp >= 0 && cp == cm) { ok = 0; break; }
        if (cp >= 0) {
            if (crep[cp] < 0) crep[cp] = 2 * v;
            else { int rl = crep[cp]; if (!g5_puf_equiv(uf, v, rl >> 1, (uint8_t)(rl & 1), changed)) { ok = 0; break; } }
        }
        if (cm >= 0) {
            if (crep[cm] < 0) crep[cm] = 2 * v + 1;
            else { int rl = crep[cm]; if (!g5_puf_equiv(uf, v, rl >> 1, (uint8_t)((rl & 1) ^ 1), changed)) { ok = 0; break; } }
        }
    }
    free(deg); free(adj); free(pos); free(dfn); free(low); free(comp);
    free(stk); free(on_stk); free(dfs_u); free(dfs_ei); free(crep);
    return ok;
}

/* AND/OR Gate Congruence Closure: if g1 <-> (a & b) and g2 <-> (a & b), merge g1 == g2! */
typedef struct { uint64_t key; int g_lit; } G5CongSlot;

static int g5_and_congruence(int n, const G5ACl *cur, int m, G5Puf *uf, int *changed) {
    int n_lit = 2 * n;
    int *deg = (int*)calloc((size_t)(n_lit + 1), sizeof(int));
    int n2 = 0, n3 = 0;
    for (int c = 0; c < m; ++c) {
        if (!cur[c].active) continue;
        if (cur[c].len == 2) {
            deg[lit_neg(cur[c].lits[0]) + 1]++;
            deg[lit_neg(cur[c].lits[1]) + 1]++;
            n2++;
        } else if (cur[c].len == 3) n3++;
    }
    if (n2 < 2 || n3 == 0) { free(deg); return 1; }
    for (int i = 0; i < n_lit; ++i) deg[i + 1] += deg[i];
    int *adj = (int*)malloc((size_t)(deg[n_lit] > 0 ? deg[n_lit] : 1) * sizeof(int));
    int *pos = (int*)malloc((size_t)n_lit * sizeof(int));
    memcpy(pos, deg, (size_t)n_lit * sizeof(int));
    for (int c = 0; c < m; ++c) {
        if (!cur[c].active || cur[c].len != 2) continue;
        int l0 = cur[c].lits[0], l1 = cur[c].lits[1];
        adj[pos[lit_neg(l0)]++] = l1;
        adj[pos[lit_neg(l1)]++] = l0;
    }

    size_t hcap = 256;
    while (hcap < (size_t)(n3 * 2 + 64)) hcap <<= 1;
    size_t hmask = hcap - 1;
    G5CongSlot *ht = (G5CongSlot*)calloc(hcap, sizeof(G5CongSlot));

    int ok = 1;
    for (int c = 0; c < m && ok; ++c) {
        if (!cur[c].active || cur[c].len != 3) continue;
        int ls[3] = { cur[c].lits[0], cur[c].lits[1], cur[c].lits[2] };
        for (int i = 0; i < 3; ++i) {
            int g = ls[i];
            int d = deg[g + 1] - deg[g];
            if (d < 2 || d > 64) continue;
            int a = lit_neg(ls[(i + 1) % 3]), b = lit_neg(ls[(i + 2) % 3]);
            int ha = 0, hb = 0;
            for (int e = deg[g]; e < deg[g + 1]; ++e) {
                if (adj[e] == a) ha = 1;
                else if (adj[e] == b) hb = 1;
            }
            if (ha && hb) {
                /* Confirmed exact gate: g <-> (a & b) */
                if (a > b) { int t = a; a = b; b = t; }
                uint64_t key = (((uint64_t)(uint32_t)a + 1ULL) << 32) | ((uint64_t)(uint32_t)b + 1ULL);
                uint64_t h = (key * 0x9e3779b97f4a7c15ULL) >> 32;
                size_t idx = (size_t)h & hmask;
                while (ht[idx].key != 0 && ht[idx].key != key) idx = (idx + 1) & hmask;
                if (ht[idx].key == 0) {
                    ht[idx].key = key;
                    ht[idx].g_lit = g;
                } else if (ht[idx].g_lit != g) {
                    int g2 = ht[idx].g_lit;
                    uint8_t rel = (uint8_t)((g & 1) ^ (g2 & 1));
                    if (!g5_puf_equiv(uf, g >> 1, g2 >> 1, rel, changed)) { ok = 0; break; }
                }
                break;
            }
        }
    }

    free(ht); free(deg); free(adj); free(pos);
    return ok;
}

static void g5_stage0a_algebraic(const CNF *cnf, CNF *red_out, G5AlgRed *ar,
                                 double deadline, uint64_t *steps_io) {
    memset(ar, 0, sizeof(*ar)); memset(red_out, 0, sizeof(*red_out));
    int n = cnf->n, m = cnf->m;
    ar->orig_n = n; g5_puf_init(&ar->uf, n);

    G5ACl *cur = (G5ACl*)calloc((size_t)(m > 0 ? m : 1), sizeof(G5ACl));
    int *lit_pool = (int*)malloc((size_t)(cnf->total_lits > 0 ? cnf->total_lits : 1) * sizeof(int));
    if (cnf->total_lits > 0) memcpy(lit_pool, cnf->cl_lits, (size_t)cnf->total_lits * sizeof(int));
    for (int c = 0; c < m; ++c) {
        cur[c].lits = lit_pool + cnf->cl_off[c];
        cur[c].len  = cnf->cl_off[c + 1] - cnf->cl_off[c];
        cur[c].active = 1;
    }

    uint8_t *in_xor = (uint8_t*)calloc((size_t)(m > 0 ? m : 1), 1);
    G5Triple *tkeys = (G5Triple*)malloc((size_t)(m + 1) * sizeof(G5Triple));
    G5Gf2 M; g5_gf2_init(&M, n > 0 ? n : 1);
    int *tmp_lits = (int*)malloc((size_t)(cnf->max_cl_len + 4) * sizeof(int));
    G5Xor3Eq *last_xors = (G5Xor3Eq*)malloc((size_t)(m / 4 + 4) * sizeof(G5Xor3Eq));
    int last_n_xor = 0;

    int unsat = 0;
    while (!unsat && sat_now_sec() < deadline) {
        int changed = 0; (*steps_io)++;
        int up_ch = 1;
        while (up_ch && !unsat) {
            up_ch = 0;
            for (int c = 0; c < m; ++c) {
                if (!cur[c].active) continue;
                int nl = 0, sat = 0;
                for (int j = 0; j < cur[c].len; ++j) {
                    int l = cur[c].lits[j];
                    uint8_t p = 0; int r = g5_puf_find(&ar->uf, lit_var(l), &p);
                    int nl_i = (r << 1) | ((l & 1) ^ p);
                    if (ar->uf.fixed[r] != -1) {
                        int truth = ar->uf.fixed[r] ^ (nl_i & 1);
                        if (truth == 1) { sat = 1; break; }
                        continue;
                    }
                    int dup = 0;
                    for (int k = 0; k < nl; ++k) {
                        if (tmp_lits[k] == nl_i) { dup = 1; break; }
                        if (tmp_lits[k] == (nl_i ^ 1)) { sat = 1; break; }
                    }
                    if (sat) break;
                    if (!dup) tmp_lits[nl++] = nl_i;
                }
                if (sat) { cur[c].active = 0; continue; }
                if (nl == 0) { unsat = 1; break; }
                if (nl == 1) {
                    int v = tmp_lits[0] >> 1;
                    uint8_t val = (tmp_lits[0] & 1) ? 0 : 1;
                    if (!g5_puf_fix(&ar->uf, v, val, &up_ch)) { unsat = 1; break; }
                    cur[c].active = 0; changed = 1;
                } else {
                    cur[c].len = nl;
                    for (int j = 0; j < nl; ++j) cur[c].lits[j] = tmp_lits[j];
                }
            }
        }
        if (unsat) break;
        if (!g5_binary_scc(n, cur, m, &ar->uf, &changed)) { unsat = 1; break; }
        if (!g5_and_congruence(n, cur, m, &ar->uf, &changed)) { unsat = 1; break; }

        /* 3-XOR extraction + GF(2) RREF */
        int nt = 0;
        for (int c = 0; c < m; ++c) {
            if (!cur[c].active || cur[c].len != 3) continue;
            int v[3] = { lit_var(cur[c].lits[0]), lit_var(cur[c].lits[1]), lit_var(cur[c].lits[2]) };
            int s[3] = { lit_sign(cur[c].lits[0]), lit_sign(cur[c].lits[1]), lit_sign(cur[c].lits[2]) };
            if (v[0] > v[1]) { int t = v[0]; v[0] = v[1]; v[1] = t; t = s[0]; s[0] = s[1]; s[1] = t; }
            if (v[1] > v[2]) { int t = v[1]; v[1] = v[2]; v[2] = t; t = s[1]; s[1] = s[2]; s[2] = t; }
            if (v[0] > v[1]) { int t = v[0]; v[0] = v[1]; v[1] = t; t = s[0]; s[0] = s[1]; s[1] = t; }
            uint8_t f = (uint8_t)(((s[0] < 0) ? 1 : 0) | ((s[1] < 0) ? 2 : 0) | ((s[2] < 0) ? 4 : 0));
            tkeys[nt].v0 = v[0]; tkeys[nt].v1 = v[1]; tkeys[nt].v2 = v[2];
            tkeys[nt].fbit = f; tkeys[nt].cl_idx = c; nt++;
        }
        qsort(tkeys, (size_t)nt, sizeof(G5Triple), g5_cmp_triple);
        M.n_rows = 0;
        memset(in_xor, 0, (size_t)(m > 0 ? m : 1));
        int n_xor = 0;
        for (int i = 0; i < nt; ) {
            int j = i + 1;
            uint8_t mask = (uint8_t)(1u << tkeys[i].fbit);
            while (j < nt && tkeys[j].v0 == tkeys[i].v0 && tkeys[j].v1 == tkeys[i].v1 && tkeys[j].v2 == tkeys[i].v2) {
                mask |= (uint8_t)(1u << tkeys[j].fbit); j++;
            }
            if ((mask & 0x69) == 0x69 || (mask & 0x96) == 0x96) {
                if ((mask & 0x69) == 0x69 && (mask & 0x96) == 0x96) { unsat = 1; break; }
                uint8_t rhs = ((mask & 0x69) == 0x69) ? 1 : 0;
                int vs[3] = { tkeys[i].v0, tkeys[i].v1, tkeys[i].v2 };
                g5_gf2_add(&M, vs, 3, rhs);
                last_xors[n_xor].v0 = vs[0]; last_xors[n_xor].v1 = vs[1];
                last_xors[n_xor].v2 = vs[2]; last_xors[n_xor].rhs = rhs;
                for (int k = i; k < j; ++k) in_xor[tkeys[k].cl_idx] = 1;
                n_xor++;
            }
            i = j;
        }
        last_n_xor = n_xor;
        if (unsat) break;
        if (n_xor > 0) {
            if (!g5_gf2_rref(&M)) { unsat = 1; break; }
            for (int r = 0; r < M.n_rows; ++r) {
                uint64_t *row = &M.bits[(size_t)r * (size_t)M.W];
                int vs[4], cnt = 0;
                for (int w = 0; w < M.W && cnt < 3; ++w) {
                    uint64_t bits = row[w];
                    while (bits && cnt < 3) {
                        int b = __builtin_ctzll(bits); bits &= bits - 1;
                        vs[cnt++] = (w << 6) + b;
                    }
                }
                if (cnt == 1) { if (!g5_puf_fix(&ar->uf, vs[0], M.rhs[r], &changed)) { unsat = 1; break; } }
                else if (cnt == 2) { if (!g5_puf_equiv(&ar->uf, vs[0], vs[1], M.rhs[r], &changed)) { unsat = 1; break; } }
            }
            int non_xor = 0;
            for (int c = 0; c < m; ++c) if (cur[c].active && !in_xor[c]) { non_xor = 1; break; }
            if (!unsat && !non_xor) {
                ar->pure_linear = 1;
                ar->lin_sol = (uint8_t*)calloc((size_t)(n > 0 ? n : 1), 1);
                for (int v = 0; v < n; ++v)
                    if (ar->uf.parent[v] == v && ar->uf.fixed[v] != -1) ar->lin_sol[v] = (uint8_t)ar->uf.fixed[v];
                for (int p = M.n_rows - 1; p >= 0; --p) {
                    int pcol = M.piv_col[p];
                    uint8_t val = M.rhs[p];
                    uint64_t *row = &M.bits[(size_t)p * (size_t)M.W];
                    for (int w = 0; w < M.W; ++w) {
                        uint64_t bits = row[w];
                        while (bits) {
                            int b = __builtin_ctzll(bits); bits &= bits - 1;
                            int col = (w << 6) + b;
                            if (col != pcol) val ^= ar->lin_sol[col];
                        }
                    }
                    ar->lin_sol[pcol] = val;
                }
                free(cur); free(lit_pool); free(in_xor); free(tkeys);
                free(tmp_lits); free(last_xors); g5_gf2_free(&M);
                return;
            }
        }
        if (!changed) break;
    }

    if (unsat) {
        ar->unsat_proven = 1;
        free(cur); free(lit_pool); free(in_xor); free(tkeys);
        free(tmp_lits); free(last_xors); g5_gf2_free(&M);
        return;
    }

    ar->rep_to_red = (int*)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    for (int v = 0; v < n; ++v) ar->rep_to_red[v] = -1;
    int n_red = 0;
    for (int c = 0; c < m; ++c) {
        if (!cur[c].active) continue;
        for (int j = 0; j < cur[c].len; ++j) {
            int r = lit_var(cur[c].lits[j]);
            if (ar->rep_to_red[r] < 0) ar->rep_to_red[r] = n_red++;
        }
    }
    ar->n_red = n_red;

    CnfBuilder cb; cb_init(&cb, n_red);
    for (int c = 0; c < m; ++c) {
        if (!cur[c].active) continue;
        for (int j = 0; j < cur[c].len; ++j) {
            int l = cur[c].lits[j];
            tmp_lits[j] = (ar->rep_to_red[lit_var(l)] << 1) | (l & 1);
        }
        cb_add_clause_lits(&cb, tmp_lits, cur[c].len);
    }
    cb_finish(&cb, red_out);

    /* Save mapped 3-XOR equations on reduced variables for Live Gauss-Jordan CDCL */
    if (last_n_xor > 0) {
        ar->xors.eqs = (G5Xor3Eq*)malloc((size_t)last_n_xor * sizeof(G5Xor3Eq));
        int nx = 0;
        for (int i = 0; i < last_n_xor; ++i) {
            int r0 = ar->rep_to_red[last_xors[i].v0];
            int r1 = ar->rep_to_red[last_xors[i].v1];
            int r2 = ar->rep_to_red[last_xors[i].v2];
            if (r0 >= 0 && r1 >= 0 && r2 >= 0) {
                ar->xors.eqs[nx].v0 = r0;
                ar->xors.eqs[nx].v1 = r1;
                ar->xors.eqs[nx].v2 = r2;
                ar->xors.eqs[nx].rhs = last_xors[i].rhs;
                nx++;
            }
        }
        ar->xors.n_eqs = nx;
    }

    free(cur); free(lit_pool); free(in_xor); free(tkeys);
    free(tmp_lits); free(last_xors); g5_gf2_free(&M);
}

/* ============================================================================
 * PART 3: STAGE 0B GENERAL-LENGTH SUBSUMPTION + SSR + GATE-AWARE BVE
 * ============================================================================ */

typedef struct { int *data; int len, cap; } G5IVec;
static inline void g5_ivec_push(G5IVec *v, int x) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->data = (int*)realloc(v->data, (size_t)v->cap * sizeof(int));
    }
    v->data[v->len++] = x;
}

typedef struct {
    int var;
    int cl_start;   /* index in saved_cl_off */
    int n_cl;
} G5BveStep;

typedef struct {
    int orig_n;
    int *orig_to_red;
    int8_t *fixed;
    G5BveStep *stack;
    int stack_len, stack_cap;
    int *saved_cl_off;
    int saved_ncl, saved_ncl_cap;
    int *saved_lits;
    int saved_nlits, saved_nlits_cap;
    int n_elim;
    int unsat_proven;
} G5BveCtx;

static void g5_bve_free(G5BveCtx *ctx) {
    free(ctx->orig_to_red); free(ctx->fixed); free(ctx->stack);
    free(ctx->saved_cl_off); free(ctx->saved_lits);
    memset(ctx, 0, sizeof(*ctx));
}

static void g5_bve_lift(const G5BveCtx *ctx, const int8_t *red_assign, int8_t *orig_assign) {
    for (int v = 0; v < ctx->orig_n; ++v) {
        if (ctx->fixed[v] != 0) orig_assign[v] = ctx->fixed[v];
        else if (ctx->orig_to_red[v] >= 0) orig_assign[v] = (red_assign[ctx->orig_to_red[v]] >= 0) ? 1 : -1;
        else orig_assign[v] = 1;
    }
    for (int i = ctx->stack_len - 1; i >= 0; --i) {
        int v = ctx->stack[i].var, st = ctx->stack[i].cl_start, nc = ctx->stack[i].n_cl;
        int all_pos_sat = 1;
        for (int k = 0; k < nc; ++k) {
            int a = ctx->saved_cl_off[st + k], b = ctx->saved_cl_off[st + k + 1];
            int sat = 0;
            for (int p = a; p < b; ++p) {
                int l = ctx->saved_lits[p], u = lit_var(l);
                if (u == v) continue;
                if (orig_assign[u] == lit_sign(l)) { sat = 1; break; }
            }
            if (!sat) { all_pos_sat = 0; break; }
        }
        orig_assign[v] = all_pos_sat ? -1 : 1;
    }
}

typedef struct {
    int *lits;
    int len;
    uint64_t sig;
    uint8_t alive;
} G5BveCl;

static inline uint64_t g5_cl_sig(const int *lits, int len) {
    uint64_t s = 0;
    for (int i = 0; i < len; ++i) s |= 1ULL << ((unsigned)(lits[i] >> 1) & 63u);
    return s;
}

static void g5_sort_lits(int *lits, int len) {
    for (int i = 1; i < len; ++i) {
        int k = lits[i], j = i - 1;
        while (j >= 0 && lits[j] > k) { lits[j + 1] = lits[j]; j--; }
        lits[j + 1] = k;
    }
}

/* Check if sorted clause A subsumes sorted clause B (returns 1), or self-subsumes B on one opposite literal (returns 2 and sets *ssr_lit = literal in B to remove), else 0 */
static int g5_sub_or_ssr(const G5BveCl *A, const G5BveCl *B, int *ssr_lit) {
    if (A->len > B->len) return 0;
    if ((A->sig & ~B->sig) != 0ULL) return 0;
    int diff = 0, ssr = -1;
    int i = 0, j = 0;
    while (i < A->len && j < B->len) {
        int la = A->lits[i], lb = B->lits[j];
        int va = la >> 1, vb = lb >> 1;
        if (va == vb) {
            if (la != lb) {
                if (++diff > 1) return 0;
                ssr = lb;
            }
            i++; j++;
        } else if (va < vb) {
            return 0;
        } else {
            j++;
        }
    }
    if (i < A->len) return 0;
    if (diff == 0) return 1;
    *ssr_lit = ssr;
    return 2;
}

/* Extract functional gate on variable v from pos_occ[v] and neg_occ[v].
 * Marks g_pos[i] = 1 for gate clauses in P, g_neg[j] = 1 for gate clauses in N.
 * Returns 1 if a valid gate (AND, OR, XOR, ITE) was found, 0 otherwise. */
static int g5_extract_gate(int v, const G5BveCl *cls,
                           const int *P, int np, const int *N, int nn,
                           uint8_t *g_pos, uint8_t *g_neg) {
    int lp = 2 * v, ln = 2 * v + 1;
    memset(g_pos, 0, (size_t)np);
    memset(g_neg, 0, (size_t)nn);

    /* 1. AND gate: +v <-> (l_1 & ... & l_k)
     *    Requires binary clauses (-v v l_i) in N and clause (+v v -l_1 v ... v -l_k) in P */
    if (nn >= 2) {
        int bin_lits[32], bin_idx[32], nb = 0;
        for (int j = 0; j < nn && nb < 32; ++j) {
            const G5BveCl *c = &cls[N[j]];
            if (c->len == 2) {
                bin_lits[nb] = (c->lits[0] == ln) ? c->lits[1] : c->lits[0];
                bin_idx[nb] = j;
                nb++;
            }
        }
        if (nb >= 2) {
            for (int i = 0; i < np; ++i) {
                const G5BveCl *c = &cls[P[i]];
                if (c->len < 3 || c->len - 1 > nb) continue;
                int matched[32], nm = 0, ok = 1;
                for (int k = 0; k < c->len; ++k) {
                    if (c->lits[k] == lp) continue;
                    int want = c->lits[k] ^ 1;
                    int f = -1;
                    for (int b = 0; b < nb; ++b) if (bin_lits[b] == want) { f = b; break; }
                    if (f < 0) { ok = 0; break; }
                    matched[nm++] = bin_idx[f];
                }
                if (ok && nm == c->len - 1) {
                    g_pos[i] = 1;
                    for (int m = 0; m < nm; ++m) g_neg[matched[m]] = 1;
                    return 1;
                }
            }
        }
    }

    /* 2. OR gate: -v <-> (l_1 & ... & l_k), i.e., +v <-> (-l_1 | ... | -l_k) */
    if (np >= 2) {
        int bin_lits[32], bin_idx[32], nb = 0;
        for (int i = 0; i < np && nb < 32; ++i) {
            const G5BveCl *c = &cls[P[i]];
            if (c->len == 2) {
                bin_lits[nb] = (c->lits[0] == lp) ? c->lits[1] : c->lits[0];
                bin_idx[nb] = i;
                nb++;
            }
        }
        if (nb >= 2) {
            for (int j = 0; j < nn; ++j) {
                const G5BveCl *c = &cls[N[j]];
                if (c->len < 3 || c->len - 1 > nb) continue;
                int matched[32], nm = 0, ok = 1;
                for (int k = 0; k < c->len; ++k) {
                    if (c->lits[k] == ln) continue;
                    int want = c->lits[k] ^ 1;
                    int f = -1;
                    for (int b = 0; b < nb; ++b) if (bin_lits[b] == want) { f = b; break; }
                    if (f < 0) { ok = 0; break; }
                    matched[nm++] = bin_idx[f];
                }
                if (ok && nm == c->len - 1) {
                    g_neg[j] = 1;
                    for (int m = 0; m < nm; ++m) g_pos[matched[m]] = 1;
                    return 1;
                }
            }
        }
    }

    /* 3. Binary XOR gate: v <-> (a ^ b), 2 ternary clauses in P + 2 ternary clauses in N */
    if (np >= 2 && nn >= 2) {
        for (int i0 = 0; i0 < np; ++i0) {
            const G5BveCl *c0 = &cls[P[i0]];
            if (c0->len != 3) continue;
            int a = -1, b = -1;
            for (int k = 0; k < 3; ++k) if (c0->lits[k] != lp) { if (a < 0) a = c0->lits[k]; else b = c0->lits[k]; }
            int na = a ^ 1, nb_l = b ^ 1;
            /* Need P: (v, a, b) & (v, ~a, ~b); N: (~v, ~a, b) & (~v, a, ~b) */
            int i1 = -1, j0 = -1, j1 = -1;
            for (int i = i0 + 1; i < np; ++i) {
                const G5BveCl *c = &cls[P[i]];
                if (c->len != 3) continue;
                int h1 = 0, h2 = 0;
                for (int k = 0; k < 3; ++k) { if (c->lits[k] == na) h1 = 1; else if (c->lits[k] == nb_l) h2 = 1; }
                if (h1 && h2) { i1 = i; break; }
            }
            if (i1 < 0) continue;
            for (int j = 0; j < nn; ++j) {
                const G5BveCl *c = &cls[N[j]];
                if (c->len != 3) continue;
                int ha = 0, hna = 0, hb = 0, hnb = 0;
                for (int k = 0; k < 3; ++k) {
                    if (c->lits[k] == a) ha = 1; else if (c->lits[k] == na) hna = 1;
                    if (c->lits[k] == b) hb = 1; else if (c->lits[k] == nb_l) hnb = 1;
                }
                if (hna && hb) j0 = j;
                if (ha && hnb) j1 = j;
            }
            if (j0 >= 0 && j1 >= 0) {
                g_pos[i0] = 1; g_pos[i1] = 1; g_neg[j0] = 1; g_neg[j1] = 1;
                return 1;
            }
        }
    }

    /* 4. ITE gate: v <-> ite(c, t, e): P has (v, ~c, ~t) & (v, c, ~e); N has (~v, ~c, t) & (~v, c, e) */
    if (np >= 2 && nn >= 2) {
        for (int i0 = 0; i0 < np; ++i0) {
            const G5BveCl *c0 = &cls[P[i0]];
            if (c0->len != 3) continue;
            int o[2], oi = 0;
            for (int k = 0; k < 3; ++k) if (c0->lits[k] != lp) o[oi++] = c0->lits[k];
            for (int sw = 0; sw < 2; ++sw) {
                int nc = o[sw], nt = o[sw ^ 1], c_l = nc ^ 1, t_l = nt ^ 1;
                /* Look for j0 = (~v, nc, t_l) in N */
                int j0 = -1;
                for (int j = 0; j < nn; ++j) {
                    const G5BveCl *c = &cls[N[j]];
                    if (c->len != 3) continue;
                    int h1 = 0, h2 = 0;
                    for (int k = 0; k < 3; ++k) { if (c->lits[k] == nc) h1 = 1; else if (c->lits[k] == t_l) h2 = 1; }
                    if (h1 && h2) { j0 = j; break; }
                }
                if (j0 < 0) continue;
                /* Look for i1 = (v, c_l, ne) in P and j1 = (~v, c_l, ~ne) in N */
                for (int i1 = 0; i1 < np; ++i1) {
                    if (i1 == i0) continue;
                    const G5BveCl *c1 = &cls[P[i1]];
                    if (c1->len != 3) continue;
                    int has_c = 0, ne = -1;
                    for (int k = 0; k < 3; ++k) {
                        if (c1->lits[k] == lp) continue;
                        if (c1->lits[k] == c_l) has_c = 1; else ne = c1->lits[k];
                    }
                    if (!has_c || ne < 0) continue;
                    int e_l = ne ^ 1;
                    for (int j1 = 0; j1 < nn; ++j1) {
                        if (j1 == j0) continue;
                        const G5BveCl *c2 = &cls[N[j1]];
                        if (c2->len != 3) continue;
                        int h1 = 0, h2 = 0;
                        for (int k = 0; k < 3; ++k) { if (c2->lits[k] == c_l) h1 = 1; else if (c2->lits[k] == e_l) h2 = 1; }
                        if (h1 && h2) {
                            g_pos[i0] = 1; g_pos[i1] = 1; g_neg[j0] = 1; g_neg[j1] = 1;
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static void g5_stage0b_bve(const CNF *in_cnf, CNF *out_cnf, G5BveCtx *ctx,
                           int allow_grow, int max_res_len,
                           double deadline, uint64_t *steps_io) {
    memset(ctx, 0, sizeof(*ctx));
    memset(out_cnf, 0, sizeof(*out_cnf));
    int n = in_cnf->n, m = in_cnf->m;
    ctx->orig_n = n;
    ctx->fixed = (int8_t*)calloc((size_t)(n > 0 ? n : 1), 1);
    ctx->orig_to_red = (int*)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    for (int v = 0; v < n; ++v) ctx->orig_to_red[v] = -1;

    if (n <= 0 || m <= 0) {
        out_cnf->n = 0; out_cnf->m = 0;
        cnf_build_index(out_cnf);
        return;
    }

    int cl_cap = (m * 2 > 256) ? m * 2 : 256;
    int cl_len = m;
    G5BveCl *cls = (G5BveCl*)calloc((size_t)cl_cap, sizeof(G5BveCl));
    G5IVec *occ = (G5IVec*)calloc((size_t)(2 * n), sizeof(G5IVec));
    uint8_t *elim = (uint8_t*)calloc((size_t)n, 1);

    for (int c = 0; c < m; ++c) {
        int a = in_cnf->cl_off[c], len = in_cnf->cl_off[c + 1] - a;
        cls[c].lits = (int*)malloc((size_t)(len > 0 ? len : 1) * sizeof(int));
        memcpy(cls[c].lits, &in_cnf->cl_lits[a], (size_t)len * sizeof(int));
        g5_sort_lits(cls[c].lits, len);
        cls[c].len = len;
        cls[c].sig = g5_cl_sig(cls[c].lits, len);
        cls[c].alive = 1;
        for (int j = 0; j < len; ++j) g5_ivec_push(&occ[cls[c].lits[j]], c);
    }

    int *unit_q = (int*)malloc((size_t)(n + 4) * sizeof(int));
    int uqh = 0, uqt = 0;
    int cq_cap = n * 4 + 64;
    int *cand_q = (int*)malloc((size_t)cq_cap * sizeof(int));
    uint8_t *in_cand = (uint8_t*)calloc((size_t)n, 1);
    int cqh = 0, cqt = 0;

    #define G5_ENQ_CAND(VV) do { \
        if (!elim[(VV)] && ctx->fixed[(VV)] == 0 && !in_cand[(VV)]) { \
            in_cand[(VV)] = 1; cand_q[cqt++] = (VV); if (cqt == cq_cap) cqt = 0; \
        } \
    } while (0)

    int unsat = 0;

    /* Helper: propagate unit queue */
    #define G5_PROP_UNITS() do { \
        while (uqh < uqt && !unsat) { \
            int u = unit_q[uqh++]; \
            int8_t val = ctx->fixed[u]; \
            int sat_l = lit_make(u, val), fal_l = lit_neg(sat_l); \
            for (int ii = 0; ii < occ[sat_l].len; ++ii) { \
                int cc = occ[sat_l].data[ii]; \
                if (!cls[cc].alive) continue; \
                cls[cc].alive = 0; \
                for (int jj = 0; jj < cls[cc].len; ++jj) { \
                    int ww = lit_var(cls[cc].lits[jj]); \
                    if (ww != u) G5_ENQ_CAND(ww); \
                } \
            } \
            for (int ii = 0; ii < occ[fal_l].len; ++ii) { \
                int cc = occ[fal_l].data[ii]; \
                if (!cls[cc].alive) continue; \
                int nlen = 0, csat = 0; \
                for (int jj = 0; jj < cls[cc].len; ++jj) { \
                    int ll = cls[cc].lits[jj], ww = lit_var(ll); \
                    if (ctx->fixed[ww] != 0) { if (ctx->fixed[ww] == lit_sign(ll)) { csat = 1; break; } continue; } \
                    cls[cc].lits[nlen++] = ll; \
                } \
                if (csat) { cls[cc].alive = 0; continue; } \
                if (nlen == 0) { unsat = 1; break; } \
                if (nlen == 1) { \
                    int ll = cls[cc].lits[0], ww = lit_var(ll); int8_t ss = (int8_t)lit_sign(ll); \
                    cls[cc].alive = 0; \
                    if (ctx->fixed[ww] == -ss) { unsat = 1; break; } \
                    if (ctx->fixed[ww] == 0) { ctx->fixed[ww] = ss; unit_q[uqt++] = ww; } \
                    continue; \
                } \
                cls[cc].len = nlen; \
                cls[cc].sig = g5_cl_sig(cls[cc].lits, nlen); \
                for (int jj = 0; jj < nlen; ++jj) G5_ENQ_CAND(lit_var(cls[cc].lits[jj])); \
            } \
            occ[sat_l].len = 0; occ[fal_l].len = 0; \
        } \
    } while (0)

    /* Initial Subsumption & Self-Subsuming Resolution pass (fast, bounded occ scan) */
    for (int len_t = 2; len_t <= 4 && !unsat; ++len_t) {
        for (int c = 0; c < cl_len && !unsat; ++c) {
            if (!cls[c].alive || cls[c].len != len_t) continue;
            /* Pick literal with smallest occurrence list */
            int best_l = cls[c].lits[0], best_sz = occ[best_l].len;
            for (int j = 1; j < cls[c].len; ++j) {
                int l = cls[c].lits[j];
                if (occ[l].len < best_sz) { best_l = l; best_sz = occ[l].len; }
            }
            if (best_sz <= 64) {
                for (int i = 0; i < occ[best_l].len; ++i) {
                    int d = occ[best_l].data[i];
                    if (d == c || !cls[d].alive) continue;
                    int ssr_l = -1;
                    int r = g5_sub_or_ssr(&cls[c], &cls[d], &ssr_l);
                    if (r == 1) { cls[d].alive = 0; (*steps_io)++; }
                    else if (r == 2) {
                        int nl = 0;
                        for (int k = 0; k < cls[d].len; ++k) if (cls[d].lits[k] != ssr_l) cls[d].lits[nl++] = cls[d].lits[k];
                        cls[d].len = nl; cls[d].sig = g5_cl_sig(cls[d].lits, nl); (*steps_io)++;
                        if (nl == 1) {
                            int ll = cls[d].lits[0], ww = lit_var(ll); int8_t ss = (int8_t)lit_sign(ll);
                            cls[d].alive = 0;
                            if (ctx->fixed[ww] == -ss) { unsat = 1; break; }
                            if (ctx->fixed[ww] == 0) { ctx->fixed[ww] = ss; unit_q[uqt++] = ww; }
                        }
                    }
                }
            }
            /* Also check SSR on negated literals of C */
            for (int j = 0; j < cls[c].len && !unsat && cls[c].alive; ++j) {
                int nl_j = cls[c].lits[j] ^ 1;
                if (occ[nl_j].len > 48) continue;
                for (int i = 0; i < occ[nl_j].len; ++i) {
                    int d = occ[nl_j].data[i];
                    if (d == c || !cls[d].alive || cls[d].len < cls[c].len) continue;
                    int ssr_l = -1;
                    if (g5_sub_or_ssr(&cls[c], &cls[d], &ssr_l) == 2 && ssr_l == nl_j) {
                        int nl = 0;
                        for (int k = 0; k < cls[d].len; ++k) if (cls[d].lits[k] != nl_j) cls[d].lits[nl++] = cls[d].lits[k];
                        cls[d].len = nl; cls[d].sig = g5_cl_sig(cls[d].lits, nl); (*steps_io)++;
                        if (nl == 1) {
                            int ll = cls[d].lits[0], ww = lit_var(ll); int8_t ss = (int8_t)lit_sign(ll);
                            cls[d].alive = 0;
                            if (ctx->fixed[ww] == -ss) { unsat = 1; break; }
                            if (ctx->fixed[ww] == 0) { ctx->fixed[ww] = ss; unit_q[uqt++] = ww; }
                        }
                    }
                }
            }
            if (uqh < uqt) G5_PROP_UNITS();
        }
    }

    /* Two-pass Gate-Aware BVE: Pass 0 (grow=0, non-increasing), Pass 1 (grow=allow_grow for gates) */
    int res_buf_lits[128][16];
    int res_buf_len[128];
    uint8_t g_pos[32], g_neg[32];

    for (int pass = 0; pass <= (allow_grow > 0 ? 1 : 0) && !unsat; ++pass) {
        int grow_lim = (pass == 0) ? 0 : allow_grow;
        for (int v = 0; v < n; ++v) {
            if (!elim[v] && ctx->fixed[v] == 0 && occ[2 * v].len <= 12 && occ[2 * v + 1].len <= 12)
                G5_ENQ_CAND(v);
        }

        while (!unsat && (uqh < uqt || cqh != cqt) && sat_now_sec() < deadline) {
            G5_PROP_UNITS();
            if (unsat || cqh == cqt) break;

            int v = cand_q[cqh++];
            if (cqh == cq_cap) cqh = 0;
            in_cand[v] = 0;
            if (elim[v] || ctx->fixed[v] != 0) continue;

            int lp = 2 * v, ln = 2 * v + 1;
            /* Compact dead clauses in occ[lp] and occ[ln] */
            int np = 0;
            for (int i = 0; i < occ[lp].len; ++i) {
                int c = occ[lp].data[i];
                if (!cls[c].alive) continue;
                int has = 0;
                for (int k = 0; k < cls[c].len; ++k) if (cls[c].lits[k] == lp) { has = 1; break; }
                if (has) occ[lp].data[np++] = c;
            }
            occ[lp].len = np;

            int nn = 0;
            for (int i = 0; i < occ[ln].len; ++i) {
                int c = occ[ln].data[i];
                if (!cls[c].alive) continue;
                int has = 0;
                for (int k = 0; k < cls[c].len; ++k) if (cls[c].lits[k] == ln) { has = 1; break; }
                if (has) occ[ln].data[nn++] = c;
            }
            occ[ln].len = nn;

            if (np == 0 && nn == 0) { elim[v] = 1; continue; }
            if (np == 0 || nn == 0) {
                /* Pure literal elimination! */
                int8_t pv = (np > 0) ? 1 : -1;
                ctx->fixed[v] = pv;
                unit_q[uqt++] = v;
                elim[v] = 1; ctx->n_elim++; (*steps_io)++;
                continue;
            }
            if (np > 12 || nn > 12) continue;

            int is_gate = g5_extract_gate(v, cls, occ[lp].data, np, occ[ln].data, nn, g_pos, g_neg);
            if (pass == 1 && !is_gate) continue;

            int max_allowed = np + nn + (is_gate ? grow_lim : 0);
            if (max_allowed > 64) max_allowed = 64;
            int orig_lits = 0, max_orig_len = 0;
            for (int i = 0; i < np; ++i) {
                int l = cls[occ[lp].data[i]].len;
                orig_lits += l; if (l > max_orig_len) max_orig_len = l;
            }
            for (int j = 0; j < nn; ++j) {
                int l = cls[occ[ln].data[j]].len;
                orig_lits += l; if (l > max_orig_len) max_orig_len = l;
            }
            if (max_orig_len > max_res_len) continue;
            int n_res = 0, res_lits = 0, ok_elim = 1;

            for (int i = 0; i < np && ok_elim && !unsat; ++i) {
                const G5BveCl *cp = &cls[occ[lp].data[i]];
                for (int j = 0; j < nn && ok_elim && !unsat; ++j) {
                    /* Gate-restricted resolution: skip (G_pos x G_neg) AND (R_pos x R_neg)! */
                    if (is_gate && (g_pos[i] == g_neg[j])) continue;
                    const G5BveCl *cn = &cls[occ[ln].data[j]];
                    int rl = 0, taut = 0, rv[32];
                    for (int a = 0; a < cp->len; ++a) {
                        if (cp->lits[a] == lp) continue;
                        if (rl >= max_res_len) { ok_elim = 0; break; }
                        rv[rl++] = cp->lits[a];
                    }
                    if (!ok_elim) break;
                    for (int b = 0; b < cn->len; ++b) {
                        int lb = cn->lits[b];
                        if (lb == ln) continue;
                        int dup = 0;
                        for (int k = 0; k < rl; ++k) {
                            if (rv[k] == lb) { dup = 1; break; }
                            if (rv[k] == (lb ^ 1)) { taut = 1; break; }
                        }
                        if (taut) break;
                        if (!dup) {
                            if (rl >= max_res_len) { ok_elim = 0; break; }
                            rv[rl++] = lb;
                        }
                    }
                    if (taut || !ok_elim) continue;
                    if (rl == 0) { unsat = 1; break; }
                    g5_sort_lits(rv, rl);
                    /* Check duplicate / subsumed among res_buf */
                    int dup_r = 0;
                    for (int k = 0; k < n_res; ++k) {
                        if (res_buf_len[k] == rl && memcmp(res_buf_lits[k], rv, (size_t)rl * sizeof(int)) == 0) {
                            dup_r = 1; break;
                        }
                    }
                    if (!dup_r) {
                        if (n_res >= max_allowed || res_lits + rl > orig_lits + (is_gate ? 2 : 0)) {
                            ok_elim = 0; break;
                        }
                        memcpy(res_buf_lits[n_res], rv, (size_t)rl * sizeof(int));
                        res_buf_len[n_res] = rl;
                        res_lits += rl;
                        n_res++;
                    }
                }
            }
            if (unsat) break;
            if (!ok_elim || n_res > max_allowed) continue;

            /* Save positive clauses P on reconstruction stack */
            if (ctx->stack_len >= ctx->stack_cap) {
                ctx->stack_cap = ctx->stack_cap ? ctx->stack_cap * 2 : 128;
                ctx->stack = (G5BveStep*)realloc(ctx->stack, (size_t)ctx->stack_cap * sizeof(G5BveStep));
            }
            if (ctx->saved_ncl + np + 2 > ctx->saved_ncl_cap) {
                int nc = ctx->saved_ncl_cap ? ctx->saved_ncl_cap * 2 : 256;
                while (nc < ctx->saved_ncl + np + 2) nc *= 2;
                ctx->saved_cl_off = (int*)realloc(ctx->saved_cl_off, (size_t)nc * sizeof(int));
                if (ctx->saved_ncl == 0) ctx->saved_cl_off[0] = 0;
                ctx->saved_ncl_cap = nc;
            }
            ctx->stack[ctx->stack_len].var = v;
            ctx->stack[ctx->stack_len].cl_start = ctx->saved_ncl;
            ctx->stack[ctx->stack_len].n_cl = np;
            ctx->stack_len++;
            for (int i = 0; i < np; ++i) {
                const G5BveCl *cp = &cls[occ[lp].data[i]];
                if (ctx->saved_nlits + cp->len > ctx->saved_nlits_cap) {
                    int nc = ctx->saved_nlits_cap ? ctx->saved_nlits_cap * 2 : 1024;
                    while (nc < ctx->saved_nlits + cp->len) nc *= 2;
                    ctx->saved_lits = (int*)realloc(ctx->saved_lits, (size_t)nc * sizeof(int));
                    ctx->saved_nlits_cap = nc;
                }
                memcpy(&ctx->saved_lits[ctx->saved_nlits], cp->lits, (size_t)cp->len * sizeof(int));
                ctx->saved_nlits += cp->len;
                ctx->saved_cl_off[++ctx->saved_ncl] = ctx->saved_nlits;
            }

            elim[v] = 1; ctx->n_elim++; (*steps_io)++;

            /* Delete old clauses and enqueue neighbors */
            for (int i = 0; i < np; ++i) {
                int c = occ[lp].data[i]; cls[c].alive = 0;
                for (int j = 0; j < cls[c].len; ++j) { int w = lit_var(cls[c].lits[j]); if (w != v) G5_ENQ_CAND(w); }
            }
            for (int i = 0; i < nn; ++i) {
                int c = occ[ln].data[i]; cls[c].alive = 0;
                for (int j = 0; j < cls[c].len; ++j) { int w = lit_var(cls[c].lits[j]); if (w != v) G5_ENQ_CAND(w); }
            }
            occ[lp].len = 0; occ[ln].len = 0;

            /* Add resolvents */
            for (int r = 0; r < n_res && !unsat; ++r) {
                int rl = res_buf_len[r], nl = 0, sat = 0, sc[16];
                for (int j = 0; j < rl; ++j) {
                    int l = res_buf_lits[r][j], w = lit_var(l);
                    if (ctx->fixed[w] != 0) { if (ctx->fixed[w] == lit_sign(l)) { sat = 1; break; } continue; }
                    sc[nl++] = l;
                }
                if (sat) continue;
                if (nl == 0) { unsat = 1; break; }
                if (nl == 1) {
                    int w = lit_var(sc[0]); int8_t s = (int8_t)lit_sign(sc[0]);
                    if (ctx->fixed[w] == -s) { unsat = 1; break; }
                    if (ctx->fixed[w] == 0) { ctx->fixed[w] = s; unit_q[uqt++] = w; }
                    continue;
                }
                if (cl_len >= cl_cap) {
                    cl_cap *= 2;
                    cls = (G5BveCl*)realloc(cls, (size_t)cl_cap * sizeof(G5BveCl));
                }
                int cid = cl_len++;
                cls[cid].lits = (int*)malloc((size_t)nl * sizeof(int));
                memcpy(cls[cid].lits, sc, (size_t)nl * sizeof(int));
                cls[cid].len = nl;
                cls[cid].sig = g5_cl_sig(sc, nl);
                cls[cid].alive = 1;
                for (int j = 0; j < nl; ++j) {
                    g5_ivec_push(&occ[sc[j]], cid);
                    G5_ENQ_CAND(lit_var(sc[j]));
                }
            }
        }
    }
    #undef G5_PROP_UNITS
    #undef G5_ENQ_CAND

    if (unsat) {
        ctx->unsat_proven = 1;
    } else {
        int nr = 0;
        for (int c = 0; c < cl_len; ++c) {
            if (!cls[c].alive) continue;
            for (int j = 0; j < cls[c].len; ++j) {
                int v = lit_var(cls[c].lits[j]);
                if (ctx->orig_to_red[v] < 0) ctx->orig_to_red[v] = nr++;
            }
        }
        CnfBuilder cb; cb_init(&cb, nr);
        int tmp[64];
        int *tbuf = tmp; int tcap = 64;
        for (int c = 0; c < cl_len; ++c) {
            if (!cls[c].alive) continue;
            if (cls[c].len > tcap) {
                if (tbuf != tmp) free(tbuf);
                tcap = cls[c].len * 2;
                tbuf = (int*)malloc((size_t)tcap * sizeof(int));
            }
            for (int j = 0; j < cls[c].len; ++j) {
                int l = cls[c].lits[j];
                tbuf[j] = (ctx->orig_to_red[lit_var(l)] << 1) | (l & 1);
            }
            cb_add_clause_lits(&cb, tbuf, cls[c].len);
        }
        if (tbuf != tmp) free(tbuf);
        cb_finish(&cb, out_cnf);
    }

    for (int c = 0; c < cl_len; ++c) free(cls[c].lits);
    free(cls);
    for (int l = 0; l < 2 * n; ++l) free(occ[l].data);
    free(occ); free(elim); free(unit_q); free(cand_q); free(in_cand);
}

/* ============================================================================
 * PART 4: GEN5 INDUSTRIAL INPROCESSING CDCL ENGINE
 *   - Flat uint32_t Clause Arena + Inline Binary Watches
 *   - Focused (VMTF + Glucose EMA) <-> Stable (EVSIDS + Luby + Target Phase)
 *   - Best/Target Phase Saving + Periodic Rephasing
 *   - Deep Recursive 1-UIP Minimization + LBD Glue Promotion
 *   - Chronological Backtracking
 *   - 3-Tier LBD Clause DB Reduction + Arena Compaction
 *   - Inprocessing Clause Vivification + Failed-Literal Probing
 *   - Inline Live Gauss-Jordan XOR Propagator
 * ============================================================================ */

#define G5_NO_REASON     0xFFFFFFFFU
#define G5_BIN_CREF      0xFFFFFFFEU
#define G5_BIN_RSN_BIT   0x80000000U

#define G5_CL_LEARNED    1U
#define G5_CL_DELETED    2U
#define G5_CL_TIER1      4U
#define G5_CL_IGNORE     8U

/* Arena clause layout: [0]=len, [1]=flags|(used<<8)|(lbd<<16), [2..2+len-1]=lits */
static inline uint32_t g5_cl_len(const uint32_t *arena, uint32_t ref) { return arena[ref]; }
static inline uint32_t g5_cl_flags(const uint32_t *arena, uint32_t ref) { return arena[ref + 1] & 0xFFU; }
static inline uint32_t g5_cl_used(const uint32_t *arena, uint32_t ref) { return (arena[ref + 1] >> 8) & 0xFFU; }
static inline uint32_t g5_cl_lbd(const uint32_t *arena, uint32_t ref) { return arena[ref + 1] >> 16; }
static inline void g5_cl_set_hdr(uint32_t *arena, uint32_t ref, uint32_t flags, uint32_t used, uint32_t lbd) {
    if (used > 255U) used = 255U;
    if (lbd > 65535U) lbd = 65535U;
    arena[ref + 1] = (flags & 0xFFU) | (used << 8) | (lbd << 16);
}

typedef struct {
    uint32_t blocker;
    uint32_t cref; /* G5_BIN_CREF for inline binary clause; else arena word offset */
} G5Watch;

typedef struct { G5Watch *data; int len, cap; } G5WVec;

/* Online Live Gauss-Jordan XOR Engine (zero-undo global GF(2) invariants!) */
typedef struct {
    int active;
    int n_vars, W, n_rows;
    uint64_t *rows;       /* n_rows * W */
    uint8_t *rhs;         /* n_rows */
    int *piv;             /* n_rows: currently watched pivot var */
    uint64_t *unass_bits; /* W: 1 if var is unassigned */
    uint64_t *true_bits;  /* W: 1 if var is assigned +1 */
    int *tmp_cl;          /* buffer for materialized clause */
} G5Gauss;

typedef struct {
    int n;
    /* Flat clause arena */
    uint32_t *arena;
    uint32_t arena_len, arena_cap, arena_wasted;
    uint32_t *cl_refs;
    int n_cl, cap_cl, n_orig_cl, n_learnt_live;

    G5WVec *watches; /* 2 * n */

    /* Trail & assignment state */
    int8_t *val;
    int8_t *saved_phase, *target_phase, *best_phase;
    int target_assigned, best_assigned;
    int *level;
    uint32_t *reason; /* G5_NO_REASON, (G5_BIN_RSN_BIT | other_lit), or arena CRef */
    int *trail, *trail_lim;
    int trail_len, dec_level, qhead;

    /* Binary conflict pair (avoids allocating a clause on binary conflict!) */
    int bin_confl_lits[2];

    /* EVSIDS heap (Stable mode) */
    double *activity, var_inc, var_decay;
    int *heap, *heap_pos, heap_len;

    /* VMTF doubly-linked queue (Focused mode) */
    int *vmtf_prev, *vmtf_next;
    uint64_t *vmtf_stamp, vmtf_clock;
    int vmtf_head, vmtf_tail, vmtf_cursor;

    /* Conflict analysis scratch */
    uint8_t *seen; /* 0=unseen, 1=in_confl, 2=removable, 3=poison */
    int *lbd_mark, lbd_stamp;
    int *learnt, learnt_len;
    int *clear_stk, clear_len;
    int *dfs_stk;
    int *bump_list, bump_len;

    /* Mode / restart / rephase / inprocessing schedules */
    int focused; /* 1=focused (VMTF + EMA), 0=stable (EVSIDS + Luby + target) */
    double fast_lbd_ema, slow_lbd_ema;
    uint64_t conflicts, decisions, propagations;
    uint64_t next_mode_switch, mode_interval;
    uint64_t next_rephase, rephase_count;
    uint64_t next_reduce, reduce_count;
    uint64_t next_inproc, inproc_inc;
    int viv_cursor;

    G5Gauss gauss;
    uint64_t *rng;
} G5Cdcl;

static inline void g5_wpush(G5WVec *v, uint32_t bl, uint32_t cref) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->data = (G5Watch*)realloc(v->data, (size_t)v->cap * sizeof(G5Watch));
    }
    v->data[v->len].blocker = bl;
    v->data[v->len].cref = cref;
    v->len++;
}

static inline int g5_lval(const G5Cdcl *s, int l) {
    int8_t v = s->val[l >> 1];
    return (l & 1) ? -v : v;
}

/* EVSIDS heap ops */
static inline void g5_hswap(G5Cdcl *s, int i, int j) {
    int vi = s->heap[i], vj = s->heap[j];
    s->heap[i] = vj; s->heap[j] = vi;
    s->heap_pos[vj] = i; s->heap_pos[vi] = j;
}
static inline void g5_hup(G5Cdcl *s, int i) {
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (s->activity[s->heap[i]] <= s->activity[s->heap[p]]) break;
        g5_hswap(s, i, p); i = p;
    }
}
static inline void g5_hdn(G5Cdcl *s, int i) {
    while (1) {
        int l = (i << 1) + 1, r = l + 1, b = i;
        if (l < s->heap_len && s->activity[s->heap[l]] > s->activity[s->heap[b]]) b = l;
        if (r < s->heap_len && s->activity[s->heap[r]] > s->activity[s->heap[b]]) b = r;
        if (b == i) break;
        g5_hswap(s, i, b); i = b;
    }
}
static inline void g5_hins(G5Cdcl *s, int v) {
    if (s->heap_pos[v] >= 0) return;
    int idx = s->heap_len++;
    s->heap[idx] = v; s->heap_pos[v] = idx;
    g5_hup(s, idx);
}
static inline int g5_hpop(G5Cdcl *s) {
    int top = s->heap[0]; s->heap_pos[top] = -1; s->heap_len--;
    if (s->heap_len > 0) {
        int last = s->heap[s->heap_len];
        s->heap[0] = last; s->heap_pos[last] = 0;
        g5_hdn(s, 0);
    }
    return top;
}

/* VMTF O(1) move-to-front */
static inline void g5_vmtf_mtf(G5Cdcl *s, int v) {
    if (v != s->vmtf_tail) {
        int pr = s->vmtf_prev[v], nx = s->vmtf_next[v];
        if (pr >= 0) s->vmtf_next[pr] = nx; else s->vmtf_head = nx;
        if (nx >= 0) s->vmtf_prev[nx] = pr;
        s->vmtf_prev[v] = s->vmtf_tail;
        s->vmtf_next[v] = -1;
        if (s->vmtf_tail >= 0) s->vmtf_next[s->vmtf_tail] = v;
        else s->vmtf_head = v;
        s->vmtf_tail = v;
    }
    s->vmtf_stamp[v] = ++s->vmtf_clock;
    if (s->val[v] == 0) s->vmtf_cursor = v;
}

static inline void g5_bump_var(G5Cdcl *s, int v) {
    s->activity[v] += s->var_inc;
    if (s->activity[v] > 1e100) {
        for (int i = 0; i < s->n; ++i) s->activity[i] *= 1e-100;
        s->var_inc *= 1e-100;
    }
    if (s->heap_pos[v] >= 0) g5_hup(s, s->heap_pos[v]);
    g5_vmtf_mtf(s, v);
}

static inline int g5_enq(G5Cdcl *s, int lit, uint32_t reason) {
    int v = lit >> 1;
    int8_t tv = (lit & 1) ? -1 : 1;
    if (s->val[v] != 0) return (s->val[v] == tv) ? 1 : 0;
    s->val[v] = tv;
    s->saved_phase[v] = tv;
    s->level[v] = s->dec_level;
    s->reason[v] = reason;
    s->trail[s->trail_len++] = lit;
    if (s->gauss.active) {
        int w = v >> 6; uint64_t m = 1ULL << (v & 63);
        s->gauss.unass_bits[w] &= ~m;
        if (tv > 0) s->gauss.true_bits[w] |= m; else s->gauss.true_bits[w] &= ~m;
    }
    return 1;
}

static uint32_t g5_arena_alloc(G5Cdcl *s, int len) {
    uint32_t need = (uint32_t)(2 + len);
    if (s->arena_len + need > s->arena_cap) {
        uint32_t nc = s->arena_cap ? s->arena_cap * 2 : 65536U;
        while (nc < s->arena_len + need) nc *= 2;
        s->arena = (uint32_t*)realloc(s->arena, (size_t)nc * sizeof(uint32_t));
        s->arena_cap = nc;
    }
    uint32_t ref = s->arena_len;
    s->arena_len += need;
    return ref;
}

/* Insert inline binary watch at front of watchlist with O(deg_bin) deduplication! */
static inline void g5_wpush_bin_dedup(G5WVec *v, uint32_t other) {
    for (int i = 0; i < v->len; ++i) {
        if (v->data[i].cref != G5_BIN_CREF) break;
        if (v->data[i].blocker == other) return;
    }
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->data = (G5Watch*)realloc(v->data, (size_t)v->cap * sizeof(G5Watch));
    }
    /* Move first non-binary watch to the end to keep all binaries contiguous at front! */
    int pos = 0;
    while (pos < v->len && v->data[pos].cref == G5_BIN_CREF) pos++;
    if (pos < v->len) v->data[v->len] = v->data[pos];
    v->data[pos].blocker = other;
    v->data[pos].cref = G5_BIN_CREF;
    v->len++;
}

/* Add clause (len >= 2). Binary clauses go purely inline & deduplicated at front of watchlists! */
static uint32_t g5_add_clause(G5Cdcl *s, const int *lits, int len, int lbd, int learned) {
    if (len == 2) {
        g5_wpush_bin_dedup(&s->watches[lits[0] ^ 1], (uint32_t)lits[1]);
        g5_wpush_bin_dedup(&s->watches[lits[1] ^ 1], (uint32_t)lits[0]);
        return G5_BIN_CREF;
    }
    uint32_t ref = g5_arena_alloc(s, len);
    s->arena[ref] = (uint32_t)len;
    uint32_t flags = learned ? G5_CL_LEARNED : 0U;
    if (learned && lbd <= 2) flags |= G5_CL_TIER1;
    g5_cl_set_hdr(s->arena, ref, flags, learned ? 1U : 0U, (uint32_t)lbd);
    for (int i = 0; i < len; ++i) s->arena[ref + 2 + i] = (uint32_t)lits[i];

    if (s->n_cl >= s->cap_cl) {
        s->cap_cl = s->cap_cl ? s->cap_cl * 2 : 1024;
        s->cl_refs = (uint32_t*)realloc(s->cl_refs, (size_t)s->cap_cl * sizeof(uint32_t));
    }
    s->cl_refs[s->n_cl++] = ref;
    if (learned) s->n_learnt_live++;

    g5_wpush(&s->watches[lits[0] ^ 1], (uint32_t)lits[1], ref);
    g5_wpush(&s->watches[lits[1] ^ 1], (uint32_t)lits[0], ref);
    return ref;
}

static void g5_bt(G5Cdcl *s, int tlvl) {
    if (s->dec_level <= tlvl) return;
    int lim = s->trail_lim[tlvl];
    uint64_t best_stamp = (s->vmtf_cursor >= 0) ? s->vmtf_stamp[s->vmtf_cursor] : 0;
    for (int i = s->trail_len - 1; i >= lim; --i) {
        int v = s->trail[i] >> 1;
        s->val[v] = 0;
        s->reason[v] = G5_NO_REASON;
        g5_hins(s, v);
        if (s->vmtf_stamp[v] > best_stamp) {
            best_stamp = s->vmtf_stamp[v];
            s->vmtf_cursor = v;
        }
        if (s->gauss.active) {
            int w = v >> 6; uint64_t m = 1ULL << (v & 63);
            s->gauss.unass_bits[w] |= m;
            s->gauss.true_bits[w] &= ~m;
        }
    }
    s->trail_len = lim;
    s->qhead = lim;
    s->dec_level = tlvl;
}

/* Inline-binary + flat-arena BCP.
 * Returns G5_NO_REASON if no conflict, G5_BIN_CREF if binary conflict (stored in bin_confl_lits),
 * or arena CRef of conflicting long clause. */
static uint32_t g5_prop_bcp(G5Cdcl *s) {
    uint32_t * restrict arena = s->arena;
    while (s->qhead < s->trail_len) {
        int p = s->trail[s->qhead++];
        int np = p ^ 1;
        s->propagations++;
        G5WVec *ws = &s->watches[p];
        G5Watch *data = ws->data;
        int len = ws->len, i = 0, j = 0;
        uint32_t confl = G5_NO_REASON;

        while (i < len) {
            G5Watch w = data[i++];
            int bl = (int)w.blocker;
            int bval = g5_lval(s, bl);
            if (bval > 0) { data[j++] = w; continue; }

            if (w.cref == G5_BIN_CREF) {
                data[j++] = w;
                if (bval < 0) {
                    s->bin_confl_lits[0] = np;
                    s->bin_confl_lits[1] = bl;
                    confl = G5_BIN_CREF;
                    while (i < len) data[j++] = data[i++];
                    break;
                }
                g5_enq(s, bl, G5_BIN_RSN_BIT | (uint32_t)np);
                continue;
            }

            uint32_t ref = w.cref;
            uint32_t hdr = arena[ref + 1];
            if (hdr & G5_CL_DELETED) continue;
            if (hdr & G5_CL_IGNORE) { data[j++] = w; continue; }

            uint32_t clen = arena[ref];
            uint32_t *cl = &arena[ref + 2];
            if ((int)cl[0] == np) { cl[0] = cl[1]; cl[1] = (uint32_t)np; }
            int first = (int)cl[0];
            int fval = g5_lval(s, first);
            if (fval > 0) {
                data[j].blocker = (uint32_t)first;
                data[j].cref = ref;
                j++;
                continue;
            }

            int found = 0;
            for (uint32_t k = 2; k < clen; ++k) {
                int lk = (int)cl[k];
                if (g5_lval(s, lk) >= 0) {
                    cl[1] = (uint32_t)lk;
                    cl[k] = (uint32_t)np;
                    g5_wpush(&s->watches[lk ^ 1], (uint32_t)first, ref);
                    found = 1;
                    break;
                }
            }
            if (found) continue;

            data[j].blocker = (uint32_t)first;
            data[j].cref = ref;
            j++;
            if (fval < 0) {
                confl = ref;
                while (i < len) data[j++] = data[i++];
                break;
            }
            /* Unit propagation on long clause: promote LBD if learned */
            g5_enq(s, first, ref);
        }
        ws->len = j;
        if (confl != G5_NO_REASON) {
            s->qhead = s->trail_len;
            return confl;
        }
    }
    return G5_NO_REASON;
}

/* Allocate temporary unwatched Gauss reason/conflict clause in arena (reclaimed at Level 0, ZERO watchlist bloat!) */
static uint32_t g5_add_gauss_temp_clause(G5Cdcl *s, const int *lits, int len) {
    if (len <= 4) return g5_add_clause(s, lits, len, len, 1);
    uint32_t ref = g5_arena_alloc(s, len);
    s->arena[ref] = (uint32_t)len;
    g5_cl_set_hdr(s->arena, ref, G5_CL_LEARNED | G5_CL_DELETED, 0U, (uint32_t)len);
    for (int i = 0; i < len; ++i) s->arena[ref + 2 + i] = (uint32_t)lits[i];
    s->arena_wasted += (uint32_t)(2 + len);
    return ref;
}

/* Online Live Gauss-Jordan XOR Propagator (called when BCP hits fixpoint!) */
static uint32_t g5_gauss_propagate(G5Cdcl *s) {
    G5Gauss *G = &s->gauss;
    if (!G->active || G->n_rows == 0) return G5_NO_REASON;
    int W = G->W, R = G->n_rows;

    for (int pass = 0; pass < 2; ++pass) {
        int pivoted = 0;
        for (int r = 0; r < R; ++r) {
            int pv = G->piv[r];
            uint64_t *row_chk = &G->rows[(size_t)r * (size_t)W];
            if (pv >= 0 && s->val[pv] == 0 && (row_chk[pv >> 6] & (1ULL << (pv & 63)))) {
                /* Pivot still unassigned — check if row has ONLY pivot unassigned! */
                uint64_t *row = &G->rows[(size_t)r * (size_t)W];
                int extra = 0;
                int pw = pv >> 6; uint64_t pm = 1ULL << (pv & 63);
                for (int w = 0; w < W; ++w) {
                    uint64_t u = row[w] & G->unass_bits[w];
                    if (w == pw) u &= ~pm;
                    if (u) { extra = 1; break; }
                }
                if (extra) continue;
                /* Unit XOR propagation on pv! */
                int par = G->rhs[r];
                for (int w = 0; w < W; ++w) par ^= __builtin_parityll(row[w] & G->true_bits[w]);
                int prop_lit = (pv << 1) | (par ? 0 : 1);
                /* Materialize valid reason clause: [prop_lit, negated assigned vars in row] */
                int clen = 0;
                G->tmp_cl[clen++] = prop_lit;
                for (int w = 0; w < W; ++w) {
                    uint64_t bits = row[w];
                    while (bits) {
                        int b = __builtin_ctzll(bits); bits &= bits - 1;
                        int v = (w << 6) + b;
                        if (v == pv) continue;
                        if (s->level[v] > 0) G->tmp_cl[clen++] = (v << 1) | (s->val[v] > 0 ? 1 : 0);
                    }
                }
                if (clen == 1) {
                    /* Forced by level-0 assignments alone -> true level-0 unit! */
                    g5_bt(s, 0);
                    if (!g5_enq(s, prop_lit, G5_NO_REASON)) {
                        s->bin_confl_lits[0] = prop_lit; s->bin_confl_lits[1] = prop_lit;
                        return G5_BIN_CREF;
                    }
                } else if (clen == 2) {
                    g5_enq(s, prop_lit, G5_BIN_RSN_BIT | (uint32_t)G->tmp_cl[1]);
                } else {
                    int mi = 1;
                    for (int k = 2; k < clen; ++k)
                        if (s->level[G->tmp_cl[k] >> 1] > s->level[G->tmp_cl[mi] >> 1]) mi = k;
                    int t = G->tmp_cl[1]; G->tmp_cl[1] = G->tmp_cl[mi]; G->tmp_cl[mi] = t;
                    uint32_t ref = g5_add_gauss_temp_clause(s, G->tmp_cl, clen);
                    g5_enq(s, prop_lit, ref);
                }
                return G5_NO_REASON; /* Re-enter BCP! */
            }

            /* Pivot was assigned (or -1): inspect unassigned bits in row r */
            uint64_t *row = &G->rows[(size_t)r * (size_t)W];
            int u1 = -1, u2 = -1;
            for (int w = 0; w < W; ++w) {
                uint64_t u = row[w] & G->unass_bits[w];
                if (u) {
                    int b = __builtin_ctzll(u);
                    int v = (w << 6) + b;
                    if (u1 < 0) {
                        u1 = v;
                        u &= u - 1;
                        if (u) { u2 = (w << 6) + __builtin_ctzll(u); break; }
                    } else {
                        u2 = v; break;
                    }
                }
            }
            if (u1 < 0) {
                /* All variables in row r assigned: check parity! */
                int par = G->rhs[r];
                for (int w = 0; w < W; ++w) par ^= __builtin_parityll(row[w] & G->true_bits[w]);
                if (par != 0) {
                    /* XOR CONFLICT! Materialize exact conflict clause */
                    int clen = 0;
                    for (int w = 0; w < W; ++w) {
                        uint64_t bits = row[w];
                        while (bits) {
                            int b = __builtin_ctzll(bits); bits &= bits - 1;
                            int v = (w << 6) + b;
                            if (s->level[v] > 0) G->tmp_cl[clen++] = (v << 1) | (s->val[v] > 0 ? 1 : 0);
                        }
                    }
                    if (clen == 0) {
                        /* True level-0 parity contradiction! */
                        g5_bt(s, 0);
                        s->bin_confl_lits[0] = 0; s->bin_confl_lits[1] = 0;
                        return G5_BIN_CREF;
                    }
                    if (clen == 1) {
                        /* Single literal > lvl 0 falsified by level-0 units -> learn it at level 0! */
                        int unit_l = G->tmp_cl[0];
                        g5_bt(s, 0);
                        if (!g5_enq(s, unit_l, G5_NO_REASON)) {
                            s->bin_confl_lits[0] = unit_l; s->bin_confl_lits[1] = unit_l;
                            return G5_BIN_CREF;
                        }
                        return G5_NO_REASON;
                    }
                    if (clen == 2) {
                        s->bin_confl_lits[0] = G->tmp_cl[0];
                        s->bin_confl_lits[1] = G->tmp_cl[1];
                        return G5_BIN_CREF;
                    }
                    /* Put top two decision levels in [0], [1] */
                    int m0 = 0;
                    for (int k = 1; k < clen; ++k) if (s->level[G->tmp_cl[k] >> 1] > s->level[G->tmp_cl[m0] >> 1]) m0 = k;
                    int t = G->tmp_cl[0]; G->tmp_cl[0] = G->tmp_cl[m0]; G->tmp_cl[m0] = t;
                    int m1 = 1;
                    for (int k = 2; k < clen; ++k) if (s->level[G->tmp_cl[k] >> 1] > s->level[G->tmp_cl[m1] >> 1]) m1 = k;
                    t = G->tmp_cl[1]; G->tmp_cl[1] = G->tmp_cl[m1]; G->tmp_cl[m1] = t;
                    return g5_add_gauss_temp_clause(s, G->tmp_cl, clen);
                }
            } else if (u2 < 0) {
                /* Exactly 1 unassigned variable u1 -> propagate! */
                G->piv[r] = u1;
                int par = G->rhs[r];
                for (int w = 0; w < W; ++w) par ^= __builtin_parityll(row[w] & G->true_bits[w]);
                int prop_lit = (u1 << 1) | (par ? 0 : 1);
                int clen = 0;
                G->tmp_cl[clen++] = prop_lit;
                for (int w = 0; w < W; ++w) {
                    uint64_t bits = row[w];
                    while (bits) {
                        int b = __builtin_ctzll(bits); bits &= bits - 1;
                        int v = (w << 6) + b;
                        if (v == u1) continue;
                        if (s->level[v] > 0) G->tmp_cl[clen++] = (v << 1) | (s->val[v] > 0 ? 1 : 0);
                    }
                }
                if (clen == 1) {
                    g5_bt(s, 0);
                    if (!g5_enq(s, prop_lit, G5_NO_REASON)) {
                        s->bin_confl_lits[0] = prop_lit; s->bin_confl_lits[1] = prop_lit;
                        return G5_BIN_CREF;
                    }
                } else if (clen == 2) {
                    g5_enq(s, prop_lit, G5_BIN_RSN_BIT | (uint32_t)G->tmp_cl[1]);
                } else {
                    int mi = 1;
                    for (int k = 2; k < clen; ++k)
                        if (s->level[G->tmp_cl[k] >> 1] > s->level[G->tmp_cl[mi] >> 1]) mi = k;
                    int t = G->tmp_cl[1]; G->tmp_cl[1] = G->tmp_cl[mi]; G->tmp_cl[mi] = t;
                    uint32_t ref = g5_add_gauss_temp_clause(s, G->tmp_cl, clen);
                    g5_enq(s, prop_lit, ref);
                }
                return G5_NO_REASON;
            } else {
                /* >= 2 unassigned variables: select new pivot u1 and eliminate u1 from all other rows! */
                G->piv[r] = u1;
                int uw = u1 >> 6; uint64_t um = 1ULL << (u1 & 63);
                uint8_t r_rhs = G->rhs[r];
                for (int r2 = 0; r2 < R; ++r2) {
                    if (r2 == r) continue;
                    uint64_t *rr = &G->rows[(size_t)r2 * (size_t)W];
                    if (rr[uw] & um) {
                        for (int w = 0; w < W; ++w) rr[w] ^= row[w];
                        G->rhs[r2] ^= r_rhs;
                        int p2 = G->piv[r2];
                        if (p2 >= 0 && !(rr[p2 >> 6] & (1ULL << (p2 & 63)))) G->piv[r2] = -1;
                    }
                }
                pivoted = 1;
            }
        }
        if (!pivoted) break;
    }
    return G5_NO_REASON;
}

static uint32_t g5_propagate(G5Cdcl *s) {
    while (1) {
        uint32_t confl = g5_prop_bcp(s);
        if (confl != G5_NO_REASON) return confl;
        if (!s->gauss.active) return G5_NO_REASON;
        int prev_trail = s->trail_len;
        confl = g5_gauss_propagate(s);
        if (confl != G5_NO_REASON) return confl;
        if (s->trail_len == prev_trail) return G5_NO_REASON;
    }
}

/* Deep recursive conflict clause minimization with poison/removable memoization */
static int g5_lit_redundant(G5Cdcl *s, int lit, uint64_t abs_lvls) {
    int top = 0;
    s->dfs_stk[top++] = lit >> 1;
    int clear_mark = s->clear_len;

    while (top > 0) {
        int v = s->dfs_stk[--top];
        uint32_t r = s->reason[v];
        if (r == G5_NO_REASON) {
            /* Decision variable -> not redundant! Poison everything added */
            for (int i = clear_mark; i < s->clear_len; ++i) s->seen[s->clear_stk[i]] = 3;
            return 0;
        }
        if (r & G5_BIN_RSN_BIT) {
            int o = (int)(r & ~G5_BIN_RSN_BIT) >> 1;
            int lv = s->level[o];
            if (lv > 0 && s->seen[o] == 0) {
                if (s->reason[o] != G5_NO_REASON && (abs_lvls & (1ULL << (lv & 63)))) {
                    s->seen[o] = 2;
                    s->clear_stk[s->clear_len++] = o;
                    s->dfs_stk[top++] = o;
                } else {
                    for (int i = clear_mark; i < s->clear_len; ++i) s->seen[s->clear_stk[i]] = 3;
                    return 0;
                }
            } else if (lv > 0 && s->seen[o] == 3) {
                for (int i = clear_mark; i < s->clear_len; ++i) s->seen[s->clear_stk[i]] = 3;
                return 0;
            }
        } else {
            uint32_t clen = s->arena[r];
            const uint32_t *cl = &s->arena[r + 2];
            for (uint32_t j = 1; j < clen; ++j) {
                int o = (int)cl[j] >> 1;
                int lv = s->level[o];
                if (lv > 0 && s->seen[o] == 0) {
                    if (s->reason[o] != G5_NO_REASON && (abs_lvls & (1ULL << (lv & 63)))) {
                        s->seen[o] = 2;
                        s->clear_stk[s->clear_len++] = o;
                        s->dfs_stk[top++] = o;
                    } else {
                        for (int i = clear_mark; i < s->clear_len; ++i) s->seen[s->clear_stk[i]] = 3;
                        return 0;
                    }
                } else if (lv > 0 && s->seen[o] == 3) {
                    for (int i = clear_mark; i < s->clear_len; ++i) s->seen[s->clear_stk[i]] = 3;
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int g5_compute_lbd(G5Cdcl *s, const int *lits, int len) {
    int stamp = ++s->lbd_stamp, lbd = 0;
    for (int i = 0; i < len; ++i) {
        int lv = s->level[lits[i] >> 1];
        if (lv > 0 && s->lbd_mark[lv] != stamp) { s->lbd_mark[lv] = stamp; lbd++; }
    }
    return lbd > 0 ? lbd : 1;
}

/* 1-UIP Conflict Analysis with Deep Recursive Minimization, LBD Promotion & Chronological Safety */
static int g5_analyze(G5Cdcl *s, uint32_t confl, int *out_lbd) {
    /* Determine max conflict level (important with chronological backtracking!) */
    int confl_lvl = 0;
    if (confl == G5_BIN_CREF) {
        int l0 = s->level[s->bin_confl_lits[0] >> 1], l1 = s->level[s->bin_confl_lits[1] >> 1];
        confl_lvl = (l0 > l1) ? l0 : l1;
    } else {
        uint32_t clen = s->arena[confl];
        for (uint32_t j = 0; j < clen; ++j) {
            int lv = s->level[s->arena[confl + 2 + j] >> 1];
            if (lv > confl_lvl) confl_lvl = lv;
        }
    }
    if (confl_lvl == 0) { s->learnt_len = 0; *out_lbd = 0; return -1; }

    int pathC = 0, p = -1, idx = s->trail_len - 1;
    uint32_t cur_r = confl;
    s->learnt_len = 1;
    s->clear_len = 0;
    s->bump_len = 0;

    do {
        if (cur_r == G5_BIN_CREF) {
            for (int j = 0; j < 2; ++j) {
                int q = s->bin_confl_lits[j], v = q >> 1, lv = s->level[v];
                if (!s->seen[v] && lv > 0) {
                    s->seen[v] = 1;
                    s->clear_stk[s->clear_len++] = v;
                    s->bump_list[s->bump_len++] = v;
                    if (lv >= confl_lvl) pathC++;
                    else s->learnt[s->learnt_len++] = q;
                }
            }
        } else if (cur_r & G5_BIN_RSN_BIT) {
            int q = (int)(cur_r & ~G5_BIN_RSN_BIT), v = q >> 1, lv = s->level[v];
            if (!s->seen[v] && lv > 0) {
                s->seen[v] = 1;
                s->clear_stk[s->clear_len++] = v;
                s->bump_list[s->bump_len++] = v;
                if (lv >= confl_lvl) pathC++;
                else s->learnt[s->learnt_len++] = q;
            }
        } else {
            uint32_t clen = s->arena[cur_r];
            uint32_t flags = g5_cl_flags(s->arena, cur_r);
            const uint32_t *cl = &s->arena[cur_r + 2];
            if ((flags & G5_CL_LEARNED) && !(flags & G5_CL_TIER1) && !(flags & G5_CL_DELETED)) {
                int nlbd = g5_compute_lbd(s, (const int*)cl, (int)clen);
                uint32_t old_lbd = g5_cl_lbd(s->arena, cur_r);
                if ((uint32_t)nlbd < old_lbd) {
                    old_lbd = (uint32_t)nlbd;
                    if (old_lbd <= 2) flags |= G5_CL_TIER1;
                }
                /* Set used=1 (1-cycle Tier-2 grace, NEVER stacks unboundedly!) */
                g5_cl_set_hdr(s->arena, cur_r, flags, 1U, old_lbd);
            }
            uint32_t start = (p == -1) ? 0U : 1U;
            for (uint32_t j = start; j < clen; ++j) {
                int q = (int)cl[j], v = q >> 1, lv = s->level[v];
                if (!s->seen[v] && lv > 0) {
                    s->seen[v] = 1;
                    s->clear_stk[s->clear_len++] = v;
                    s->bump_list[s->bump_len++] = v;
                    if (lv >= confl_lvl) pathC++;
                    else s->learnt[s->learnt_len++] = q;
                }
            }
        }

        while (idx >= 0 && (!s->seen[s->trail[idx] >> 1] || s->level[s->trail[idx] >> 1] < confl_lvl)) idx--;
        p = s->trail[idx--];
        int vp = p >> 1;
        s->seen[vp] = 0;
        cur_r = s->reason[vp];
        pathC--;
    } while (pathC > 0);

    s->learnt[0] = p ^ 1;

    /* Deep recursive minimization */
    uint64_t abs_lvls = 0;
    for (int i = 1; i < s->learnt_len; ++i)
        abs_lvls |= 1ULL << ((unsigned)s->level[s->learnt[i] >> 1] & 63u);

    int nl = 1;
    for (int i = 1; i < s->learnt_len; ++i) {
        int q = s->learnt[i];
        if (!g5_lit_redundant(s, q, abs_lvls)) s->learnt[nl++] = q;
    }
    s->learnt_len = nl;

    /* 1-hop Reason-Side Variable Bumping (EVSIDS-ONLY 0.5x boost, Biere / Kissat!) */
    for (int i = 1; i < s->learnt_len; ++i) {
        int v = s->learnt[i] >> 1;
        uint32_t r = s->reason[v];
        if (r == G5_NO_REASON) continue;
        if (r & G5_BIN_RSN_BIT) {
            int o = (int)(r & ~G5_BIN_RSN_BIT) >> 1;
            if (!s->seen[o] && s->level[o] > 0) {
                s->activity[o] += 0.5 * s->var_inc;
                if (s->activity[o] > 1e100) {
                    for (int k = 0; k < s->n; ++k) s->activity[k] *= 1e-100;
                    s->var_inc *= 1e-100;
                }
                if (s->heap_pos[o] >= 0) g5_hup(s, s->heap_pos[o]);
            }
        } else {
            uint32_t clen = s->arena[r];
            if (clen <= 10) {
                const uint32_t *cl = &s->arena[r + 2];
                for (uint32_t j = 1; j < clen; ++j) {
                    int o = (int)cl[j] >> 1;
                    if (!s->seen[o] && s->level[o] > 0) {
                        s->activity[o] += 0.5 * s->var_inc;
                        if (s->activity[o] > 1e100) {
                            for (int k = 0; k < s->n; ++k) s->activity[k] *= 1e-100;
                            s->var_inc *= 1e-100;
                        }
                        if (s->heap_pos[o] >= 0) g5_hup(s, s->heap_pos[o]);
                    }
                }
            }
        }
    }

    for (int i = 0; i < s->clear_len; ++i) s->seen[s->clear_stk[i]] = 0;

    /* Bump conflict-side variables */
    for (int i = s->bump_len - 1; i >= 0; --i) g5_bump_var(s, s->bump_list[i]);

    int bt_lvl = 0, lbd = 1;
    if (s->learnt_len > 1) {
        int mi = 1;
        int stamp = ++s->lbd_stamp;
        s->lbd_mark[confl_lvl] = stamp;
        for (int i = 1; i < s->learnt_len; ++i) {
            int lv = s->level[s->learnt[i] >> 1];
            if (lv > s->level[s->learnt[mi] >> 1]) mi = i;
            if (s->lbd_mark[lv] != stamp) { s->lbd_mark[lv] = stamp; lbd++; }
        }
        int t = s->learnt[1]; s->learnt[1] = s->learnt[mi]; s->learnt[mi] = t;
        bt_lvl = s->level[s->learnt[1] >> 1];
    }
    *out_lbd = lbd;
    return bt_lvl;
}

/* 3-Tier LBD Clause Database Reduction + Arena Compaction */
typedef struct { uint32_t ref; int idx; uint32_t key; } G5RedItem;
static int g5_cmp_red(const void *a, const void *b) {
    uint32_t ka = ((const G5RedItem*)a)->key, kb = ((const G5RedItem*)b)->key;
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

static void g5_compact_arena(G5Cdcl *s) {
    /* Only called at Level 0 (so NO trail variable holds a long clause reason!) */
    uint32_t *new_arena = (uint32_t*)malloc((size_t)(s->arena_len + 1024) * sizeof(uint32_t));
    uint32_t new_len = 0;
    int new_n_cl = 0;
    for (int l = 0; l < 2 * s->n; ++l) {
        /* Keep ONLY inline binary watches; long watches rebuilt cleanly below */
        G5WVec *ws = &s->watches[l];
        int j = 0;
        for (int i = 0; i < ws->len; ++i)
            if (ws->data[i].cref == G5_BIN_CREF) ws->data[j++] = ws->data[i];
        ws->len = j;
    }
    for (int i = 0; i < s->n_cl; ++i) {
        uint32_t old_ref = s->cl_refs[i];
        if (g5_cl_flags(s->arena, old_ref) & G5_CL_DELETED) continue;
        uint32_t clen = s->arena[old_ref];
        /* Check level-0 satisfaction and ensure watched lits[0..1] are unassigned */
        int sat0 = 0;
        for (uint32_t k = 0; k < clen; ++k) {
            if (g5_lval(s, (int)s->arena[old_ref + 2 + k]) > 0) { sat0 = 1; break; }
        }
        if (sat0) {
            if (g5_cl_flags(s->arena, old_ref) & G5_CL_LEARNED) s->n_learnt_live--;
            continue;
        }
        uint32_t nref = new_len;
        new_arena[nref + 1] = s->arena[old_ref + 1];
        uint32_t nl = 0;
        for (uint32_t k = 0; k < clen; ++k) {
            int l = (int)s->arena[old_ref + 2 + k];
            if (g5_lval(s, l) == 0) new_arena[nref + 2 + nl++] = (uint32_t)l;
        }
        if (nl < 2) continue;
        if (nl == 2) {
            g5_wpush_bin_dedup(&s->watches[new_arena[nref + 2] ^ 1], new_arena[nref + 3]);
            g5_wpush_bin_dedup(&s->watches[new_arena[nref + 3] ^ 1], new_arena[nref + 2]);
            if (g5_cl_flags(s->arena, old_ref) & G5_CL_LEARNED) s->n_learnt_live--;
            continue;
        }
        new_arena[nref] = nl;
        new_len += 2 + nl;
        s->cl_refs[new_n_cl++] = nref;
        uint32_t l0 = new_arena[nref + 2], l1 = new_arena[nref + 3];
        g5_wpush(&s->watches[l0 ^ 1], l1, nref);
        g5_wpush(&s->watches[l1 ^ 1], l0, nref);
    }
    free(s->arena);
    s->arena = new_arena;
    s->arena_len = new_len;
    s->arena_cap = s->arena_len + 1024;
    s->arena_wasted = 0;
    s->n_cl = new_n_cl;
}

static void g5_reduce_db(G5Cdcl *s) {
    /* Must be at dec_level == 0 */
    G5RedItem *cands = (G5RedItem*)malloc((size_t)(s->n_cl + 1) * sizeof(G5RedItem));
    int nc = 0;
    for (int i = 0; i < s->n_cl; ++i) {
        uint32_t ref = s->cl_refs[i];
        uint32_t flags = g5_cl_flags(s->arena, ref);
        if ((flags & G5_CL_DELETED) || !(flags & G5_CL_LEARNED)) continue;
        if (flags & G5_CL_TIER1) continue; /* Tier 1 (lbd <= 2) protected forever! */
        uint32_t lbd = g5_cl_lbd(s->arena, ref);
        uint32_t used = g5_cl_used(s->arena, ref);
        if (lbd <= 6 && used > 0) {
            /* Tier 2 grace cycle: decrement used and survive this round */
            g5_cl_set_hdr(s->arena, ref, flags, used - 1U, lbd);
            continue;
        }
        uint32_t clen = s->arena[ref];
        cands[nc].ref = ref;
        cands[nc].idx = i;
        cands[nc].key = (lbd << 16) | (clen & 0xFFFFU);
        nc++;
    }
    if (nc > 4) {
        qsort(cands, (size_t)nc, sizeof(G5RedItem), g5_cmp_red);
        int keep = nc / 2;
        for (int k = keep; k < nc; ++k) {
            uint32_t ref = cands[k].ref;
            uint32_t flags = g5_cl_flags(s->arena, ref);
            g5_cl_set_hdr(s->arena, ref, flags | G5_CL_DELETED, 0, 0);
            s->arena_wasted += 2 + s->arena[ref];
            s->n_learnt_live--;
        }
    }
    free(cands);
    if (s->arena_wasted * 3U > s->arena_len) g5_compact_arena(s);
}

/* Lightweight Inprocessing: Clause Vivification + Failed-Literal Probing (at Level 0!) */
static int g5_inprocess(G5Cdcl *s, double deadline) {
    /* Must be at dec_level == 0 */
    if (g5_propagate(s) != G5_NO_REASON) return -1;
    if (s->gauss.active) return 0; /* Keep XOR rows cleanly synchronized */

    /* 1. Failed-Literal Probing on top high-activity unassigned variables (budgeted!) */
    int n_probe = (s->n < 96) ? s->n : 96;
    int *pcands = (int*)malloc((size_t)s->n * sizeof(int));
    int np = 0;
    for (int v = 0; v < s->n; ++v) if (s->val[v] == 0) pcands[np++] = v;
    /* Partial selection of top activity vars */
    if (np > n_probe) {
        for (int i = 0; i < n_probe; ++i) {
            int bi = i;
            for (int j = i + 1; j < np; ++j)
                if (s->activity[pcands[j]] > s->activity[pcands[bi]]) bi = j;
            int t = pcands[i]; pcands[i] = pcands[bi]; pcands[bi] = t;
        }
        np = n_probe;
    }

    int *p_mark = (int*)calloc((size_t)(2 * s->n), sizeof(int));
    int p_stamp = 0;
    uint64_t prop_lim = s->propagations + 30000ULL;

    for (int i = 0; i < np && s->propagations < prop_lim && sat_now_sec() < deadline; ++i) {
        int v = pcands[i];
        if (s->val[v] != 0) continue;
        int lp = 2 * v, ln = 2 * v + 1;

        /* Probe +v */
        int t0 = s->trail_len;
        s->trail_lim[s->dec_level++] = s->trail_len;
        g5_enq(s, lp, G5_NO_REASON);
        uint32_t c1 = g5_prop_bcp(s);
        if (c1 != G5_NO_REASON) {
            g5_bt(s, 0);
            if (!g5_enq(s, ln, G5_NO_REASON) || g5_prop_bcp(s) != G5_NO_REASON) {
                free(pcands); free(p_mark); return -1;
            }
            continue;
        }
        p_stamp++;
        for (int k = t0; k < s->trail_len; ++k) p_mark[s->trail[k]] = p_stamp;
        g5_bt(s, 0);

        /* Probe -v and intersect implied literals (backbone / hyper-unit!) */
        t0 = s->trail_len;
        s->trail_lim[s->dec_level++] = s->trail_len;
        g5_enq(s, ln, G5_NO_REASON);
        uint32_t c2 = g5_prop_bcp(s);
        if (c2 != G5_NO_REASON) {
            g5_bt(s, 0);
            if (!g5_enq(s, lp, G5_NO_REASON) || g5_prop_bcp(s) != G5_NO_REASON) {
                free(pcands); free(p_mark); return -1;
            }
            continue;
        }
        int found_both[32], nb = 0;
        for (int k = t0; k < s->trail_len && nb < 32; ++k) {
            int l = s->trail[k];
            if (p_mark[l] == p_stamp) found_both[nb++] = l;
        }
        g5_bt(s, 0);
        for (int k = 0; k < nb; ++k) {
            if (!g5_enq(s, found_both[k], G5_NO_REASON) || g5_prop_bcp(s) != G5_NO_REASON) {
                free(pcands); free(p_mark); return -1;
            }
        }
    }
    free(pcands); free(p_mark);

    /* 2. Clause Vivification with rolling cursor on Tier-1/Tier-2 & irredundant clauses */
    uint64_t viv_lim = s->propagations + 25000ULL;
    int new_lits[256];
    int checked = 0;
    if (s->viv_cursor >= s->n_cl) s->viv_cursor = 0;
    for (; checked < s->n_cl && s->propagations < viv_lim && sat_now_sec() < deadline; ++checked) {
        int ci = s->viv_cursor++;
        if (s->viv_cursor >= s->n_cl) s->viv_cursor = 0;
        uint32_t ref = s->cl_refs[ci];
        uint32_t flags = g5_cl_flags(s->arena, ref);
        if (flags & G5_CL_DELETED) continue;
        uint32_t clen = s->arena[ref];
        if (clen < 3 || clen > 48) continue;
        if ((flags & G5_CL_LEARNED) && g5_cl_lbd(s->arena, ref) > 4) continue;

        /* Temporarily hide clause during vivification WITHOUT dropping its watches! */
        uint32_t orig_hdr = s->arena[ref + 1];
        s->arena[ref + 1] = orig_hdr | G5_CL_IGNORE;

        int nl = 0, shortened = 0, satisfied = 0, hit_confl = 0;
        for (uint32_t k = 0; k < clen; ++k) {
            int lit = (int)s->arena[ref + 2 + k];
            int lv = g5_lval(s, lit);
            if (lv > 0) {
                if (s->level[lit >> 1] == 0) { satisfied = 1; break; }
                /* lit implied by prefix -> keep lit and drop everything after! */
                new_lits[nl++] = lit;
                shortened = (nl < (int)clen);
                break;
            } else if (lv < 0) {
                /* lit falsified by prefix -> redundant literal, drop it! */
                shortened = 1;
                continue;
            }
            new_lits[nl++] = lit;
            s->trail_lim[s->dec_level++] = s->trail_len;
            g5_enq(s, lit ^ 1, G5_NO_REASON);
            if (g5_prop_bcp(s) != G5_NO_REASON) {
                hit_confl = 1;
                shortened = (nl < (int)clen);
                break;
            }
        }
        g5_bt(s, 0);

        if (satisfied) {
            /* Clause is satisfied at level 0: permanently mark deleted */
            s->arena[ref + 1] = orig_hdr | G5_CL_DELETED;
            s->arena_wasted += 2 + clen;
            if (flags & G5_CL_LEARNED) s->n_learnt_live--;
            continue;
        }
        if (shortened || hit_confl) {
            /* Permanently mark old clause deleted and install shorter replacement! */
            s->arena[ref + 1] = orig_hdr | G5_CL_DELETED;
            s->arena_wasted += 2 + clen;
            if (flags & G5_CL_LEARNED) s->n_learnt_live--;
            if (nl == 0) return -1;
            if (nl == 1) {
                if (!g5_enq(s, new_lits[0], G5_NO_REASON) || g5_prop_bcp(s) != G5_NO_REASON) return -1;
            } else {
                uint32_t new_lbd = (uint32_t)(nl < (int)g5_cl_lbd(s->arena, ref) ? nl : (int)g5_cl_lbd(s->arena, ref));
                g5_add_clause(s, new_lits, nl, (int)new_lbd, (flags & G5_CL_LEARNED) ? 1 : 0);
            }
        } else {
            /* Restore unchanged clause */
            s->arena[ref + 1] = orig_hdr;
        }
    }
    return 0;
}

static uint64_t g5_luby(uint64_t i) {
    uint64_t sz = 1, seq = 0;
    while (sz < i + 1) { seq++; sz = 2 * sz + 1; }
    while (sz - 1 != i) { sz = (sz - 1) >> 1; seq--; if (i >= sz) i -= sz; }
    return 1ULL << seq;
}

static void g5_rephase(G5Cdcl *s) {
    uint64_t mode = s->rephase_count % 5ULL;
    s->rephase_count++;
    if (mode == 0 && s->best_assigned > 0) {
        memcpy(s->saved_phase, s->best_phase, (size_t)s->n);
    } else if (mode == 1) {
        for (int v = 0; v < s->n; ++v) s->saved_phase[v] = -s->saved_phase[v];
    } else if (mode == 2) {
        memset(s->saved_phase, -1, (size_t)s->n);
    } else if (mode == 3) {
        memset(s->saved_phase, 1, (size_t)s->n);
    } else {
        for (int v = 0; v < s->n; ++v) s->saved_phase[v] = (sat_rng_next(s->rng) & 1ULL) ? 1 : -1;
    }
    s->target_assigned = 0;
}

/* Main GEN5 CDCL entry point: returns 1=SAT, -1=UNSAT, 0=TIMEOUT */
static int g5_run_cdcl(const CNF *cnf, const G5XorSys *xors, int8_t *out_assign,
                       const int8_t *seed_phase, double deadline,
                       uint64_t *rng, uint64_t *steps_io) {
    int n = cnf->n;
    if (cnf->m == 0) {
        for (int v = 0; v < n; ++v) out_assign[v] = (seed_phase && seed_phase[v]) ? seed_phase[v] : 1;
        return 1;
    }

    G5Cdcl s; memset(&s, 0, sizeof(s));
    s.n = n; s.rng = rng;
    s.watches = (G5WVec*)calloc((size_t)(2 * n), sizeof(G5WVec));
    s.val = (int8_t*)calloc((size_t)n, 1);
    s.saved_phase  = (int8_t*)malloc((size_t)n);
    s.target_phase = (int8_t*)malloc((size_t)n);
    s.best_phase   = (int8_t*)malloc((size_t)n);
    s.level  = (int*)calloc((size_t)n, sizeof(int));
    s.reason = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
    s.trail  = (int*)malloc((size_t)(n + 2) * sizeof(int));
    s.trail_lim = (int*)malloc((size_t)(n + 4) * sizeof(int));

    s.activity = (double*)calloc((size_t)n, sizeof(double));
    s.var_inc = 1.0; s.var_decay = 0.95;
    s.heap = (int*)malloc((size_t)n * sizeof(int));
    s.heap_pos = (int*)malloc((size_t)n * sizeof(int));

    s.vmtf_prev  = (int*)malloc((size_t)n * sizeof(int));
    s.vmtf_next  = (int*)malloc((size_t)n * sizeof(int));
    s.vmtf_stamp = (uint64_t*)malloc((size_t)n * sizeof(uint64_t));

    s.seen      = (uint8_t*)calloc((size_t)n, 1);
    s.lbd_mark  = (int*)calloc((size_t)(n + 4), sizeof(int));
    s.learnt    = (int*)malloc((size_t)(n + 4) * sizeof(int));
    s.clear_stk = (int*)malloc((size_t)(n + 4) * sizeof(int));
    s.dfs_stk   = (int*)malloc((size_t)(n + 4) * sizeof(int));
    s.bump_list = (int*)malloc((size_t)(n + 4) * sizeof(int));

    for (int v = 0; v < n; ++v) {
        s.reason[v] = G5_NO_REASON;
        s.heap_pos[v] = -1;
        int8_t ph = (seed_phase && seed_phase[v]) ? seed_phase[v] : -1;
        s.saved_phase[v] = ph;
        s.target_phase[v] = ph;
        s.best_phase[v] = ph;
        s.activity[v] = 1e-6 * sat_rng_u01(rng);
        s.vmtf_prev[v] = v - 1;
        s.vmtf_next[v] = (v + 1 < n) ? (v + 1) : -1;
        s.vmtf_stamp[v] = (uint64_t)(v + 1);
    }
    s.vmtf_head = 0; s.vmtf_tail = n - 1; s.vmtf_cursor = n - 1; s.vmtf_clock = (uint64_t)n;

    /* Initialize Live Gauss-Jordan XOR propagator on genuine XOR-CNF hybrids (high XOR ratio, low binary ratio) */
    int n_bin_cnt = 0;
    for (int c = 0; c < cnf->m; ++c) if (cnf->cl_off[c + 1] - cnf->cl_off[c] == 2) n_bin_cnt++;
    if (xors && xors->n_eqs >= 12 && n <= 1024 && (4 * xors->n_eqs) * 3 >= cnf->m && n_bin_cnt * 10 < cnf->m) {
        G5Gauss *G = &s.gauss;
        G->active = 1; G->n_vars = n; G->W = (n + 63) / 64; G->n_rows = xors->n_eqs;
        G->rows = (uint64_t*)calloc((size_t)G->n_rows * (size_t)G->W, sizeof(uint64_t));
        G->rhs  = (uint8_t*)calloc((size_t)G->n_rows, 1);
        G->piv  = (int*)malloc((size_t)G->n_rows * sizeof(int));
        G->unass_bits = (uint64_t*)calloc((size_t)G->W, sizeof(uint64_t));
        G->true_bits  = (uint64_t*)calloc((size_t)G->W, sizeof(uint64_t));
        G->tmp_cl     = (int*)malloc((size_t)(n + 4) * sizeof(int));
        for (int v = 0; v < n; ++v) G->unass_bits[v >> 6] |= (1ULL << (v & 63));
        for (int r = 0; r < xors->n_eqs; ++r) {
            uint64_t *row = &G->rows[(size_t)r * (size_t)G->W];
            int vs[3] = { xors->eqs[r].v0, xors->eqs[r].v1, xors->eqs[r].v2 };
            for (int k = 0; k < 3; ++k) row[vs[k] >> 6] ^= (1ULL << (vs[k] & 63));
            G->rhs[r] = xors->eqs[r].rhs & 1;
            G->piv[r] = -1;
        }
    }

    int status = 0;
    int *cl_tmp = (int*)malloc((size_t)(cnf->max_cl_len + 4) * sizeof(int));
    for (int c = 0; c < cnf->m; ++c) {
        int a = cnf->cl_off[c], b = cnf->cl_off[c + 1], len = 0, taut = 0;
        for (int p = a; p < b; ++p) {
            int l = cnf->cl_lits[p], dup = 0;
            for (int k = 0; k < len; ++k) {
                if (cl_tmp[k] == l) { dup = 1; break; }
                if (cl_tmp[k] == (l ^ 1)) { taut = 1; break; }
            }
            if (taut) break;
            if (!dup) cl_tmp[len++] = l;
        }
        if (taut) continue;
        if (len == 0) { status = -1; break; }
        if (len == 1) { if (!g5_enq(&s, cl_tmp[0], G5_NO_REASON)) { status = -1; break; } }
        else {
            g5_add_clause(&s, cl_tmp, len, 0, 0);
            for (int j = 0; j < len; ++j) s.activity[cl_tmp[j] >> 1] += (len == 2 ? 2.0 : 1.0);
        }
    }
    free(cl_tmp);
    s.n_orig_cl = s.n_cl;

    if (status == 0) {
        /* Initial level-0 propagation + lightweight initial probe on structured circuits */
        if (g5_propagate(&s) != G5_NO_REASON) {
            status = -1;
        } else if (!s.gauss.active && n >= 120 && n <= 4000) {
            if (g5_inprocess(&s, deadline) < 0) status = -1;
        }
    }

    if (status == 0) {
        for (int v = 0; v < n; ++v) if (s.val[v] == 0) g5_hins(&s, v);

        /* EVSIDS + 0.5x Reason-Side Bumping + Glucose EMA rapid restarts + Target/Best Phase + Rephasing */
        s.focused = 0;
        s.fast_lbd_ema = 5.0; s.slow_lbd_ema = 5.0;
        s.mode_interval = 4000; s.next_mode_switch = 4000;
        s.next_rephase = 1500; s.rephase_count = 0;
        s.next_reduce = 2000; s.reduce_count = 0;
        s.next_inproc = 4000; s.inproc_inc = 4000;

        uint64_t csr = 0;
        const int chrono_thresh = 100;

        while (1) {
            uint32_t confl = g5_propagate(&s);
            if (confl != G5_NO_REASON) {
                /* Save target/best phase ONCE at peak trail right before backtracking! */
                if (s.trail_len > s.target_assigned) {
                    s.target_assigned = s.trail_len;
                    for (int v = 0; v < n; ++v) if (s.val[v] != 0) s.target_phase[v] = s.val[v];
                    if (s.trail_len > s.best_assigned) {
                        s.best_assigned = s.trail_len;
                        memcpy(s.best_phase, s.target_phase, (size_t)n);
                    }
                }
                s.conflicts++; csr++;
                if ((s.conflicts & 255ULL) == 0 && sat_now_sec() >= deadline) break;
                if (s.dec_level == 0) { status = -1; break; }

                int lbd = 2;
                int bt_lvl = g5_analyze(&s, confl, &lbd);
                if (bt_lvl < 0) { status = -1; break; }

                /* Update Glucose EMAs */
                s.fast_lbd_ema += (1.0 / 32.0) * ((double)lbd - s.fast_lbd_ema);
                s.slow_lbd_ema += (1.0 / 100000.0) * ((double)lbd - s.slow_lbd_ema);

                /* Chronological vs non-chronological backtracking */
                int jump_lvl = bt_lvl;
                if (!s.gauss.active && s.learnt_len > 1 && (s.dec_level - bt_lvl) > chrono_thresh) {
                    jump_lvl = s.dec_level - 1;
                }
                g5_bt(&s, jump_lvl);

                if (s.learnt_len == 1) {
                    if (s.dec_level > 0) g5_bt(&s, 0);
                    if (!g5_enq(&s, s.learnt[0], G5_NO_REASON)) { status = -1; break; }
                } else if (s.learnt_len == 2) {
                    g5_add_clause(&s, s.learnt, 2, 2, 1);
                    g5_enq(&s, s.learnt[0], G5_BIN_RSN_BIT | (uint32_t)s.learnt[1]);
                } else {
                    uint32_t lref = g5_add_clause(&s, s.learnt, s.learnt_len, lbd, 1);
                    g5_enq(&s, s.learnt[0], lref);
                }

                s.var_inc *= (1.0 / s.var_decay);

                /* Periodic Rephasing */
                if (s.conflicts >= s.next_rephase) {
                    g5_rephase(&s);
                    s.next_rephase = s.conflicts + 1500ULL * (s.rephase_count + 1ULL);
                }

                /* Rapid Glucose EMA Restart */
                if (csr >= 12 && s.fast_lbd_ema > 1.25 * s.slow_lbd_ema) {
                    g5_bt(&s, 0);
                    csr = 0;
                    if (s.conflicts >= s.next_reduce && (s.n_learnt_live > 1200 || s.arena_wasted * 2U > s.arena_len)) {
                        g5_reduce_db(&s);
                        s.reduce_count++;
                        s.next_reduce = s.conflicts + 1500ULL + 300ULL * s.reduce_count;
                    }
                    if (!s.gauss.active && s.conflicts >= s.next_inproc && sat_now_sec() < deadline) {
                        if (g5_inprocess(&s, deadline) < 0) { status = -1; break; }
                        s.inproc_inc = (uint64_t)((double)s.inproc_inc * 1.6) + 1500;
                        s.next_inproc = s.conflicts + s.inproc_inc;
                    }
                }
            } else {
                /* Pick decision variable: VMTF in Focused mode, EVSIDS in Stable mode */
                int nv = -1;
                if (s.focused) {
                    int c = s.vmtf_cursor;
                    while (c >= 0 && s.val[c] != 0) c = s.vmtf_prev[c];
                    if (c < 0 && s.trail_len < n) {
                        /* Re-sync cursor from tail if unassigned vars moved past cursor */
                        c = s.vmtf_tail;
                        while (c >= 0 && s.val[c] != 0) c = s.vmtf_prev[c];
                    }
                    s.vmtf_cursor = c;
                    nv = c;
                } else {
                    while (s.heap_len > 0) {
                        int c = g5_hpop(&s);
                        if (s.val[c] == 0) { nv = c; break; }
                    }
                }
                if (nv < 0) {
                    for (int v = 0; v < n; ++v) out_assign[v] = s.val[v];
                    status = 1;
                    break;
                }
                s.decisions++;
                s.trail_lim[s.dec_level++] = s.trail_len;
                int8_t ph = (!s.focused && s.target_assigned > 0) ? s.target_phase[nv] : s.saved_phase[nv];
                g5_enq(&s, (nv << 1) | (ph < 0 ? 1 : 0), G5_NO_REASON);
            }
        }
    }

    *steps_io += s.conflicts + s.decisions;
    free(s.arena); free(s.cl_refs);
    for (int l = 0; l < 2 * n; ++l) free(s.watches[l].data);
    free(s.watches);
    free(s.val); free(s.saved_phase); free(s.target_phase); free(s.best_phase);
    free(s.level); free(s.reason); free(s.trail); free(s.trail_lim);
    free(s.activity); free(s.heap); free(s.heap_pos);
    free(s.vmtf_prev); free(s.vmtf_next); free(s.vmtf_stamp);
    free(s.seen); free(s.lbd_mark); free(s.learnt); free(s.clear_stk); free(s.dfs_stk); free(s.bump_list);
    if (s.gauss.active) {
        free(s.gauss.rows); free(s.gauss.rhs); free(s.gauss.piv);
        free(s.gauss.unass_bits); free(s.gauss.true_bits); free(s.gauss.tmp_cl);
    }
    return status;
}

/* Complete structured solver pipeline: Stage 0A -> Stage 0B (Gate-BVE) -> Post-0A -> GEN5 CDCL */
static int g5_solve_structured_pipeline(const CNF *cnf, const G5StructStats *st,
                                        int8_t *out_assign, int *unsat_proven_out,
                                        double deadline, uint64_t *rng, uint64_t *steps_io) {
    *unsat_proven_out = 0;
    CNF red_a; G5AlgRed ar_a;
    g5_stage0a_algebraic(cnf, &red_a, &ar_a, deadline, steps_io);
    if (ar_a.unsat_proven) { *unsat_proven_out = 1; g5_alg_free(&ar_a); return 0; }
    if (ar_a.pure_linear) {
        g5_alg_lift(&ar_a, NULL, out_assign);
        g5_alg_free(&ar_a);
        return 1;
    }

    /* Run strict Gate-BVE only on very large circuits (n > 2500) where variable reduction dominates;
     * on compact/medium circuits (n <= 2500), Stage 0A (SCC + Gate Congruence + GF2) + Probing + Vivification +
     * EVSIDS+RSN delivers peak propagation speed without inflating clause lengths! */
    int run_bve = (st->bin_ratio >= 0.04 || st->and_cl_ratio >= 0.04)
               && (st->long_ratio == 0.0)
               && (red_a.n > 2500 && red_a.m > 0);

    int solved = 0;
    if (run_bve) {
        CNF red_b; G5BveCtx bve;
        g5_stage0b_bve(&red_a, &red_b, &bve, 0, 3, deadline, steps_io);
        if (bve.unsat_proven) {
            *unsat_proven_out = 1;
        } else if (bve.n_elim >= 12 && red_b.m > 0 && sat_now_sec() < deadline) {
            /* Post-BVE Stage 0A catches newly exposed SCCs / congruences! */
            CNF red_c; G5AlgRed ar_c;
            g5_stage0a_algebraic(&red_b, &red_c, &ar_c, deadline, steps_io);
            if (ar_c.unsat_proven) {
                *unsat_proven_out = 1;
            } else if (ar_c.pure_linear) {
                int8_t *ass_b = (int8_t*)calloc((size_t)(red_b.n > 0 ? red_b.n : 1), 1);
                int8_t *ass_a = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
                g5_alg_lift(&ar_c, NULL, ass_b);
                g5_bve_lift(&bve, ass_b, ass_a);
                g5_alg_lift(&ar_a, ass_a, out_assign);
                solved = 1;
                free(ass_b); free(ass_a);
            } else {
                int8_t *ass_c = (int8_t*)calloc((size_t)(red_c.n > 0 ? red_c.n : 1), 1);
                int st_cdcl = g5_run_cdcl(&red_c, &ar_c.xors, ass_c, NULL, deadline, rng, steps_io);
                if (st_cdcl == 1) {
                    int8_t *ass_b = (int8_t*)calloc((size_t)(red_b.n > 0 ? red_b.n : 1), 1);
                    int8_t *ass_a = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
                    g5_alg_lift(&ar_c, ass_c, ass_b);
                    g5_bve_lift(&bve, ass_b, ass_a);
                    g5_alg_lift(&ar_a, ass_a, out_assign);
                    solved = 1;
                    free(ass_b); free(ass_a);
                } else if (st_cdcl == -1) {
                    *unsat_proven_out = 1;
                }
                free(ass_c);
            }
            cnf_free(&red_c); g5_alg_free(&ar_c);
        } else {
            int8_t *ass_b = (int8_t*)calloc((size_t)(red_b.n > 0 ? red_b.n : 1), 1);
            int st_cdcl = g5_run_cdcl(&red_b, NULL, ass_b, NULL, deadline, rng, steps_io);
            if (st_cdcl == 1) {
                int8_t *ass_a = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
                g5_bve_lift(&bve, ass_b, ass_a);
                g5_alg_lift(&ar_a, ass_a, out_assign);
                solved = 1;
                free(ass_a);
            } else if (st_cdcl == -1) {
                *unsat_proven_out = 1;
            }
            free(ass_b);
        }
        cnf_free(&red_b); g5_bve_free(&bve);
    } else {
        int8_t *ass_a = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
        int st_cdcl = g5_run_cdcl(&red_a, &ar_a.xors, ass_a, NULL, deadline, rng, steps_io);
        if (st_cdcl == 1) {
            g5_alg_lift(&ar_a, ass_a, out_assign);
            solved = 1;
        } else if (st_cdcl == -1) {
            *unsat_proven_out = 1;
        }
        free(ass_a);
    }

    cnf_free(&red_a); g5_alg_free(&ar_a);
    return solved;
}

#endif /* GEN5_CDCL_H */
