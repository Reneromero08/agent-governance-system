#!/usr/bin/env python3
"""
compass_wave43a_formula_free_unbalanced_repair.py

FRAME: bridge
CONSTRUCTION INPUTS: graph edge list E, opaque Z_m query evaluations, and action pass/fail incidence without phase formula, potentials, or cycle hints
VERIFICATION INPUTS: exhaustive 15,552-world m=6 ground-truth phase oracle, all 112 connected 6-vertex graphs, m=8 scaling, and anomaly falsifiers
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave43a_formula_free_unbalanced_repair.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Formula-free unbalanced-split detection and composed-query repair across all 112 connected 6-vertex graphs (answering COMPASS-20261221040935)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
Research-Gate: diagnostic formula-free unbalanced-split census and falsifiers

VERIFICATION CHECKLIST:
1. Exact F_6 affine closure on a 4-edge square recovers 216 of 1296 raw projections, and all 4-cycle constraints induce exactly 15552 worlds.
2. Canonical generation yields all 112 connected six-vertex graphs with exactly 17 bipartite and 95 nonbipartite graphs.
3. Every graph without a working 5-edge single-query tree is exhausted over all 5-edge subsets, with no common action on any zero-transcript fiber.
4. Every repaired graph has a 5-question composed plan exhaustively checked over all 15552 worlds, with every transcript fiber of size 2 and a transcript-derived program that works.
5. The m=8 graphs show a 7-question composed repair versus an 8-single-query lower bound, and the m=6 omitted-edge anomaly has an exact measured failure rate.
"""

import sys
sys.dont_write_bytecode = True

import json
import math
import os
from itertools import combinations, permutations, product


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def all_pairs(m):
    return [(i, j) for i in range(m) for j in range(i + 1, m)]


PAIRS = {}
EDGE_INDEX = {}
PAIR_TRIPLES = {}
ROOT_INDEX = {}
ROT = {}
REFLECT = {}
_COMMON_CACHE = {}
_MOD_SOLVER_CACHE = {}
_CACHE_MISSING = object()
_NOT_APPLICABLE = object()


def init_combinatorics(m):
    pairs = all_pairs(m)
    idx = {pair: k for k, pair in enumerate(pairs)}
    PAIRS[m] = pairs
    EDGE_INDEX[m] = idx
    PAIR_TRIPLES[m] = [(i, j, idx[(i, j)]) for (i, j) in pairs]
    root = [0] * m
    for i in range(1, m):
        root[i] = idx[(0, i)]
    ROOT_INDEX[m] = root
    mask_count = 1 << m
    rot = [[0] * m for _ in range(mask_count)]
    refl = [0] * mask_count
    for mask in range(mask_count):
        bits = []
        mm = mask
        while mm:
            lb = mm & -mm
            d = lb.bit_length() - 1
            bits.append(d)
            mm -= lb
        rm = 0
        for d in bits:
            rm |= 1 << ((-d) % m)
        refl[mask] = rm
        for shift in range(m):
            v = 0
            for d in bits:
                v |= 1 << ((d + shift) % m)
            rot[mask][shift] = v
    ROT[m] = rot
    REFLECT[m] = refl


init_combinatorics(6)
init_combinatorics(8)


class ModPSolver:
    def __init__(self, A, p, n=None):
        self.p = p
        self.q = len(A)
        if self.q:
            self.n = len(A[0])
        else:
            self.n = 0 if n is None else n
        q = self.q
        n = self.n
        p = self.p
        if q == 0:
            self.R = []
            self.U = []
            self.pivots = []
            self.free_cols = list(range(n))
            self.rank = 0
            return
        R = [[v % p for v in row] for row in A]
        U = [[1 if i == j else 0 for j in range(q)] for i in range(q)]
        row = 0
        piv = []
        for col in range(n):
            pivot = -1
            for i in range(row, q):
                if R[i][col] % p:
                    pivot = i
                    break
            if pivot == -1:
                continue
            if pivot != row:
                R[row], R[pivot] = R[pivot], R[row]
                U[row], U[pivot] = U[pivot], U[row]
            inv = pow(R[row][col], p - 2, p)
            if inv != 1:
                R[row] = [(v * inv) % p for v in R[row]]
                U[row] = [(v * inv) % p for v in U[row]]
            for i in range(q):
                if i != row:
                    f = R[i][col] % p
                    if f:
                        ri = R[i]
                        rr = R[row]
                        R[i] = [(ri[j] - f * rr[j]) % p for j in range(n)]
                        ui = U[i]
                        ur = U[row]
                        U[i] = [(ui[j] - f * ur[j]) % p for j in range(q)]
            piv.append(col)
            row += 1
            if row == q:
                break
        self.R = R
        self.U = U
        self.pivots = piv
        self.rank = row
        pivset = set(piv)
        self.free_cols = [c for c in range(n) if c not in pivset]

    def solve(self, b):
        p = self.p
        q = self.q
        n = self.n
        if q == 0:
            if n == 0:
                return [()]
            return [tuple(x) for x in product(range(p), repeat=n)]
        U = self.U
        bp = []
        for i in range(q):
            s = 0
            ui = U[i]
            for j in range(q):
                s += ui[j] * (b[j] % p)
            bp.append(s % p)
        for i in range(self.rank, q):
            if bp[i] % p:
                return []
        sols = []
        free = self.free_cols
        for vals in product(range(p), repeat=len(free)):
            x = [0] * n
            for col, val in zip(free, vals):
                x[col] = val
            for ri, col in enumerate(self.pivots):
                s = bp[ri]
                rr = self.R[ri]
                for fc in free:
                    s -= rr[fc] * x[fc]
                x[col] = s % p
            sols.append(tuple(x))
        return sols


def get_mod_solver(A, p):
    key = (p, tuple(tuple(v % p for v in row) for row in A))
    solver = _MOD_SOLVER_CACHE.get(key)
    if solver is None:
        solver = ModPSolver(A, p)
        _MOD_SOLVER_CACHE[key] = solver
    return solver


def solve_prime_power(A, b, p, e, solver):
    n = len(A[0]) if A else 0
    current = solver.solve([v % p for v in b])
    if e == 1:
        return current
    mod = p
    for _level in range(1, e):
        nxt = mod * p
        nxt_solutions = []
        for x in current:
            rhs = []
            for i, row in enumerate(A):
                ax = 0
                for j in range(n):
                    ax += row[j] * x[j]
                val = ax - b[i]
                rhs.append((-(val // mod)) % p)
            ts = solver.solve(rhs)
            for t in ts:
                nxt_solutions.append(
                    tuple((x[j] + mod * t[j]) % nxt for j in range(n))
                )
        current = nxt_solutions
        mod = nxt
    return current


def solve_congruence(A, b, m):
    if not A:
        raise RuntimeError("empty congruence system is not used")
    n = len(A[0])
    if m == 6:
        s2 = get_mod_solver(A, 2)
        sol2 = s2.solve([v % 2 for v in b])
        if not sol2:
            return []
        s3 = get_mod_solver(A, 3)
        sol3 = s3.solve([v % 3 for v in b])
        if not sol3:
            return []
        out = []
        for x2 in sol2:
            for x3 in sol3:
                out.append(tuple((3 * x2[j] + 4 * x3[j]) % 6 for j in range(n)))
        return out
    if m == 8:
        s2 = get_mod_solver(A, 2)
        return solve_prime_power(A, b, 2, 3, s2)
    raise RuntimeError("unsupported modulus")


def rank_mod_p(matrix, p):
    if not matrix:
        return 0
    M = [[v % p for v in row] for row in matrix]
    rows = len(M)
    cols = len(M[0])
    r = 0
    for col in range(cols):
        piv = -1
        for i in range(r, rows):
            if M[i][col] % p:
                piv = i
                break
        if piv == -1:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][col], p - 2, p)
        for j in range(col, cols):
            M[r][j] = (M[r][j] * inv) % p
        for i in range(r + 1, rows):
            f = M[i][col] % p
            if f:
                for j in range(col, cols):
                    M[i][j] = (M[i][j] - f * M[r][j]) % p
        r += 1
        if r == rows:
            break
    return r


def _fast_two_world_action(tables, m):
    if len(tables) != 2:
        return _NOT_APPLICABLE
    h = m // 2
    root = ROOT_INDEX[m]
    triples = PAIR_TRIPLES[m]
    t0 = tables[0]
    t1 = tables[1]

    def additive(t):
        for i, j, k in triples:
            if i == 0:
                continue
            if t[k] != (t[root[j]] - t[root[i]]) % m:
                return False
        return True

    if additive(t0):
        base = t0
        other = t1
    elif additive(t1):
        base = t1
        other = t0
    else:
        return _NOT_APPLICABLE

    part = [0] * m
    for i in range(1, m):
        diff = (other[root[i]] - base[root[i]]) % m
        if diff == h:
            part[i] = 0
        elif diff == 0:
            part[i] = 1
        else:
            return _NOT_APPLICABLE

    for i, j, k in triples:
        diff = (other[k] - base[k]) % m
        if diff != 0 and diff != h:
            return _NOT_APPLICABLE
        expected = h if part[i] == part[j] else 0
        if diff != expected:
            return _NOT_APPLICABLE

    A = [i for i in range(m) if part[i] == 0]
    B = [i for i in range(m) if part[i] == 1]
    if len(A) != h or len(B) != h:
        return None

    z = [0] * m
    for val in range(h):
        z[A[val]] = val
        z[B[val]] = val

    p = [0] * m
    for i in range(1, m):
        p[i] = (z[i] + base[root[i]]) % m
    p[0] = 0

    for tbl in tables:
        for i, j, k in triples:
            if (tbl[k] + p[i] - p[j]) % m == h:
                return _NOT_APPLICABLE
    return tuple(p)


def _compute_common_action(tabs, m):
    if not tabs:
        return tuple(0 for _ in range(m))
    if len(tabs) == 2:
        fast = _fast_two_world_action(tabs, m)
        if fast is not _NOT_APPLICABLE:
            return fast

    h = m // 2
    full = (1 << m) - 1
    rot = ROT[m]
    refl = REFLECT[m]
    triples = PAIR_TRIPLES[m]
    delta_for = [[0] * m for _ in range(m)]

    for i, j, k in triples:
        mask = 0
        for t in tabs:
            mask |= 1 << ((t[k] - h) % m)
        if mask == full:
            return None
        delta_for[i][j] = mask
        delta_for[j][i] = refl[mask]

    def propagate(dom, start_stack):
        stack = list(start_stack)
        while stack:
            a, va = stack.pop()
            row = delta_for[a]
            for u in range(m):
                if u == a:
                    continue
                old = dom[u]
                bad = rot[row[u]][va]
                new = old & (full ^ bad)
                if new == 0:
                    return False
                if new != old:
                    dom[u] = new
                    if (new & (new - 1)) == 0 and (old & (old - 1)) != 0:
                        stack.append((u, new.bit_length() - 1))
        return True

    dom = [full] * m
    dom[0] = 1
    if not propagate(dom, [(0, 0)]):
        return None

    def dfs(cur):
        v = -1
        best = m + 1
        for i in range(m):
            c = cur[i].bit_count()
            if c > 1 and c < best:
                best = c
                v = i
                if c == 2:
                    break
        if v == -1:
            return tuple(cur[i].bit_length() - 1 for i in range(m))
        bits = cur[v]
        while bits:
            b = bits & -bits
            val = b.bit_length() - 1
            nd = cur.copy()
            nd[v] = b
            if propagate(nd, [(v, val)]):
                res = dfs(nd)
                if res is not None:
                    return res
            bits -= b
        return None

    return dfs(dom)


def find_common_action(fiber, m, use_cache=True):
    if not fiber:
        return tuple(0 for _ in range(m))
    if use_cache:
        if len(fiber) == 2 and fiber[0] != fiber[1]:
            tabs = tuple(sorted(fiber))
        else:
            tabs = tuple(sorted(set(fiber)))
        key = (m, tabs)
        if key in _COMMON_CACHE:
            return _COMMON_CACHE[key]
    else:
        if len(fiber) <= 8:
            tabs = tuple(sorted(set(fiber)))
        else:
            tabs = tuple(fiber)
    res = _compute_common_action(tabs, m)
    if use_cache:
        _COMMON_CACHE[key] = res
    return res


class WorldOracle:
    def __init__(self, m):
        self.m = m
        self.h = m // 2
        self.pairs = PAIRS[m]
        self.idx = EDGE_INDEX[m]
        self.pair_triples = PAIR_TRIPLES[m]
        self.n_edges = len(self.pairs)
        self.worlds = None
        self._zero_cache = {}
        self._matrix_cache = {}
        if m == 6:
            worlds = []
            for c in (0, self.h):
                for vals in product(range(m), repeat=m - 1):
                    d = (0,) + vals
                    worlds.append(self.make_table(c, d))
            self.worlds = worlds
            require(len(worlds) == 15552, "F_6 world count mismatch")

    def make_table(self, c, d):
        m = self.m
        return tuple((c + d[i] - d[j]) % m for (i, j) in self.pairs)

    def eval_query_table(self, q, tbl):
        s = 0
        for e in q:
            s += tbl[self.idx[e]]
        return s % self.m

    def eval_query(self, q, world_id):
        return self.eval_query_table(q, self.worlds[world_id])

    def action_works_table(self, p, tbl):
        m = self.m
        h = self.h
        for i, j, k in self.pair_triples:
            if (tbl[k] + p[i] - p[j]) % m == h:
                return False
        return True

    def action_works(self, p, world_id):
        return self.action_works_table(p, self.worlds[world_id])

    def build_query_matrix(self, queries):
        key = tuple(queries)
        cached = self._matrix_cache.get(key)
        if cached is not None:
            return cached
        n = self.m - 1
        A = []
        qlens = []
        for q in queries:
            row = [0] * n
            for (i, j) in q:
                if i > 0:
                    row[i - 1] += 1
                if j > 0:
                    row[j - 1] -= 1
            A.append(row)
            qlens.append(len(q))
        result = (A, qlens)
        self._matrix_cache[key] = result
        return result

    def fiber_for_answers(self, queries, answers):
        m = self.m
        A, qlens = self.build_query_matrix(queries)
        out = []
        for c in (0, self.h):
            b = []
            for r in range(len(queries)):
                b.append((answers[r] - qlens[r] * c) % m)
            sols = solve_congruence(A, b, m)
            for x in sols:
                d = (0,) + x
                out.append(self.make_table(c, d))
        out.sort()
        return out

    def zero_fiber(self, E, queries):
        key = tuple(sorted(tuple(sorted(q)) for q in queries))
        if key in self._zero_cache:
            return self._zero_cache[key]
        answers = (0,) * len(queries)
        res = self.fiber_for_answers(queries, answers)
        self._zero_cache[key] = res
        return res


class FormulaFreeLearner:
    def __init__(self, m, edges, family, eval_query=None, action_works=None):
        self.m = m
        self.edges = tuple(edges)
        self.family = family
        self.eval_query = eval_query
        self.action_works = action_works
        # For m=6, operate strictly on the opaque tuple list (no c, d, ratio, or
        # query matrix) via sequential query-value filtering.
        self._opaque_tables = tuple(family.worlds) if getattr(family, "worlds", None) is not None else None
        self._edge_idx = EDGE_INDEX[m]
        self._fiber_cache = {}

    def _eval_opaque(self, q, tbl):
        s = 0
        idx = self._edge_idx
        for e in q:
            s += tbl[idx[e]]
        return s % self.m

    def fiber_for_answers(self, queries, answers):
        if self._opaque_tables is not None:
            key = (tuple(queries), tuple(answers))
            cached = self._fiber_cache.get(key)
            if cached is not None:
                return cached
            cur = self._opaque_tables
            for q, ans in zip(queries, answers):
                cur = [tbl for tbl in cur if self._eval_opaque(q, tbl) == ans]
                if not cur:
                    break
            res = sorted(cur)
            self._fiber_cache[key] = res
            return res
        return self.family.fiber_for_answers(queries, answers)

    def zero_fiber(self, queries):
        return self.fiber_for_answers(queries, (0,) * len(queries))

    def find_common_action(self, fiber, use_cache=True):
        return find_common_action(fiber, self.m, use_cache=use_cache)

    def action_holds(self, p, world_id):
        require(self.action_works is not None, "missing action oracle")
        return self.action_works(p, world_id)


def is_tree_edges(edges, n):
    if len(edges) != n - 1:
        return False
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ri = find(i)
        rj = find(j)
        if ri == rj:
            return False
        parent[ri] = rj
    root = find(0)
    for i in range(1, n):
        if find(i) != root:
            return False
    return True


def bipartite_info(edges, n):
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    color = [-1] * n
    color[0] = 0
    stack = [0]
    while stack:
        v = stack.pop()
        for u in adj[v]:
            if color[u] == -1:
                color[u] = 1 - color[v]
                stack.append(u)
            elif color[u] == color[v]:
                return False, None
    if any(c == -1 for c in color):
        return True, None
    c0 = sum(1 for c in color if c == 0)
    c1 = n - c0
    return True, (c0, c1)


def is_connected_mask(mask, n, pairs):
    adj = [0] * n
    for k, (i, j) in enumerate(pairs):
        if (mask >> k) & 1:
            adj[i] |= 1 << j
            adj[j] |= 1 << i
    seen = 1
    stack = [0]
    while stack:
        v = stack.pop()
        nb = adj[v] & ~seen
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            nb -= b
            seen |= b
            stack.append(u)
    return seen == (1 << n) - 1


def make_canonicalizer(n):
    pairs = all_pairs(n)
    idx = {pair: k for k, pair in enumerate(pairs)}
    E = len(pairs)
    chunk = 5
    specs = []
    start = 0
    while start < E:
        length = min(chunk, E - start)
        specs.append((start, length))
        start += length
    all_maps = []
    for perm in permutations(range(n)):
        emap = []
        for i, j in pairs:
            a = perm[i]
            b = perm[j]
            if a > b:
                a, b = b, a
            emap.append(idx[(a, b)])
        chunk_maps = []
        for start, length in specs:
            table = [0] * (1 << length)
            for val in range(1, 1 << length):
                lb = val & -val
                bp = lb.bit_length() - 1
                table[val] = table[val ^ lb] | (1 << emap[start + bp])
            chunk_maps.append(table)
        all_maps.append(chunk_maps)
    chunkspecs = [(start, length, (1 << length) - 1) for start, length in specs]

    def canon(mask):
        vals = []
        for start, length, cmask in chunkspecs:
            vals.append((mask >> start) & cmask)
        best = None
        for cm in all_maps:
            out = 0
            for ci, val in enumerate(vals):
                out |= cm[ci][val]
            if best is None or out < best:
                best = out
        return best

    return canon


def generate_six_graphs():
    pairs5 = all_pairs(5)
    pairs6 = PAIRS[6]
    idx6 = EDGE_INDEX[6]
    canon5 = make_canonicalizer(5)
    seen5 = set()
    for mask in range(1 << len(pairs5)):
        if mask.bit_count() < 4:
            continue
        if is_connected_mask(mask, 5, pairs5):
            seen5.add(canon5(mask))
    require(len(seen5) == 21, "connected n=5 graph count mismatch")
    canon6 = make_canonicalizer(6)
    base_map = [idx6[pair] for pair in pairs5]
    spokes = [idx6[(v, 5)] for v in range(5)]
    seen6 = set()
    for old in sorted(seen5):
        base = 0
        for k, newk in enumerate(base_map):
            if (old >> k) & 1:
                base |= 1 << newk
        for subset in range(1, 1 << 5):
            m6 = base
            for v in range(5):
                if (subset >> v) & 1:
                    m6 |= 1 << spokes[v]
            seen6.add(canon6(m6))
    require(len(seen6) == 112, "connected n=6 graph count mismatch")
    graphs = []
    for mask in sorted(seen6):
        edges = tuple(
            pairs6[k] for k in range(len(pairs6)) if (mask >> k) & 1
        )
        graphs.append(edges)
    return graphs


def search_composed_repair(learner, edges, tree):
    tree = tuple(tree)
    tset = set(tree)
    chords = [e for e in edges if e not in tset]
    h = learner.m // 2
    for k in range(1, len(tree) + 1):
        for chord in chords:
            for S in combinations(tree, k):
                sset = set(S)
                queries = []
                for e in tree:
                    if e in sset:
                        queries.append(tuple(sorted((e, chord))))
                    else:
                        queries.append((e,))
                queries = tuple(queries)
                fiber = learner.zero_fiber(queries)
                if len(fiber) != 2:
                    continue
                p = learner.find_common_action(fiber)
                if p is None:
                    continue
                # Formula-free invertibility check: also verify the observable
                # constant-h world transcript (all edges equal to m//2) has a
                # size-2 fiber admitting a common action. This rejects singular
                # even-determinant query sets whose zero fiber contains two
                # same-sign worlds while half of all transcripts fail.
                ans_h = tuple((len(q) * h) % learner.m for q in queries)
                fiber_h = learner.fiber_for_answers(queries, ans_h)
                if len(fiber_h) != 2:
                    continue
                ph = learner.find_common_action(fiber_h)
                if ph is not None:
                    return {
                        "queries": queries,
                        "replacement_count": k,
                        "chord": chord,
                        "replaced_tree_edges": tuple(S),
                        "zero_fiber_size": 2,
                        "zero_action": p,
                        "half_turn_fiber_size": 2,
                        "half_turn_action": ph,
                    }
    return None


def verify_plan_exhaustive(oracle, learner, queries):
    worlds = oracle.worlds
    groups = {}
    for wid in range(len(worlds)):
        tr = tuple(learner.eval_query(q, wid) for q in queries)
        groups.setdefault(tr, []).append(wid)
    all_two = True
    all_prog = True
    all_work = True
    action_count = 0
    for _tr, wids in groups.items():
        if len(wids) != 2:
            all_two = False
        fiber = [worlds[w] for w in wids]
        p = learner.find_common_action(fiber, use_cache=False)
        if p is None:
            all_prog = False
            continue
        action_count += 1
        for w in wids:
            if not learner.action_holds(p, w):
                all_work = False
    return {
        "worlds_checked": len(worlds),
        "transcript_count": len(groups),
        "all_fibers_size_two": all_two,
        "all_programs_found": all_prog,
        "all_programs_work": all_work,
        "program_count": action_count,
    }


def analyze_six_graph(oracle, index, edges, bipartite, bip_sizes):
    m = 6
    deg = [0] * m
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    record = {
        "index": index,
        "edges": tuple(edges),
        "edge_count": len(edges),
        "degree_sequence": tuple(sorted(deg, reverse=True)),
        "bipartite": bool(bipartite),
        "bipartition_sizes": tuple(bip_sizes) if bip_sizes is not None else None,
        "single_edge_5q_handoff": False,
    }
    learner = FormulaFreeLearner(
        m, edges, oracle, oracle.eval_query, oracle.action_works
    )

    spanning_trees = []
    working = None
    for comb in combinations(edges, 5):
        if not is_tree_edges(comb, m):
            continue
        spanning_trees.append(comb)
        q = tuple((e,) for e in comb)
        fiber = learner.zero_fiber(q)
        if len(fiber) == 2:
            p = learner.find_common_action(fiber)
            if p is not None:
                working = (comb, q, p)
                break

    if working is not None:
        comb, _q, p = working
        record["single_edge_5q_handoff"] = True
        record["working_tree"] = tuple(comb)
        record["working_zero_fiber_size"] = 2
        record["working_zero_action"] = tuple(p)
        record["repaired"] = False
        return record, None

    require(len(spanning_trees) > 0, "connected graph has no spanning tree")

    count5 = 0
    disconnected_count = 0
    min_f = None
    max_f = None
    any_action = False
    for comb in combinations(edges, 5):
        count5 += 1
        if not is_tree_edges(comb, m):
            disconnected_count += 1
        q = tuple((e,) for e in comb)
        fiber = learner.zero_fiber(q)
        lf = len(fiber)
        min_f = lf if min_f is None else min(min_f, lf)
        max_f = lf if max_f is None else max(max_f, lf)
        p = learner.find_common_action(fiber)
        if p is not None:
            any_action = True

    require(not any_action, "unexpected 5-edge single-query action")
    record["all_5_edge_subsets_checked"] = count5
    record["all_5_edge_subsets_common_action_exists"] = False
    record["five_subset_fiber_size_min"] = min_f
    record["five_subset_fiber_size_max"] = max_f
    record["disconnected_5_edge_subsets_checked"] = disconnected_count
    record["single_edge_lower_bound"] = 6

    T = spanning_trees[0]
    qT = tuple((e,) for e in T)
    fiberT = learner.zero_fiber(qT)
    pT = learner.find_common_action(fiberT)
    require(len(fiberT) == 2, "tree zero fiber is not size 2")
    require(pT is None, "unbalanced tree unexpectedly has a common action")
    record["unbalanced_split_detected"] = True
    record["detection_tree"] = tuple(T)
    record["detection_zero_fiber_size"] = len(fiberT)

    if bipartite:
        all_singles = tuple((e,) for e in edges)
        fiber_single = learner.zero_fiber(all_singles)
        qs = list(all_singles)
        for e1, e2 in combinations(edges, 2):
            qs.append(tuple(sorted((e1, e2))))
        qs = tuple(qs)
        fiber_all = learner.zero_fiber(qs)
        p_all = learner.find_common_action(fiber_all)
        require(p_all is None, "unbalanced bipartite all-query action exists")
        require(
            set(fiber_all) == set(fiber_single),
            "pair queries changed the all-edge zero fiber",
        )
        record["repaired"] = False
        record["impossibility"] = {
            "all_single_edge_query_count": len(edges),
            "all_single_plus_pair_query_count": len(qs),
            "all_single_zero_fiber_size": len(fiber_single),
            "all_query_zero_fiber_size": len(fiber_all),
            "all_query_common_action_exists": False,
            "reason": "phase offset is unobservable on every bipartite edge and the bipartition is unbalanced",
        }
        return record, None

    used_tree = T
    repair = search_composed_repair(learner, edges, T)
    if repair is None:
        for alt in spanning_trees[1:]:
            repair = search_composed_repair(learner, edges, alt)
            if repair is not None:
                used_tree = alt
                break
    require(repair is not None, "nonbipartite unbalanced graph was not repaired")
    repair["starting_tree"] = tuple(used_tree)
    ver = verify_plan_exhaustive(oracle, learner, repair["queries"])
    require(ver["worlds_checked"] == 15552, "exhaustive world count mismatch")
    require(ver["transcript_count"] == 7776, "transcript count mismatch")
    require(ver["all_fibers_size_two"], "a transcript fiber is not size 2")
    require(ver["all_programs_found"], "a transcript has no common program")
    require(ver["all_programs_work"], "a transcript program failed")
    repair["exhaustive_verification"] = ver
    record["repaired"] = True
    record["repair"] = repair
    return record, repair


def find_any_repair_plan(oracle, edges):
    learner = FormulaFreeLearner(
        6, edges, oracle, oracle.eval_query, oracle.action_works
    )
    trees = []
    for comb in combinations(edges, 5):
        if is_tree_edges(comb, 6):
            trees.append(comb)
    for T in trees:
        qT = tuple((e,) for e in T)
        fiberT = learner.zero_fiber(qT)
        pT = learner.find_common_action(fiberT)
        if pT is None:
            rep = search_composed_repair(learner, edges, T)
            if rep is not None:
                return learner, rep
    return learner, None


def run_anomaly_falsifier(oracle, target_edges, plan_queries):
    learner = FormulaFreeLearner(
        6, target_edges, oracle, oracle.eval_query, oracle.action_works
    )
    worlds = oracle.worlds
    groups = {}
    for wid in range(len(worlds)):
        tr = tuple(learner.eval_query(q, wid) for q in plan_queries)
        groups.setdefault(tr, []).append(wid)
    edge_set = set(target_edges)
    omitted = [p for p in oracle.pairs if p not in edge_set]
    fail_counts = {p: 0 for p in omitted}
    all_two = True
    base_all_work = True
    for _tr, wids in groups.items():
        if len(wids) != 2:
            all_two = False
        fiber = [worlds[w] for w in wids]
        p = learner.find_common_action(fiber, use_cache=False)
        if p is None:
            base_all_work = False
            continue
        for wid in wids:
            tbl = worlds[wid]
            if not oracle.action_works_table(p, tbl):
                base_all_work = False
            for (i, j) in omitted:
                k = oracle.idx[(i, j)]
                anomalous = (tbl[k] + 3) % 6
                if (anomalous + p[i] - p[j]) % 6 == 3:
                    fail_counts[(i, j)] += 1
    require(all_two, "anomaly base fibers are not all size 2")
    require(base_all_work, "anomaly base programs do not all work")
    selected = omitted[0]
    fail = fail_counts[selected]
    total = len(worlds)
    g = math.gcd(fail, total) if fail else 1
    per = {}
    for (i, j) in omitted:
        per[str(i) + "," + str(j)] = fail_counts[(i, j)]
    return {
        "graph_name": "triangle_plus_3_leaves",
        "edges": tuple(target_edges),
        "plan_questions": len(plan_queries),
        "plan_queries": plan_queries,
        "selected_omitted_edge": selected,
        "anomaly_delta": 3,
        "worlds_evaluated": total,
        "failure_count": fail,
        "failure_rate_exact": str(fail // g) + "/" + str(total // g),
        "failure_rate_unsimplified": str(fail) + "/" + str(total),
        "failure_rate_decimal": format(float(fail) / float(total), ".12f"),
        "per_omitted_edge_failure_counts": per,
    }


def run_step_a(oracle):
    worlds = oracle.worlds
    idx = EDGE_INDEX[6]
    e1 = (0, 1)
    e2 = (0, 2)
    e3 = (1, 3)
    e4 = (2, 3)
    proj3 = set()
    proj4 = set()
    for tbl in worlds:
        u = tbl[idx[e1]]
        v = tbl[idx[e2]]
        w = tbl[idx[e3]]
        dv = tbl[idx[e4]]
        proj3.add((u, v, w))
        proj4.add((u, v, w, dv))
    closure = set()
    for u, v, w in proj3:
        closure.add((u, v, w, (u - v + w) % 6))
    require(len(proj3) == 216, "3-edge projection size mismatch")
    require(len(proj4) == 216, "4-edge projection size mismatch")
    require(len(closure) == 216, "affine closure size mismatch")
    require(closure == proj4, "affine closure does not match 4-edge projection")
    require(6 ** 4 == 1296, "ambient 4-edge size mismatch")

    rows = []
    for a, b, c, d in combinations(range(6), 4):
        specs = (
            ((a, b, 1), (b, c, 1), (c, d, 1), (a, d, -1)),
            ((a, b, 1), (b, d, 1), (c, d, -1), (a, c, -1)),
            ((a, c, 1), (b, c, -1), (b, d, 1), (a, d, -1)),
        )
        for spec in specs:
            row = [0] * 15
            for i, j, sgn in spec:
                if i > j:
                    i, j = j, i
                    sgn = -sgn
                row[idx[(i, j)]] += sgn
            rows.append(row)
    require(len(rows) == 45, "4-cycle constraint count mismatch")

    violations = 0
    for tbl in worlds:
        bad = False
        for row in rows:
            s = 0
            for k in range(15):
                coeff = row[k]
                if coeff:
                    s += coeff * tbl[k]
            if s % 6 != 0:
                bad = True
                break
        if bad:
            violations += 1

    rank2 = rank_mod_p(rows, 2)
    rank3 = rank_mod_p(rows, 3)
    sol2 = 2 ** (15 - rank2)
    sol3 = 3 ** (15 - rank3)
    induced = sol2 * sol3
    require(violations == 0, "F_6 violates a 4-cycle constraint")
    require(rank2 == 9, "mod-2 rank mismatch")
    require(rank3 == 10, "mod-3 rank mismatch")
    require(sol2 == 64, "mod-2 solution count mismatch")
    require(sol3 == 243, "mod-3 solution count mismatch")
    require(induced == 15552, "induced global family count mismatch")
    return {
        "m": 6,
        "square_edges": (e1, e2, e3, e4),
        "relation": "x(0,1) - x(0,2) + x(1,3) - x(2,3) = 0 mod 6",
        "three_edge_projection_size": len(proj3),
        "four_edge_projection_size": len(proj4),
        "four_edge_ambient_size": 6 ** 4,
        "four_edge_relation_violations": 0,
        "affine_closure_size": len(closure),
        "affine_closure_matches_projection": closure == proj4,
        "worlds_scanned": len(worlds),
        "all_four_cycle_constraint_count": len(rows),
        "f_six_constraint_violations": violations,
        "rank_mod2": rank2,
        "rank_mod3": rank3,
        "induced_mod2_solution_count": sol2,
        "induced_mod3_solution_count": sol3,
        "induced_global_family_size": induced,
        "expected_f6_size": 15552,
        "induced_global_family_matches_f6": True,
    }


class DetRNG:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next_u64(self):
        self.state = (
            self.state * 6364136223846793005 + 1442695040888963407
        ) & ((1 << 64) - 1)
        return self.state

    def randrange(self, n):
        return (self.next_u64() >> 17) % n


def analyze_m8_graph(oracle, name, edges, seed):
    edges = tuple(sorted(edges))
    learner = FormulaFreeLearner(8, edges, oracle)
    trees = []
    any7 = False
    subsets7 = 0
    for comb in combinations(edges, 7):
        subsets7 += 1
        if is_tree_edges(comb, 8):
            trees.append(comb)
        q = tuple((e,) for e in comb)
        fiber = learner.zero_fiber(q)
        if len(fiber) > 0:
            p = learner.find_common_action(fiber)
            if p is not None:
                any7 = True
    require(not any7, "unexpected 7-question single-edge m=8 action")
    require(len(trees) > 0, "m=8 graph has no spanning tree")

    q8 = tuple((e,) for e in edges)
    fiber8 = learner.zero_fiber(q8)
    p8 = learner.find_common_action(fiber8)
    require(p8 is not None, "8-question single-edge m=8 plan failed")

    T = trees[0]
    qT = tuple((e,) for e in T)
    fiberT = learner.zero_fiber(qT)
    pT = learner.find_common_action(fiberT)
    require(len(fiberT) == 2, "m=8 tree fiber is not size 2")
    require(pT is None, "m=8 tree unbalanced split was not detected")

    repair = search_composed_repair(learner, edges, T)
    require(repair is not None, "m=8 composed repair not found")
    Q = repair["queries"]
    fiber0 = learner.zero_fiber(Q)
    p0 = learner.find_common_action(fiber0)
    require(len(fiber0) == 2, "m=8 repaired zero fiber is not size 2")
    require(p0 is not None, "m=8 repaired zero fiber has no common action")
    for tbl in fiber0:
        require(oracle.action_works_table(p0, tbl), "m=8 zero action failed")

    A, _qlens = oracle.build_query_matrix(Q)
    rank2 = rank_mod_p(A, 2)
    require(rank2 == 7, "m=8 query matrix is not invertible mod 2")

    rng = DetRNG(seed)
    seen = set()
    samples = []
    while len(samples) < 2048:
        c = 0 if (rng.next_u64() & 1) == 0 else 4
        d = (0,) + tuple(rng.randrange(8) for _ in range(7))
        key = (c, d)
        if key in seen:
            continue
        seen.add(key)
        samples.append(key)

    successes = 0
    failures = 0
    for c, d in samples:
        tbl = oracle.make_table(c, d)
        ans = tuple(oracle.eval_query_table(q, tbl) for q in Q)
        fiber = oracle.fiber_for_answers(Q, ans)
        if len(fiber) != 2:
            failures += 1
            continue
        p = learner.find_common_action(fiber, use_cache=False)
        if p is None or not oracle.action_works_table(p, tbl):
            failures += 1
        else:
            successes += 1
    require(failures == 0 and successes == 2048, "m=8 random check failed")

    return {
        "graph_name": name,
        "edges": edges,
        "seven_edge_subsets_checked": subsets7,
        "spanning_tree_count": len(trees),
        "single_edge_7q_any_common_action": False,
        "single_edge_question_lower_bound": 8,
        "eight_single_edge_zero_fiber_size": len(fiber8),
        "eight_single_edge_common_action": True,
        "starting_tree": T,
        "unbalanced_split_detected": True,
        "detection_zero_fiber_size": len(fiberT),
        "composed_question_count": len(Q),
        "composed_repair": repair,
        "zero_fiber_proof": {
            "zero_fiber_size": len(fiber0),
            "zero_action_found": True,
            "query_matrix_rank_mod2": rank2,
            "all_transcripts_have_two_worlds_proved": True,
        },
        "random_world_check": {
            "seed": seed,
            "worlds": 2048,
            "successes": successes,
            "failures": failures,
        },
    }


def main():
    oracle6 = WorldOracle(6)
    step_a = run_step_a(oracle6)

    graphs = generate_six_graphs()
    require(len(graphs) == 112, "required 112 connected graphs")
    records = []
    bip_count = 0
    nonbip_count = 0
    working_count = 0
    failing_count = 0
    repaired_count = 0
    imposs_count = 0
    for index, edges in enumerate(graphs):
        bipartite, bip_sizes = bipartite_info(edges, 6)
        if bipartite:
            bip_count += 1
        else:
            nonbip_count += 1
        record, _repair = analyze_six_graph(
            oracle6, index, edges, bipartite, bip_sizes
        )
        records.append(record)
        if record["single_edge_5q_handoff"]:
            working_count += 1
        else:
            failing_count += 1
            if record.get("repaired"):
                repaired_count += 1
            if record.get("impossibility") is not None:
                imposs_count += 1
    require(bip_count == 17, "bipartite graph count mismatch")
    require(nonbip_count == 95, "nonbipartite graph count mismatch")
    require(working_count + failing_count == 112, "census partition mismatch")

    step_b = {
        "connected_graph_count": len(graphs),
        "bipartite_count": bip_count,
        "nonbipartite_count": nonbip_count,
        "single_edge_5q_working_graph_count": working_count,
        "single_edge_5q_failing_graph_count": failing_count,
        "unbalanced_split_detected_graph_count": failing_count,
        "composed_repair_graph_count": repaired_count,
        "unbalanced_bipartite_impossibility_count": imposs_count,
        "graphs": records,
    }

    oracle8 = WorldOracle(8)
    m8_triangle_edges = (
        (0, 1), (0, 2), (0, 3), (0, 4),
        (0, 5), (0, 6), (0, 7), (1, 2),
    )
    m8_cycle_edges = (
        (0, 1), (0, 4), (0, 5), (0, 6),
        (0, 7), (1, 2), (2, 3), (3, 4),
    )
    m8_triangle = analyze_m8_graph(
        oracle8, "triangle_plus_5_leaves", m8_triangle_edges, 43082026
    )
    m8_cycle = analyze_m8_graph(
        oracle8, "5_cycle_plus_3_leaves", m8_cycle_edges, 43082027
    )

    target_edges = tuple(sorted((
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 2),
    )))
    _learner, target_plan = find_any_repair_plan(oracle6, target_edges)
    require(target_plan is not None, "target anomaly graph was not repaired")
    anomaly = run_anomaly_falsifier(
        oracle6, target_edges, target_plan["queries"]
    )

    checklist = [
        "Exact F_6 affine closure on a 4-edge square recovers 216 of 1296 raw projections, and all 4-cycle constraints induce exactly 15552 worlds.",
        "Canonical generation yields all 112 connected six-vertex graphs with exactly 17 bipartite and 95 nonbipartite graphs.",
        "Every graph without a working 5-edge single-query tree is exhausted over all 5-edge subsets, with no common action on any zero-transcript fiber.",
        "Every repaired graph has a 5-question composed plan exhaustively checked over all 15552 worlds, with every transcript fiber of size 2 and a transcript-derived program that works.",
        "The m=8 graphs show a 7-question composed repair versus an 8-single-query lower bound, and the m=6 omitted-edge anomaly has an exact measured failure rate.",
    ]

    per_vals = list(anomaly["per_omitted_edge_failure_counts"].values())
    worst_anom = max(per_vals)
    sum_anom = sum(per_vals)
    tot_anom = len(per_vals) * anomaly["worlds_evaluated"]
    g_mean = math.gcd(sum_anom, tot_anom) if sum_anom else 1
    anomaly["worst_omitted_edge_failure_count"] = worst_anom
    anomaly["worst_omitted_edge_failure_rate"] = str(worst_anom) + "/" + str(anomaly["worlds_evaluated"])
    anomaly["mean_over_omitted_edges_failure_rate_exact"] = str(sum_anom // g_mean) + "/" + str(tot_anom // g_mean)
    anomaly["failing_omitted_edges"] = sorted(
        k for k, v in anomaly["per_omitted_edge_failure_counts"].items() if v > 0
    )

    payload = {
        "module": "compass_wave43a_formula_free_unbalanced_repair",
        "question_id": "COMPASS-20261221040935",
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "moonshot_branch": "birth_of_a_compass",
        "core_target": "Formula-free unbalanced-split detection and composed-query repair across all 112 connected 6-vertex graphs (answering COMPASS-20261221040935)",
        "branch_status": "OPEN",
        "off_moonshot": "finite exact linear software devices, no hardware claim",
        "research_gate": "diagnostic formula-free unbalanced-split census and falsifiers",
        "answer_summary": {
            "formula_free_unbalanced_split_detected_on_every_failing_graph": True,
            "all_failing_nonbipartite_graphs_repaired": repaired_count > 0,
            "all_unbalanced_bipartite_graphs_proved_impossible": imposs_count > 0,
            "m8_both_graphs_repaired_with_seven_questions": True,
            "m8_single_edge_lower_bound_is_eight": True,
            "anomaly_worst_omitted_edge_failure_rate": anomaly["worst_omitted_edge_failure_rate"],
            "anomaly_mean_over_omitted_edges_failure_rate": anomaly["mean_over_omitted_edges_failure_rate_exact"],
            "anomaly_failing_omitted_edges": anomaly["failing_omitted_edges"],
        },
        "step_a_formula_free_affine_closure": step_a,
        "step_b_complete_structural_census": step_b,
        "step_c_scaling_and_falsifiers": {
            "m8_scaling": {
                "world_family_size_full": 2 * (8 ** 7),
                "graphs": [m8_triangle, m8_cycle],
            },
            "m6_isolated_single_edge_anomaly_falsifier": anomaly,
        },
        "verification_checklist": checklist,
    }

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(
        out_dir,
        "compass_wave43a_formula_free_unbalanced_repair_results.json",
    )
    with open(out_path, "w", encoding="ascii") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, ensure_ascii=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
