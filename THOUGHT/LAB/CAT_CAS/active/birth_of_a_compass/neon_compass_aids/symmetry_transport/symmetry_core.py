"""Opaque partition-equivariance symmetry-transport learner (zero label leakage).

FRAME: readout
OFF-FRAME: reconstruction helper for anonymous black-box configuration racks
CARRIER: catalytic_tape
REPRO: python3 -B wave45a_spindle_symmetry_transport.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, autonomous experiment-transform discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter, deque
from functools import lru_cache
import itertools
import math
from random import Random

N = 16
LIMIT = 32
CAP = 96
MISSING = 256
PAIRS = tuple((i, j) for i in range(N) for j in range(i + 1, N))
ALL_MASK = (1 << len(PAIRS)) - 1


def matching_support(rows):
    """Exact bipartite matching support for N anonymous slots (pure stdlib)."""
    keys = list(rows)
    match_l = {}
    match_r = {}

    def augment(u, seen):
        for v in rows[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or augment(match_r[v], seen):
                match_l[u] = v
                match_r[v] = u
                return True
        return False

    for u in keys:
        augment(u, set())
    if len(match_l) != len(keys):
        return {u: set() for u in keys}
    # Alternating-cycle reachability from each matched partner.
    adj = {u: [match_r[v] for v in rows[u] if v in match_r and match_r[v] != u]
           for u in keys}
    # Alternating-cycle reachability via reverse graph: (u, v) is in a perfect matching
    # iff u is reachable from match_r[v].
    rev = {x: [] for x in keys}
    for x, nbrs in adj.items():
        for y in nbrs:
            rev[y].append(x)
    out = {}
    for u in keys:
        mv = match_l[u]
        keep = {mv}
        can_reach_u = {u}
        stack = [u]
        while stack:
            cur = stack.pop()
            for prv in rev[cur]:
                if prv not in can_reach_u:
                    can_reach_u.add(prv)
                    stack.append(prv)
        for v in rows[u]:
            if v in match_r and match_r[v] in can_reach_u:
                keep.add(v)
        out[u] = keep
    return out


def diagnose_rack(words, columns, ask, work=None):
    """Exact replica of spindle.diagnose with matching_support pruning."""
    rows = {i: set(range(N)) for i in range(N)}
    trace = []
    cache = {}
    for i in range(N):
        while len(rows[i]) > 1:
            group = tuple(sorted(rows[i]))
            if group not in cache:
                best = None
                top, bill = 0, 1
                for j, col in enumerate(columns):
                    counts = Counter(col[x] for x in group)
                    gain = len(group) * len(group) - sum(v * v for v in counts.values())
                    price = 16 + len(words[j])
                    if gain * bill > top * price:
                        best, top, bill = j, gain, price
                cache[group] = best
                if work is not None:
                    work["policy_columns"] += len(words)
            j = cache[group]
            if j is None:
                break
            value = ask(i, words[j])
            trace.append((i, j, value))
            rows[i] = {x for x in rows[i] if columns[j][x] == value}
            rows = matching_support(rows)
            if work is not None:
                work["matching"] += 1
    return rows, trace


class Tau:
    __slots__ = ("swaps", "key", "table", "chars")

    def __init__(self, alphabet, swaps):
        self.swaps = tuple(sorted(swaps))
        self.key = "|".join("%d-%d" % p for p in self.swaps)
        chars = list(alphabet)
        for a, b in self.swaps:
            chars[a], chars[b] = chars[b], chars[a]
        self.table = str.maketrans(alphabet, "".join(chars))
        self.chars = frozenset(alphabet[x] for p in self.swaps for x in p)

    def apply(self, w):
        return w.translate(self.table)


class WordObs:
    __slots__ = ("word", "col", "blocks", "bof", "profile", "mask", "pkey")

    def __init__(self, word, col):
        self.word = word
        self.col = tuple(col)
        vals = {}
        for i, v in enumerate(self.col):
            vals.setdefault(v, []).append(i)
        self.blocks = tuple(tuple(v) for v in sorted(vals.values(), key=lambda x: x[0]))
        bof = [0] * N
        for bi, blk in enumerate(self.blocks):
            for i in blk:
                bof[i] = bi
        self.bof = tuple(bof)
        self.profile = tuple(sorted((len(b) for b in self.blocks), reverse=True))
        self.pkey = tuple(sorted(self.blocks))
        m = 0
        for k, (i, j) in enumerate(PAIRS):
            if self.col[i] != self.col[j]:
                m |= 1 << k
        self.mask = m


@lru_cache(maxsize=None)
def _min_same_pairs(src_counts, cap_counts):
    r, c, total = len(src_counts), len(cap_counts), sum(src_counts)
    if total == 0 or c == 0:
        return 0
    if c == 1:
        return sum(x * (x - 1) // 2 for x in src_counts)
    if r == 1:
        return sum(x * (x - 1) // 2 for x in cap_counts)
    n = 2 + r + c
    S, T = 0, n - 1
    g = [[] for _ in range(n)]

    def add(u, v, cap, co):
        iu, iv = len(g[u]), len(g[v])
        g[u].append([v, cap, co, iv])
        g[v].append([u, 0, -co, iu])

    for i, x in enumerate(src_counts):
        add(S, 1 + i, x, 0)
    for i, x in enumerate(src_counts):
        for j, y in enumerate(cap_counts):
            for k in range(min(x, y)):
                add(1 + i, 1 + r + j, 1, k)
    for j, y in enumerate(cap_counts):
        add(1 + r + j, T, y, 0)
    flow = cost = 0
    inf = 10 ** 9
    while flow < total:
        dist = [inf] * n
        pv = [-1] * n
        pe = [-1] * n
        inq = [False] * n
        dist[S] = 0
        q = deque([S])
        inq[S] = True
        while q:
            u = q.popleft()
            inq[u] = False
            for ei, e in enumerate(g[u]):
                v, cap, co, _rev = e
                if cap > 0 and dist[v] > dist[u] + co:
                    dist[v] = dist[u] + co
                    pv[v], pe[v] = u, ei
                    if not inq[v]:
                        q.append(v)
                        inq[v] = True
        if dist[T] == inf:
            break
        f, v = total - flow, T
        while v != S:
            f = min(f, g[pv[v]][pe[v]][1])
            v = pv[v]
        v = T
        while v != S:
            u = pv[v]
            e = g[u][pe[v]]
            e[1] -= f
            g[v][e[3]][1] += f
            v = u
        flow += f
        cost += f * dist[T]
    return cost


@lru_cache(maxsize=None)
def _max_split_reward(src_counts, clone_counts):
    src_counts = tuple(sorted(src_counts))
    clone_counts = tuple(sorted(clone_counts))
    return sum(c * (c - 1) // 2 for c in clone_counts) - _min_same_pairs(src_counts, clone_counts)


def _block_cats(wo):
    return tuple(bi if len(wo.blocks[bi]) > 1 else -1 for bi in wo.bof)


def _pair_constraint(dx, dy):
    sg, tg = {}, {}
    for bi, b in enumerate(dx.blocks):
        if len(b) > 1:
            sg.setdefault(len(b), []).append(bi)
    for bi, b in enumerate(dy.blocks):
        if len(b) > 1:
            tg.setdefault(len(b), []).append(bi)
    if set(sg) != set(tg) or not sg or (len(dx.blocks) == 1 and len(dy.blocks) == 1):
        return None
    est = 1
    for s in sg:
        if len(sg[s]) != len(tg.get(s, ())):
            return None
        est *= math.factorial(len(sg[s]))
    if est > 24:
        return None
    groups = tuple((tuple(sorted(sg[s])), tuple(sorted(tg[s]))) for s in sorted(sg))
    return est, (_block_cats(dx), _block_cats(dy), groups, dx.pkey == dy.pkey)


def _enum_maps(groups, sym_involution):
    if not groups:
        yield {-1: -1}
        return
    (src, tgt), rest = groups[0], groups[1:]
    for perm in itertools.permutations(tgt):
        if sym_involution:
            ok = True
            mp_chk = dict(zip(src, perm))
            for a, b in mp_chk.items():
                if mp_chk.get(b) != a:
                    ok = False
                    break
            if not ok:
                continue
        m0 = {-1: -1}
        for a, b in zip(src, perm):
            m0[a] = b
        for m1 in _enum_maps(rest, sym_involution):
            m = dict(m1)
            m.update(m0)
            yield m


def predict_tau_splits(obs, tau, parents, clones):
    """Upper-bound unresolved pair splits for each parent w under tau via bounded-branching partition equivariance."""
    cons = []
    seen = set()
    best = {p: 0 for p in parents}
    pdata = [(p, obs[p].bof) for p in parents]
    for dx in obs.values():
        dy = obs.get(tau.apply(dx.word))
        if dy is None:
            continue
        if dx.profile != dy.profile:
            return None
        ck = (dx.pkey, dy.pkey)
        if ck in seen:
            continue
        seen.add(ck)
        item = _pair_constraint(dx, dy)
        if item is not None:
            est, c = item
            cons.append((est, dx.word, c))
    cons.sort(key=lambda z: (z[0], z[1]))
    # Bound total search states for deterministic sub-millisecond execution.
    chosen = []
    prod_est = 1
    for est, _w, c in cons:
        if prod_est * est <= 128:
            chosen.append(c)
            prod_est *= est

    def score_sig(sigs, sigt):
        gs, gt = {}, {}
        for i, s in enumerate(sigs):
            gs.setdefault(s, []).append(i)
        for j, s in enumerate(sigt):
            gt.setdefault(s, []).append(j)
        if len(gs) != len(gt):
            return
        totals = [0] * len(parents)
        for s, sl in gs.items():
            tl = gt.get(s)
            if tl is None or len(tl) != len(sl):
                return
            caps = tuple(sorted(Counter(clones[j] for j in tl).values()))
            if not any(c > 1 for c in caps):
                continue
            for pi, (_p, bof) in enumerate(pdata):
                src = tuple(sorted(Counter(bof[i] for i in sl).values()))
                totals[pi] += _max_split_reward(src, caps)
        for pi, p in enumerate(parents):
            if totals[pi] > best[p]:
                best[p] = totals[pi]

    def rec(k, sigs, sigt):
        if k == len(chosen):
            score_sig(sigs, sigt)
            return
        sc, tc, groups, same_part = chosen[k]
        for mp in _enum_maps(groups, same_part):
            ns = [sigs[i] + (mp[sc[i]],) for i in range(N)]
            nt = [sigt[i] + (tc[i],) for i in range(N)]
            if sorted(ns) == sorted(nt):
                rec(k + 1, ns, nt)

    rec(0, [()] * N, [()] * N)
    return best


def _clone_classes(obs_list):
    mp = {}
    out = []
    for i in range(N):
        sig = tuple(d.bof[i] for d in obs_list)
        cid = mp.get(sig)
        if cid is None:
            cid = len(mp)
            mp[sig] = cid
        out.append(cid)
    return tuple(out)


def _init_candidates(alphabet, obs):
    ci = {c: i for i, c in enumerate(alphabet)}
    active = [(ci[c], obs[c].profile, obs[c].pkey) for c in alphabet
              if c in obs and len(obs[c].profile) > 1]
    singles = []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            if active[i][1] == active[j][1]:
                a, b = sorted((active[i][0], active[j][0]))
                singles.append(Tau(alphabet, ((a, b),)))
    # Group co-partitioned active chars (e.g. opener/closer pairs sharing exact partition).
    by_pkey = {}
    for idx, prof, pk in active:
        by_pkey.setdefault((prof, pk), []).append(idx)
    paired = []
    seen_keys = set()
    pkeys = list(by_pkey.items())
    for i in range(len(pkeys)):
        (prof1, _pk1), grp1 = pkeys[i]
        if len(grp1) < 2:
            continue
        for j in range(i + 1, len(pkeys)):
            (prof2, _pk2), grp2 = pkeys[j]
            if prof1 != prof2 or len(grp2) != len(grp1):
                continue
            if len(grp1) == 2:
                for perm in ((grp2[0], grp2[1]), (grp2[1], grp2[0])):
                    sw = tuple(sorted((tuple(sorted((grp1[0], perm[0]))),
                                       tuple(sorted((grp1[1], perm[1]))))))
                    t = Tau(alphabet, sw)
                    if t.key not in seen_keys:
                        seen_keys.add(t.key)
                        paired.append(t)
    # Also include commuting pairs of disjoint single swaps when count is small.
    if len(singles) <= 10:
        for i in range(len(singles)):
            u = singles[i].swaps[0]
            for j in range(i + 1, len(singles)):
                v = singles[j].swaps[0]
                if len({u[0], u[1], v[0], v[1]}) == 4:
                    t = Tau(alphabet, (u, v))
                    if t.key not in seen_keys:
                        seen_keys.add(t.key)
                        paired.append(t)
    return singles + paired


def run_opaque_learner(alphabet, ask, mode, seed, cap=CAP):
    """Run one discovery mode using strictly opaque per-word partitions.

    Supported modes:
      - 'symmetry_transport': opaque partition-equivariance transport + structured fallback
      - 'random_swap_knockout': identical structured fallback, replacing pi_tau with random swaps
      - 'shortlex_early': lexicographic length 1,2,3... with early stop on full separation
      - 'early_random': multiscale random with early stop on full separation
      - 'spindle_splice_early': Compass spindle splice recombination with early stop
    """
    rng = Random(seed)
    obs = {}
    words = []
    columns = []
    masks = []
    prices = [MISSING] * len(PAIRS)
    resolved = 0
    parents = []
    stats = {}
    meta = {
        "transport_attempts": 0,
        "transport_hits": 0,
        "transport_predicted_splits": 0,
        "transport_actual_splits": 0,
        "fallback_queries": 0,
        "candidates_initial": 0,
        "candidates_final": 0,
        "erasure_suspect": False,
    }

    def query(w):
        nonlocal resolved
        col = tuple(ask(i, w) for i in range(N))
        wo = WordObs(w, col)
        before = resolved
        resolved |= wo.mask
        new_splits = (resolved & ~before).bit_count()
        gain = 0
        price = 16 + len(w)
        for idx in range(len(PAIRS)):
            if (wo.mask >> idx) & 1 and prices[idx] > price:
                gain += prices[idx] - price
                prices[idx] = price
        obs[w] = wo
        words.append(w)
        columns.append(col)
        masks.append(wo.mask)
        if len(w) == 1 or gain > 0:
            parents.append(len(words) - 1)
        return wo, new_splits, gain

    if mode == "shortlex_early":
        gen = ("".join(t) for length in (1, 2, 3) for t in itertools.product(alphabet, repeat=length))
        while len(words) < cap and resolved != ALL_MASK:
            w = next(gen)
            query(w)
        return words, columns, resolved, meta

    if mode == "early_random":
        for c in alphabet:
            if len(words) >= cap or resolved == ALL_MASK:
                break
            query(c)
        while len(words) < cap and resolved != ALL_MASK:
            length = rng.choice((2, 3, 4, 6, 8, 12, 16, 24, 32))
            w = "".join(rng.choices(alphabet, k=length))
            if w in obs:
                continue
            query(w)
        return words, columns, resolved, meta

    if mode == "spindle_splice_early":
        for c in alphabet:
            if len(words) >= cap or resolved == ALL_MASK:
                break
            query(c)
        while len(words) < cap and resolved != ALL_MASK:
            k = len(words)
            edit = None
            w = None
            if k >= len(alphabet) + 8 and (k % 5) and parents:
                offers = {}
                for _ in range(128):
                    i, j = rng.choices(parents, k=2)
                    a, b = words[i], words[j]
                    left, right = sorted(rng.sample(range(len(b) + 1), 2))
                    gap = rng.randrange(len(a) + 1)
                    cand = a[:gap] + b[left:right] + a[gap:]
                    if len(cand) > LIMIT or cand in obs or cand in offers or not cand:
                        continue
                    kind = str((int(gap == 0), int(gap == len(a)),
                                int(right - left == len(b)),
                                min(3, len(cand).bit_length() - 1)))
                    offers[cand] = (i, j, left, right, gap, kind)
                    if len(offers) == 24:
                        break
                if offers:
                    def score_offer(cw):
                        ii, jj, _l, _r, _g, kd = offers[cw]
                        pr = 16 + len(cw)
                        val = 0
                        mi, mj = masks[ii], masks[jj]
                        for pidx in range(len(PAIRS)):
                            if prices[pidx] > pr:
                                fk = kd + str(2 * ((mi >> pidx) & 1) + ((mj >> pidx) & 1))
                                yes, tot = stats.get(fk, (0, 0))
                                val += (prices[pidx] - pr) * ((yes + 1) * 65536 // (tot + 2))
                        return (val, -len(cw), cw)
                    w = max(offers, key=score_offer)
                    edit = offers[w]
            if w is None:
                while True:
                    length = rng.choice((2, 3, 4, 6, 8, 12, 16, 24, 32))
                    cand = "".join(rng.choices(alphabet, k=length))
                    if cand not in obs:
                        w = cand
                        break
            wo, _ns, _g = query(w)
            if edit is not None:
                ii, jj, _l, _r, _g, kd = edit
                mi, mj = masks[ii], masks[jj]
                for pidx in range(len(PAIRS)):
                    fk = kd + str(2 * ((mi >> pidx) & 1) + ((mj >> pidx) & 1))
                    row = stats.setdefault(fk, [0, 0])
                    row[0] += (wo.mask >> pidx) & 1
                    row[1] += 1
        return words, columns, resolved, meta

    # Modes: 'symmetry_transport' and 'random_swap_knockout' (identical Phase 1 + Phase 3!).
    for c in alphabet:
        if len(words) >= cap or resolved == ALL_MASK:
            break
        query(c)

    cands = _init_candidates(alphabet, obs) if mode == "symmetry_transport" else []
    meta["candidates_initial"] = len(cands)

    # Identify active chars (nontrivial single-char partition) vs remaining alphabet,
    # strictly reference-order-invariant (sorted by alphabet order).
    active_chars = [c for c in alphabet if c in obs and len(obs[c].profile) > 1]
    inert_chars = [c for c in alphabet if c not in active_chars]
    pool_chars = active_chars + inert_chars[:2] if active_chars else list(alphabet)

    def next_explore_word():
        # Exact Compass spindle_splice exploration schedule (domain-agnostic).
        k = len(words)
        if k >= len(alphabet) + 8 and (k % 5) and parents:
            offers = {}
            for _ in range(128):
                i, j = rng.choices(parents, k=2)
                a, b = words[i], words[j]
                left, right = sorted(rng.sample(range(len(b) + 1), 2))
                gap = rng.randrange(len(a) + 1)
                cand = a[:gap] + b[left:right] + a[gap:]
                if len(cand) > LIMIT or cand in obs or cand in offers or not cand:
                    continue
                kind = str((int(gap == 0), int(gap == len(a)),
                            int(right - left == len(b)),
                            min(3, len(cand).bit_length() - 1)))
                offers[cand] = (i, j, left, right, gap, kind)
                if len(offers) == 24:
                    break
            if offers:
                def score_offer(cw):
                    ii, jj, _l, _r, _g, kd = offers[cw]
                    pr = 16 + len(cw)
                    val = 0
                    mi, mj = masks[ii], masks[jj]
                    for pidx in range(len(PAIRS)):
                        if prices[pidx] > pr:
                            fk = kd + str(2 * ((mi >> pidx) & 1) + ((mj >> pidx) & 1))
                            yes, tot = stats.get(fk, (0, 0))
                            val += (prices[pidx] - pr) * ((yes + 1) * 65536 // (tot + 2))
                    return (val, -len(cw), cw)
                w = max(offers, key=score_offer)
                return w, offers[w]
        for _ in range(256):
            length = rng.choice((2, 3, 4, 6, 8, 12, 16, 24, 32))
            w = "".join(rng.choices(alphabet, k=length))
            if w and w not in obs and len(w) <= LIMIT:
                return w, None
        return None, None

    def prune_cands():
        nonlocal cands
        alive = []
        for tau in cands:
            ok = True
            for w, dx in obs.items():
                tw = tau.apply(w)
                if tw != w:
                    dy = obs.get(tw)
                    if dy is not None and dy.profile != dx.profile:
                        ok = False
                        break
            if ok:
                alive.append(tau)
        cands = alive

    def choose_transport():
        if mode == "random_swap_knockout":
            # Causal knockout: apply uniform random single/paired char swap to a split-gaining parent.
            usable = [words[i] for i in parents if len(words[i]) >= 2]
            if not usable:
                return None
            for _ in range(24):
                w = rng.choice(usable)
                a, b = sorted(rng.sample(range(len(alphabet)), 2))
                tw = Tau(alphabet, ((a, b),)).apply(w)
                if tw != w and tw not in obs and len(tw) <= LIMIT:
                    return (1, 1, tw, w)
            return None

        if not cands:
            return None
        clones = _clone_classes(list(obs.values()))
        # Only transport words that actually split at least one pair (len >= 2).
        split_words = [w for w in words if len(w) >= 2 and obs[w].mask]
        if not split_words:
            return None
        best_opt = None
        for tau in cands:
            valid_parents = [w for w in split_words
                             if tau.apply(w) != w and tau.apply(w) not in obs and len(w) <= LIMIT]
            if not valid_parents:
                continue
            preds = predict_tau_splits(obs, tau, valid_parents, clones)
            if preds is None:
                continue
            for w in valid_parents:
                p = preds.get(w, 0)
                if p > 0:
                    tw = tau.apply(w)
                    # Reference-order-invariant key: max predicted splits, simpler tau, shorter target.
                    key = (-p, len(tau.swaps), len(tw), tw, tau.key, w)
                    if best_opt is None or key < best_opt[0]:
                        best_opt = (key, p, len(tau.swaps), tw, w)
        if best_opt is None:
            return None
        return best_opt[1], best_opt[2], best_opt[3], best_opt[4]

    while len(words) < cap and resolved != ALL_MASK:
        ch = choose_transport()
        if ch is not None:
            pred, _tlen, target, _parent = ch
            meta["transport_attempts"] += 1
            meta["transport_predicted_splits"] += pred
            _wo, new_splits, _g = query(target)
            meta["transport_actual_splits"] += new_splits
            if new_splits > 0:
                meta["transport_hits"] += 1
        else:
            target, edit = next_explore_word()
            if target is None:
                break
            meta["fallback_queries"] += 1
            wo, _ns, _g = query(target)
            if edit is not None:
                ii, jj, _l, _r, _g2, kd = edit
                mi, mj = masks[ii], masks[jj]
                for pidx in range(len(PAIRS)):
                    fk = kd + str(2 * ((mi >> pidx) & 1) + ((mj >> pidx) & 1))
                    row = stats.setdefault(fk, [0, 0])
                    row[0] += (wo.mask >> pidx) & 1
                    row[1] += 1
        if mode == "symmetry_transport":
            prune_cands()

    if mode == "symmetry_transport":
        prune_cands()
        meta["candidates_final"] = len(cands)
        if resolved != ALL_MASK and choose_transport() is None:
            meta["erasure_suspect"] = True
    return words, columns, resolved, meta
