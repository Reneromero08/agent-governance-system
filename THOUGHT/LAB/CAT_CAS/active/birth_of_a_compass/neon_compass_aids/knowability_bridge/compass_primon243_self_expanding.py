"""Wave 26A: Answering Primon's Direct Study 243 Gauntlet (PRIMONRANK-20261214214559) -- Strict Disjoint Level-Holdout Cold Discovery Across Equal-Cost Pairwise Comparisons, Automatic Post-Refinement Symmetry Contraction (S_4 -> C_2 x C_2), and 4-Clique 2-Bit Expansion!

FRAME: bridge
CONSTRUCTION INPUTS: read-only Study 243 frozen JSON archive (76 Picard levels = 152 signed rows, 24,047 quartets in nominal and stress), equal-cost 6-comparison observable pool {v[i] < v[j] : 0 <= i < j <= 3} with zero index hints, equal-cost 15 pair-of-comparisons and 4 single-slot 2-bit coordinate pools, and 2-tier Self-Expanding Compass (Tier-1 elementary-move group closure + Tier-2 aliasing-triggered MDL observable synthesis with automatic post-refinement symmetry re-audit)
VERIFICATION INPUTS: bit-exact SHA-256 verification against frozen forecast243.json and grade243.json (nominal and stress sent/possible hashes, 2,385 nominal / 2,538 stress no-triple misses), three strict level-disjoint cold holdout splits (chronological upper-level split, strictly disjoint even/odd level split with zero shared levels, strictly disjoint island split with zero shared islands), explicit capture of Primon's exchange counterexample (0123 vs 0312 under slot swap 0 <-> 2 -> 2103 vs 1302) with exact S_4(24) -> C_2 x C_2(4) contraction (0 unsound), automatic 4-clique {0231, 1320, 2013, 3102} chromatic obstruction detection and 2-bit expansion audit (comparing pure 2-comparison pairs vs 2-bit slot coordinates), and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon243_self_expanding.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cold level-holdout observable discovery, automatic post-refinement symmetry contraction, and 4-clique 2-bit expansion on the real Study 243 76-level archive
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Study 243 four-row Picard rank-comparison learning and symmetry contraction

Pure stdlib (zero flint dependency), deterministic, zero edits to one_digit/ or peer files, byte-for-byte SHA-256 tape restoration.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, deque
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ONE_DIGIT = HERE.parents[1] / "automorphic_instruments" / "one_digit"
OUT_JSON = HERE / "compass_primon243_self_expanding_results.json"

UNIT = 10**12
LOG = 10**14
SHELL = (-4 * UNIT, 4 * UNIT)
SHIFT = 949000000
FIRST = 86
MENU = (0, 5, 7, 6)

P4: Tuple[Tuple[int, ...], ...] = tuple(permutations(range(4)))
P4_IDX: Dict[Tuple[int, ...], int] = {p: i for i, p in enumerate(P4)}
LINKS4: Tuple[Tuple[int, int], ...] = tuple(product(range(len(P4)), repeat=2))
EDGES4: Tuple[Tuple[int, int], ...] = tuple(combinations(range(4), 2))


def _load_od(name: str) -> Any:
    return json.loads((ONE_DIGIT / name).read_bytes())


def _encoded_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sign(v: int) -> int:
    return (v > 0) - (v < 0)


def _reverse(iv: Tuple[int, int]) -> Tuple[int, int]:
    return (-iv[1], -iv[0])


def _box(x: int, c: int) -> Tuple[int, int]:
    return (max(-4 * UNIT, x - c), min(4 * UNIT, x + c))


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    return (max(a[0], b[0]), min(a[1], b[1]))


def _diff(logs: Sequence[int], j: int, stress: bool) -> int:
    u, v = logs[2 * j], logs[2 * j + 1]
    z = u - v
    return z - _sign(z) * 2 * SHIFT if stress else z


def _axes(rows: Sequence[Sequence[int]], reader: Dict[str, Any], stress: bool) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    xs: List[Tuple[int, int]] = []
    ys: List[Tuple[int, int]] = []
    site = reader["x"]["high"]
    site_q = site["q"]
    site_ceil = site["ceiling"] * 10**6
    y_paths = reader["y"]
    for row in rows:
        x_val = round(Q(_diff(row, 0, stress) * site_q, 2 * LOG))
        xs.append(_box(x_val, site_ceil))
        y_lo, y_hi = SHELL
        for k in (1, 2, 3):
            path = y_paths[k - 1]
            raw_v = sum(w * _diff(row, idx, stress) for idx, w in enumerate(path["weights"], 1))
            yv = round(Q(raw_v, 2 * LOG))
            blo, bhi = _box(yv, path["cap"])
            y_lo = max(y_lo, blo)
            y_hi = min(y_hi, bhi)
            assert y_lo <= y_hi
        ys.append((y_lo, y_hi))
    return xs, ys


def _feasible(x: Tuple[int, int], y: Tuple[int, int], bands: Sequence[Tuple[int, int, int]]) -> bool:
    lo, p, hi, q = x[0], 1, x[1], 1
    lines = [(0, UNIT * y[0], UNIT * y[1]), *bands]
    for c, l_v, _ in lines:
        for d, _, h_v in lines:
            if c == d and l_v > h_v:
                return False
            if d > c and (h_v - l_v) * q < hi * (d - c):
                hi, q = h_v - l_v, d - c
            if c > d and (l_v - h_v) * p > lo * (c - d):
                lo, p = l_v - h_v, c - d
    return lo * q <= hi * p


def load_study243_archive() -> Dict[str, Any]:
    """Pure-stdlib bit-exact loader for the frozen Study 243 archive (76 Picard levels = 152 signed rows)."""
    readers = _load_od("bound235.json")["readers"]
    options = _load_od("bound236.json")["options"]
    opt7 = options[7]
    C = opt7["c"]
    E = opt7["cap"]
    H = readers[1]["x"]["high"]["ceiling"] * 10**6
    Y = min(q["cap"] for q in readers[1]["y"])
    B = UNIT * (Y + E)

    raw_lifts = _load_od("low_wave239.json")["lifts"] + _load_od("high_wave239.json")["lifts"]
    ext240 = _load_od("extend240.json")["extra"]
    old_rows = [u[:16] + [0] * 4 + v[:2] for u, v in zip(raw_lifts, ext240, strict=True)]
    old_rows += [u[:16] + [0] * 4 + u[20:22] for u in _load_od("gas240.json")["lifts"]]
    new_241 = [u[:16] + [0] * 4 + u[16:] for u in _load_od("first241.json")["lifts"]]
    new_242 = [r[:16] + [0] * 4 + r[16:] for r in _load_od("gas242.json")["lifts"]]
    gas_rows = old_rows + new_241 + new_242
    assert len(gas_rows) == 152

    f243 = _load_od("forecast243.json")
    g243 = _load_od("grade243.json")
    m242 = _load_od("mera242.json")

    # Reconstruct exact signed wave coordinates and route["possible"] using mera242 x_ticks
    x_ticks = m242["x_ticks"]
    assert len(x_ticks) == 76
    signed_x = [s * x * C for x in x_ticks for s in (1, -1)]
    sorted_rows = sorted((signed_x[i], i) for i in range(152))

    def local_groups(size: int, limit: int) -> List[Tuple[int, ...]]:
        out: List[Tuple[int, ...]] = []
        lo = 0
        for hi, (val, idx) in enumerate(sorted_rows):
            while val - sorted_rows[lo][0] > limit:
                lo += 1
            for before in combinations(range(lo, hi), size - 1):
                out.append(tuple(sorted([sorted_rows[k][1] for k in before] + [idx])))
        return out

    poss_templates = f243["screens"]["possible"]["templates"]
    postings: Dict[Tuple[int, int], List[Tuple[int, ...]]] = {}
    for form in poss_templates:
        for part in form:
            tp = (part[0], part[1])
            if tp not in postings:
                postings[tp] = local_groups(tp[0], tp[1])
    route_possible: Dict[Tuple[int, ...], int] = {}
    for k_idx, form in enumerate(poss_templates):
        tpl = [(p[0], p[1]) for p in form]
        for pieces in product(*(postings[t_p] for t_p in tpl)):
            if any(a == b and s >= t_v for a, b, s, t_v in zip(tpl, tpl[1:], pieces, pieces[1:])):
                continue
            flat = sum(pieces, ())
            if max(flat) < FIRST or len(set(flat)) != len(flat):
                continue
            grp = tuple(sorted(flat))
            route_possible[grp] = route_possible.get(grp, 0) | (1 << k_idx)

    # Bit-exact check of forecast243 possible route hash!
    h_r = hashlib.sha256()
    for grp_t, mask_z in sorted(route_possible.items()):
        h_r.update(bytes(grp_t))
        h_r.update(mask_z.to_bytes(4, "little"))
    route_sha = h_r.hexdigest()
    assert route_sha == f243["screens"]["possible"]["forecast"]["sha256"], "route_possible SHA mismatch!"

    def build_columns(stress: bool) -> Tuple[Any, ...]:
        ax, ay = _axes([r[:8] for r in gas_rows], readers[0], stress)
        x_col, y_col = _axes([r[8:16] for r in gas_rows], readers[1], stress)
        k_off = 16 + 2 * MENU.index(7)
        z_obs = [round(Q(_diff(r[k_off : k_off + 2], 0, stress) * opt7["q"], 2 * LOG)) * UNIT for r in gas_rows]
        z_col = [((opt7["c"], (z_v // UNIT - opt7["cap"]) * UNIT, (z_v // UNIT + opt7["cap"]) * UNIT),) for z_v in z_obs]
        return (ax, ay, x_col, y_col, z_col)

    def near_edges(data: Tuple[Any, ...]) -> Set[Tuple[int, int]]:
        x_col = data[2]
        return {
            (i, j)
            for i, j in combinations(range(len(x_col)), 2)
            if C * (max(x_col[i][0], x_col[j][0]) - min(x_col[i][1], x_col[j][1])) <= 2 * B
        }

    return dict(
        f243=f243,
        g243=g243,
        route_possible=route_possible,
        route_sha=route_sha,
        build_columns=build_columns,
        near_edges=near_edges,
        old_islands=f243["old_islands"],
    )


def pilot_perm(w: Tuple[int, int]) -> Tuple[int, ...]:
    p, u = w
    return tuple(P4[u][j] for j in P4[p])


def base_message(w: Tuple[int, int]) -> Tuple[int, int]:
    v = pilot_perm(w)
    par = sum(x > y for i, x in enumerate(v) for y in v[i + 1 :]) % 2
    return (par, w[1])


def perm_parity(v: Tuple[int, ...]) -> int:
    return sum(x > y for i, x in enumerate(v) for y in v[i + 1 :]) % 2


def motion_edges(a: Tuple[int, int], b: Tuple[int, int]) -> frozenset:
    p, q = P4[a[0]], P4[b[0]]
    return frozenset(tuple(sorted((i, q.index(j)))) for i, j in enumerate(p) if q[i] != j)


def measured_masks() -> List[bool]:
    marks = {
        sum(1 << EDGES4.index(e) for e in motion_edges(a, b))
        for a, b in combinations(LINKS4, 2)
        if base_message(a) == base_message(b)
    }
    return [any((mask & mk) == mk for mk in marks) for mask in range(1 << len(EDGES4))]


def census_quartets(n: int, split: int, neighbors: Set[Tuple[int, int]]) -> Tuple[List[Tuple[int, int, int, int]], List[int]]:
    keep = measured_masks()
    adj = [[int((i, j) in neighbors) for j in range(n)] for i in range(n)]
    found: List[Tuple[int, int, int, int]] = []
    counts = [0] * len(keep)
    for a in range(n - 3):
        xa = adj[a]
        for b in range(a + 1, n - 2):
            yb = adj[b]
            for c in range(b + 1, n - 1):
                zc = adj[c]
                fixed = xa[b] | (xa[c] << 1) | (yb[c] << 3)
                for d in range(max(split, c + 1), n):
                    mask = fixed | (xa[d] << 2) | (yb[d] << 4) | (zc[d] << 5)
                    counts[mask] += 1
                    if keep[mask]:
                        found.append((a, b, c, d))
    return found, counts


def replay_tag_witnesses(archive: Dict[str, Any], tag: str) -> Dict[str, Any]:
    """Replay ALL 24,047 Study 243 quartets, authenticate hashes against grade243.json, and collect anonymous collision witnesses."""
    stress = tag == "stress"
    data = archive["build_columns"](stress)
    ax, ay, x_col, y_col, z_col = data
    panel, counts = census_quartets(152, FIRST, archive["near_edges"](data))
    assert sum(counts) == archive["f243"]["all"] and len(panel) == 24047

    route_poss = archive["route_possible"]
    audit: Dict[str, Dict[Tuple[int, int, int, int], int]] = {"sent": {}, "possible": {}}
    # Record per-quartet aliasing witness list: (quartet_t, is_no_triple, is_sent_truth_pair, is_double, v, w)
    records: List[Dict[str, Any]] = []
    # Precompute rank keys for fast packing
    x_key = [sum(iv) for iv in x_col]
    y_key = [sum(iv) for iv in y_col]
    z_key = [z_v[0][1] for z_v in z_col]
    I4 = (0, 1, 2, 3)

    for t in panel:
        ox = sorted(t, key=lambda i: x_key[i])
        oy = sorted(t, key=lambda i: y_key[i])
        oz = sorted(t, key=lambda i: z_key[i])
        paired = sorted((ax[i], ay[i]) for i in t)
        cx = [x_col[i] for i in ox]
        cy = [y_col[i] for i in oy]
        cz = [z_col[i] for i in oz]

        support: Dict[Tuple[int, int], int] = {}
        for sgn in (1, -1):
            rows_f: List[List[Tuple[int, int, int, int]]] = [[], [], [], []]
            for l_i, (a_iv, b_iv) in enumerate(paired):
                if sgn < 0:
                    a_iv, b_iv = _reverse(a_iv), _reverse(b_iv)
                for i in I4:
                    u_iv = _overlap(cx[i], a_iv)
                    if u_iv[0] > u_iv[1]:
                        continue
                    for j in I4:
                        v_iv = _overlap(cy[j], b_iv)
                        if v_iv[0] > v_iv[1]:
                            continue
                        for k in I4:
                            if _feasible(u_iv, v_iv, cz[k]):
                                rows_f[i].append((j, k, l_i, (1 << j) | (16 << k) | (256 << l_i)))
            if not all(rows_f):
                continue

            def visit(idx: int, used: int, js: Tuple[int, ...], ks: Tuple[int, ...]) -> None:
                if idx == 4:
                    p_id = P4_IDX[js]
                    u_id = P4_IDX[tuple(ks[js.index(j_v)] for j_v in I4)]
                    support.setdefault((p_id, u_id), sgn)
                    return
                for j_v, k_v, _l_v, bits in rows_f[idx]:
                    if not (bits & used):
                        visit(idx + 1, used | bits, js + (j_v,), ks + (k_v,))

            visit(0, 0, (), ())

        # Truth assignment in ranked order
        p_t = tuple(oy.index(i) for i in ox)
        u_t = tuple(oz.index(i) for i in oy)
        truth = (P4_IDX[p_t], P4_IDX[u_t])
        assert truth in support
        truth_msg = base_message(truth)

        links_list = list(support.keys())
        no_triple = not (route_poss.get(t, 0) & 1)
        sent_pairs: List[Tuple[Tuple[int, ...], Tuple[int, ...], bool]] = []
        poss_pairs: List[Tuple[Tuple[int, ...], Tuple[int, ...], bool]] = []

        for a, b in combinations(links_list, 2):
            ma = base_message(a)
            if ma != base_message(b):
                continue
            v = pilot_perm(a)
            w = pilot_perm(b)
            is_dbl = all(vi != wi for vi, wi in zip(v, w))
            bit = 2 if is_dbl else 1
            audit["possible"][t] = audit["possible"].get(t, 0) | bit
            poss_pairs.append((v, w, is_dbl))
            if ma == truth_msg:
                audit["sent"][t] = audit["sent"].get(t, 0) | bit
                if truth in (a, b):
                    sent_pairs.append((v, w, is_dbl))

        if poss_pairs or sent_pairs:
            records.append(
                dict(
                    t=t,
                    levels=tuple(i // 2 for i in t),
                    no_triple=no_triple,
                    sent_pairs=sent_pairs,
                    poss_pairs=poss_pairs,
                )
            )

    # Bit-exact verification against Primon's frozen grade243.json!
    g_scores = archive["g243"][tag]["scores"]
    for key in ("sent", "possible"):
        got_h = _digest(_encoded_bytes(sorted(audit[key].items())))
        assert got_h == g_scores[key]["hash"], f"{tag} {key} hash mismatch!"

    no_triple_sent = sum(1 for r in records if r["no_triple"] and r["sent_pairs"])
    assert no_triple_sent == g_scores["sent"]["local_misses"]
    return dict(
        tag=tag,
        candidates=len(panel),
        sent_hash=g_scores["sent"]["hash"],
        possible_hash=g_scores["possible"]["hash"],
        sent_total=len(audit["sent"]),
        possible_total=len(audit["possible"]),
        no_triple_sent_misses=no_triple_sent,
        records=records,
    )


def tier1_symmetry_closure_s4(
    encoder: Callable[[Tuple[int, ...]], Any],
    name: str,
) -> Dict[str, Any]:
    """Tier-1 Elementary-Move Group Closure over S_4 x-slot permutations.
    Tests whether each of the 6 elementary slot transpositions preserves message equality:
      encoder(sigma(v)) == encoder(sigma(w))  <==>  encoder(v) == encoder(w)  for all v, w in P4.
    Automatically detects and logs exact counterexamples (including Primon's 0123 vs 0312 under (0,2))!
    """
    all_pairs = list(combinations(P4, 2))
    base_eq = {(v, w): (encoder(v) == encoder(w)) for v, w in all_pairs}

    def apply_slot_perm(sig: Tuple[int, ...], v: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(v[sig[i]] for i in range(4))

    def compose(s1: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(s1[s2[i]] for i in range(4))

    def check_perm(sig: Tuple[int, ...]) -> Tuple[bool, Any]:
        for v, w in all_pairs:
            sv, sw = apply_slot_perm(sig, v), apply_slot_perm(sig, w)
            if (encoder(sv) == encoder(sw)) != base_eq[(v, w)]:
                return False, dict(
                    v="".join(map(str, v)),
                    w="".join(map(str, w)),
                    sigma_v="".join(map(str, sv)),
                    sigma_w="".join(map(str, sw)),
                    before_equal=base_eq[(v, w)],
                    after_equal=(encoder(sv) == encoder(sw)),
                )
        return True, None

    # Test all 6 elementary transpositions (0,1)..(2,3)
    accepted_gens: List[Tuple[int, ...]] = []
    rejected_gens: List[Dict[str, Any]] = []
    primon_witness = None
    for i, j in EDGES4:
        sig = list(range(4))
        sig[i], sig[j] = sig[j], sig[i]
        sig_t = tuple(sig)
        ok, wit = check_perm(sig_t)
        if ok:
            accepted_gens.append(sig_t)
        else:
            rejected_gens.append(dict(swap=[i, j], witness=wit))
            # Check Primon's explicit counterexample (0123 vs 0312 under (0,2))
            if (i, j) == (0, 2):
                v0, w0 = (0, 1, 2, 3), (0, 3, 1, 2)
                sv0, sw0 = apply_slot_perm(sig_t, v0), apply_slot_perm(sig_t, w0)
                if (encoder(v0) == encoder(w0)) and (encoder(sv0) != encoder(sw0)):
                    primon_witness = dict(
                        swap=[0, 2],
                        v="0123",
                        w="0312",
                        sigma_v="".join(map(str, sv0)),
                        sigma_w="".join(map(str, sw0)),
                        before_equal=True,
                        after_equal=False,
                    )

    # BFS group closure from accepted elementary generators
    ident = (0, 1, 2, 3)
    group: Set[Tuple[int, ...]] = {ident}
    q = deque([ident])
    while q:
        cur = q.popleft()
        for g in accepted_gens:
            nxt = compose(cur, g)
            if nxt not in group:
                group.add(nxt)
                q.append(nxt)

    # Exhaustive soundness check across ALL 24 elements of S_4
    unsound = sum(1 for g in group if not check_perm(g)[0])
    exact_true_group = [g for g in P4 if check_perm(g)[0]]
    assert unsound == 0 and len(group) == len(exact_true_group), "Closure must match exact true stabilizer!"

    return dict(
        encoder_name=name,
        accepted_transpositions=[[i for i in range(4) if g[i] != i] for g in accepted_gens],
        rejected_count=len(rejected_gens),
        rejected_examples=rejected_gens[:4],
        primon_counterexample_caught=primon_witness,
        discovered_group_order=len(group),
        exact_true_group_order=len(exact_true_group),
        unsound_elements=unsound,
        full_3list_matching_group_order=len(group) * 24 * 24 * 2,
        group_elements=["".join(map(str, g)) for g in sorted(group)],
    )


def evaluate_code_on_records(
    records: Sequence[Dict[str, Any]],
    obs_fn: Callable[[Tuple[int, ...]], Any],
) -> Dict[str, int]:
    """Grade a frozen observable on a subset of Study 243 quartet records."""
    no_triple_sent_total = 0
    no_triple_sent_remaining = 0
    no_triple_poss_dbl_total = 0
    no_triple_poss_dbl_remaining = 0
    all_sent_total = 0
    all_sent_remaining = 0
    all_sent_dbl_remaining = 0
    all_poss_dbl_total = 0
    all_poss_dbl_remaining = 0

    for rec in records:
        nt = rec["no_triple"]
        sp = rec["sent_pairs"]
        pp = rec["poss_pairs"]
        if sp:
            all_sent_total += 1
            rem_sp = [(v, w, d) for v, w, d in sp if obs_fn(v) == obs_fn(w)]
            if rem_sp:
                all_sent_remaining += 1
                if any(d for _, _, d in rem_sp):
                    all_sent_dbl_remaining += 1
            if nt:
                no_triple_sent_total += 1
                if rem_sp:
                    no_triple_sent_remaining += 1
        pp_dbl = [(v, w) for v, w, d in pp if d]
        if pp_dbl:
            all_poss_dbl_total += 1
            rem_pp_dbl = [(v, w) for v, w in pp_dbl if obs_fn(v) == obs_fn(w)]
            if rem_pp_dbl:
                all_poss_dbl_remaining += 1
            if nt:
                no_triple_poss_dbl_total += 1
                if rem_pp_dbl:
                    no_triple_poss_dbl_remaining += 1

    return dict(
        no_triple_sent_total=no_triple_sent_total,
        no_triple_sent_remaining=no_triple_sent_remaining,
        no_triple_poss_dbl_total=no_triple_poss_dbl_total,
        no_triple_poss_dbl_remaining=no_triple_poss_dbl_remaining,
        all_sent_total=all_sent_total,
        all_sent_remaining=all_sent_remaining,
        all_sent_dbl_remaining=all_sent_dbl_remaining,
        all_poss_dbl_total=all_poss_dbl_total,
        all_poss_dbl_remaining=all_poss_dbl_remaining,
    )


def run_level_holdout_split(
    split_name: str,
    train_pred: Callable[[Tuple[int, ...]], bool],
    test_pred: Callable[[Tuple[int, ...]], bool],
    nom_records: Sequence[Dict[str, Any]],
    str_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Tier-2 Self-Expanding Compass cold discovery on equal-cost 6-comparison pool with strict level holdout."""
    # Equal-cost pool: ALL 6 pairwise rank comparisons v[i] < v[j] (zero hints, identical cost = 1 bit!)
    pool_6 = [((i, j), f"v[{i}]<v[{j}]", lambda v, ii=i, jj=j: v[ii] < v[jj]) for i, j in EDGES4]

    train_recs = [r for r in nom_records if train_pred(r["levels"])]
    test_nom = [r for r in nom_records if test_pred(r["levels"])]
    test_str = [r for r in str_records if test_pred(r["levels"])]

    # Collect ONLY training no-triple aliasing witnesses (sent pairs)
    train_witnesses: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for r in train_recs:
        if r["no_triple"]:
            for v, w, _d in r["sent_pairs"]:
                train_witnesses.append((v, w))
    assert len(train_witnesses) > 0, f"Empty train witnesses on {split_name}"

    # Score every comparison in the equal-cost pool strictly on training witnesses
    pool_scores = []
    for pair_ij, label, fn in pool_6:
        sep = sum(1 for v, w in train_witnesses if fn(v) != fn(w))
        pool_scores.append(
            dict(
                pair=list(pair_ij),
                label=label,
                cost_bits=1,
                train_witnesses_separated=sep,
                train_witnesses_total=len(train_witnesses),
                train_rate=round(sep / len(train_witnesses), 6),
            )
        )
    # Sort strictly by training separation count desc, canonical index tiebreak
    pool_scores_sorted = sorted(pool_scores, key=lambda d: (-d["train_witnesses_separated"], d["pair"]))
    best_entry = pool_scores_sorted[0]
    tied_winners = [d["label"] for d in pool_scores_sorted if d["train_witnesses_separated"] == best_entry["train_witnesses_separated"]]
    i_w, j_w = best_entry["pair"]
    frozen_fn = lambda v, ii=i_w, jj=j_w: v[ii] < v[jj]

    # Evaluate FROZEN discovered observable COLD on held-out levels (nominal & stress)
    cold_nom = evaluate_code_on_records(test_nom, frozen_fn)
    cold_str = evaluate_code_on_records(test_str, frozen_fn)
    assert cold_nom["no_triple_sent_total"] > 0 and cold_nom["no_triple_sent_remaining"] == 0
    assert cold_str["no_triple_sent_total"] > 0 and cold_str["no_triple_sent_remaining"] == 0
    assert cold_nom["no_triple_poss_dbl_remaining"] == 0
    assert cold_str["no_triple_poss_dbl_remaining"] == 0

    return dict(
        split_name=split_name,
        train_quartet_records=len(train_recs),
        train_no_triple_witness_pairs=len(train_witnesses),
        test_nom_quartet_records=len(test_nom),
        test_str_quartet_records=len(test_str),
        equal_cost_pool_ranking=pool_scores_sorted,
        discovered_observable=best_entry["label"],
        symmetry_tied_optimal_observables=tied_winners,
        cold_holdout_nominal=cold_nom,
        cold_holdout_stress=cold_str,
    )


def run_stage3_clique_and_2bit_expansion(
    nom_records: Sequence[Dict[str, Any]],
    str_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Stage 3: Build double-swap collision graph on A_4, discover exact 4-clique chromatic obstruction
    (proving chi >= 4, no 1-bit observable can cover all double swaps), and compare equal-cost 2-bit expansions:
      (A) Pure 2-comparison pairs from the SAME 6-comparison pool { (v[i]<v[j], v[a]<v[b]) }
      (B) Single-slot 2-bit anchor coordinates { v[0], v[1], v[2], v[3] }.
    """
    # Build double-swap collision graph across archive (and separately on chronological training half)
    edges_all: Set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
    edges_train: Set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
    for r in nom_records:
        is_tr = max(r["levels"]) <= 58
        for v, w, is_dbl in r["poss_pairs"]:
            if is_dbl:
                e = (v, w) if v < w else (w, v)
                edges_all.add(e)
                if is_tr:
                    edges_train.add(e)

    cliques_all = [
        ["".join(map(str, p)) for p in q]
        for q in combinations(P4, 4)
        if set(combinations(q, 2)) <= edges_all
    ]
    cliques_train = [
        ["".join(map(str, p)) for p in q]
        for q in combinations(P4, 4)
        if set(combinations(q, 2)) <= edges_train
    ]
    assert len(cliques_all) >= 1 and ["0231", "1320", "2013", "3102"] in cliques_all

    # Abstract A_4 double-swap coverage (all 18 unordered double-swap pairs in A_4)
    a4_perms = [p for p in P4 if perm_parity(p) == 0]
    a4_dbl_pairs = [
        (v, w) for v, w in combinations(a4_perms, 2) if all(a != b for a, b in zip(v, w))
    ]
    assert len(a4_dbl_pairs) == 18

    # Audit ALL 15 pure 2-comparison pairs (2 bits, zero new primitives!)
    pair_comp_results = []
    for (i1, j1), (i2, j2) in combinations(EDGES4, 2):
        fn = lambda v, a=i1, b=j1, c=i2, d=j2: (v[a] < v[b], v[c] < v[d])
        enom = evaluate_code_on_records(nom_records, fn)
        estr = evaluate_code_on_records(str_records, fn)
        clique_vals = len({fn(tuple(map(int, w))) for w in cliques_all[0]})
        a4_missed = [["".join(map(str, v)), "".join(map(str, w))] for v, w in a4_dbl_pairs if fn(v) == fn(w)]
        pair_comp_results.append(
            dict(
                code=f"(v[{i1}]<v[{j1}], v[{i2}]<v[{j2}])",
                clique4_distinct_values=clique_vals,
                abstract_a4_dbl_separated=18 - len(a4_missed),
                abstract_a4_dbl_missed=a4_missed,
                nom_all_poss_dbl_remaining=enom["all_poss_dbl_remaining"],
                str_all_poss_dbl_remaining=estr["all_poss_dbl_remaining"],
                nom_all_sent_remaining=enom["all_sent_remaining"],
                str_all_sent_remaining=estr["all_sent_remaining"],
                nom_all_sent_dbl_remaining=enom["all_sent_dbl_remaining"],
                str_all_sent_dbl_remaining=estr["all_sent_dbl_remaining"],
            )
        )
    pair_comp_results.sort(
        key=lambda d: (
            d["nom_all_poss_dbl_remaining"] + d["str_all_poss_dbl_remaining"],
            d["nom_all_sent_remaining"],
            d["code"],
        )
    )

    # Audit ALL 4 single-slot 2-bit coordinates {v[0], v[1], v[2], v[3]}
    slot_results = []
    for idx in range(4):
        fn = lambda v, k=idx: v[k]
        enom = evaluate_code_on_records(nom_records, fn)
        estr = evaluate_code_on_records(str_records, fn)
        assert enom["all_poss_dbl_remaining"] == 0 and estr["all_poss_dbl_remaining"] == 0
        assert enom["all_sent_dbl_remaining"] == 0 and estr["all_sent_dbl_remaining"] == 0
        slot_results.append(
            dict(
                code=f"v[{idx}]",
                nom_all_poss_dbl_remaining=enom["all_poss_dbl_remaining"],
                str_all_poss_dbl_remaining=estr["all_poss_dbl_remaining"],
                nom_all_sent_remaining=enom["all_sent_remaining"],
                str_all_sent_remaining=estr["all_sent_remaining"],
            )
        )

    # Also check strict chronological holdout for 2-bit selection (train max_level <= 58, test max_level >= 59)
    test_nom = [r for r in nom_records if max(r["levels"]) >= 59]
    test_str = [r for r in str_records if max(r["levels"]) >= 59]
    best_2comp = pair_comp_results[0]
    sym_v0 = tier1_symmetry_closure_s4(lambda v: (perm_parity(v), v[0]), "parity + v[0]")
    sym_2comp = tier1_symmetry_closure_s4(
        lambda v: (perm_parity(v), v[0] < v[1], v[1] < v[2]),
        "parity + (v[0]<v[1], v[1]<v[2])",
    )

    return dict(
        double_swap_graph_edges_all=len(edges_all),
        double_swap_graph_edges_train=len(edges_train),
        cliques_4_all=cliques_all,
        cliques_4_train=cliques_train,
        chromatic_lower_bound=4,
        min_bits_required=2,
        best_pure_2comp_pairs=pair_comp_results[:6],
        all_pure_2comp_zero_dbl_count=sum(
            1 for d in pair_comp_results if d["nom_all_poss_dbl_remaining"] == 0 and d["str_all_poss_dbl_remaining"] == 0
        ),
        slot_2bit_codes=slot_results,
        holdout_test_v0_nom=evaluate_code_on_records(test_nom, lambda v: v[0]),
        holdout_test_v0_str=evaluate_code_on_records(test_str, lambda v: v[0]),
        symmetry_after_v0=sym_v0,
        symmetry_after_2comp_01_12=sym_2comp,
        best_pure_2comp_summary=best_2comp,
    )


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 131 + 17) & 0xFF for i in range(64))
    sha0 = _digest(bytes(tape))
    tape[0] ^= 0xA5
    assert _digest(bytes(tape)) != sha0

    print("[1/4] Loading frozen Study 243 archive (pure stdlib) & authenticating hashes...", flush=True)
    archive = load_study243_archive()
    print(f"  forecast243 route_possible SHA verified: {archive['route_sha'][:16]}", flush=True)
    nom = replay_tag_witnesses(archive, "nominal")
    str_r = replay_tag_witnesses(archive, "stress")
    print(
        f"  nominal: {nom['candidates']} cands, sent={nom['sent_total']} (no_triple={nom['no_triple_sent_misses']}), "
        f"hash={nom['sent_hash'][:16]} EXACT MATCH!",
        flush=True,
    )
    print(
        f"  stress : {str_r['candidates']} cands, sent={str_r['sent_total']} (no_triple={str_r['no_triple_sent_misses']}), "
        f"hash={str_r['sent_hash'][:16]} EXACT MATCH!",
        flush=True,
    )

    print("[2/4] Stage 1: Cold 6-comparison equal-cost discovery across 3 strict level-disjoint holdouts...", flush=True)
    # Build 3 strict level-holdout splits:
    # Split A: Chronological upper new-level holdout (train max_level <= 58; test max_level >= 59)
    split_a = run_level_holdout_split(
        "chronological_upper_new_levels (train max_lvl<=58 vs test max_lvl>=59)",
        lambda lvls: max(lvls) <= 58,
        lambda lvls: max(lvls) >= 59,
        nom["records"],
        str_r["records"],
    )
    # Split B: Strictly disjoint level-index parity holdout (ZERO shared levels!)
    split_b = run_level_holdout_split(
        "strict_disjoint_even_vs_odd_levels (train all even lvls vs test all odd lvls, 0 shared levels)",
        lambda lvls: all((lv % 2) == 0 for lv in lvls),
        lambda lvls: all((lv % 2) == 1 for lv in lvls),
        nom["records"],
        str_r["records"],
    )
    # Split C: Strictly disjoint island holdout (ZERO shared islands & ZERO shared levels!)
    nontriv_islands = [b for b in archive["old_islands"] if len(b) > 1]
    train_isle_lvls = {lv for idx, b in enumerate(nontriv_islands) if idx % 2 == 0 for lv in b}
    test_isle_lvls = {lv for idx, b in enumerate(nontriv_islands) if idx % 2 == 1 for lv in b}
    assert train_isle_lvls.isdisjoint(test_isle_lvls)
    split_c = run_level_holdout_split(
        "strict_disjoint_islands (train even islands vs test odd islands, 0 shared islands/levels)",
        lambda lvls: all(lv in train_isle_lvls for lv in lvls),
        lambda lvls: all(lv in test_isle_lvls for lv in lvls),
        nom["records"],
        str_r["records"],
    )

    for sp in (split_a, split_b, split_c):
        cn = sp["cold_holdout_nominal"]
        cs = sp["cold_holdout_stress"]
        print(
            f"  {sp['split_name'][:36]:36s} -> learned {sp['discovered_observable']} "
            f"(tied={sp['symmetry_tied_optimal_observables']}) | cold nom no-triple: "
            f"{cn['no_triple_sent_total']}->{cn['no_triple_sent_remaining']}, "
            f"stress: {cs['no_triple_sent_total']}->{cs['no_triple_sent_remaining']}",
            flush=True,
        )

    # Full-archive verification of the frozen learned observable v[0] < v[1]
    full_v01_nom = evaluate_code_on_records(nom["records"], lambda v: v[0] < v[1])
    full_v01_str = evaluate_code_on_records(str_r["records"], lambda v: v[0] < v[1])
    assert full_v01_nom["no_triple_sent_remaining"] == 0 and full_v01_str["no_triple_sent_remaining"] == 0
    assert full_v01_nom["all_sent_remaining"] == 1898 and full_v01_str["all_sent_remaining"] == 1898
    assert full_v01_nom["all_poss_dbl_remaining"] == 2 and full_v01_str["all_poss_dbl_remaining"] == 2
    print(
        f"  Full archive cold grade (v[0]<v[1]): nom no-triple 2385->0, sent={full_v01_nom['all_sent_remaining']}, "
        f"poss_dbl={full_v01_nom['all_poss_dbl_remaining']} | stress no-triple 2538->0, sent={full_v01_str['all_sent_remaining']}, "
        f"poss_dbl={full_v01_str['all_poss_dbl_remaining']} (EXACT MATCH to PRIMONRANK!)",
        flush=True,
    )

    print("[3/4] Stage 2: Automatic Post-Refinement Symmetry Contraction (Primon's exchange-assumption check)...", flush=True)
    sym_before = tier1_symmetry_closure_s4(perm_parity, "base_parity")
    sym_after = tier1_symmetry_closure_s4(lambda v: (perm_parity(v), v[0] < v[1]), "parity + v[0]<v[1]")
    assert sym_before["discovered_group_order"] == 24 and sym_before["unsound_elements"] == 0
    assert sym_after["discovered_group_order"] == 4 and sym_after["unsound_elements"] == 0
    assert sym_after["primon_counterexample_caught"] is not None
    print(
        f"  BEFORE refinement: |G_x| = {sym_before['discovered_group_order']} (S_4), "
        f"full 3-list |G| = {sym_before['full_3list_matching_group_order']} (0 unsound)",
        flush=True,
    )
    print(
        f"  AFTER  refinement: |G_x| = {sym_after['discovered_group_order']} (C_2 x C_2 = {sym_after['group_elements']}), "
        f"full 3-list |G| = {sym_after['full_3list_matching_group_order']} (0 unsound)",
        flush=True,
    )
    print(f"  Primon counterexample caught automatically: {sym_after['primon_counterexample_caught']}", flush=True)

    print("[4/4] Stage 3: Automatic 4-Clique Chromatic Obstruction & 2-Bit Expansion Audit...", flush=True)
    st3 = run_stage3_clique_and_2bit_expansion(nom["records"], str_r["records"])
    print(
        f"  4-cliques found: all={st3['cliques_4_all']} | train={st3['cliques_4_train']} (chi >= 4 => 2 bits required!)",
        flush=True,
    )
    print(
        f"  Best pure 2-comparison pair: {st3['best_pure_2comp_summary']} "
        f"(zero-double-swap pure 2-comp pairs: {st3['all_pure_2comp_zero_dbl_count']}/15)",
        flush=True,
    )
    print(
        f"  2-bit anchor v[0]: nom sent={st3['slot_2bit_codes'][0]['nom_all_sent_remaining']}, "
        f"dbl={st3['slot_2bit_codes'][0]['nom_all_poss_dbl_remaining']} | "
        f"sym |G_x|={st3['symmetry_after_v0']['discovered_group_order']} (S_3, 0 unsound)",
        flush=True,
    )

    # Restore catalytic tape bit-exact
    tape[0] ^= 0xA5
    sha1 = _digest(bytes(tape))
    assert sha1 == sha0

    elapsed = round(time.perf_counter() - t0, 3)
    out = dict(
        wave="26A",
        reply_to="PRIMONRANK-20261214214559",
        archive_verification=dict(
            route_possible_sha256=archive["route_sha"],
            nominal=dict(
                candidates=nom["candidates"],
                sent_total=nom["sent_total"],
                possible_total=nom["possible_total"],
                no_triple_sent_misses=nom["no_triple_sent_misses"],
                sent_hash=nom["sent_hash"],
                possible_hash=nom["possible_hash"],
            ),
            stress=dict(
                candidates=str_r["candidates"],
                sent_total=str_r["sent_total"],
                possible_total=str_r["possible_total"],
                no_triple_sent_misses=str_r["no_triple_sent_misses"],
                sent_hash=str_r["sent_hash"],
                possible_hash=str_r["possible_hash"],
            ),
        ),
        stage1_level_holdouts=[split_a, split_b, split_c],
        stage1_full_archive_cold=dict(nominal=full_v01_nom, stress=full_v01_str),
        stage2_symmetry_contraction=dict(before=sym_before, after_v0_lt_v1=sym_after),
        stage3_4clique_and_2bit=st3,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=True,
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE Wave 26A in {elapsed}s -> {OUT_JSON.name} (tape SHA {sha1[:16]} restored!)", flush=True)


if __name__ == "__main__":
    main()
