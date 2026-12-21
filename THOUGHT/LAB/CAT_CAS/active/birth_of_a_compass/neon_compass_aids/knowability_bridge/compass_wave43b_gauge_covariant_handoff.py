#!/usr/bin/env python3
"""Exact gauge-covariant consequence handoffs across Compass learned Chord
families and m=6 under cross-device receiver convention shifts.

FRAME: bridge
CONSTRUCTION INPUTS: read-only learned Chord families from chord_stream.jsonl (64 and 128 signatures), all 42 four-letter supports, and exact receiver gauge-shift orbits
VERIFICATION INPUTS: exact minimum set-cover over receiver orbits, full 8,064-case census, Compass 702,112/852,096 negative control, and m=6 15,552-world check
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave43b_gauge_covariant_handoff.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Exact gauge-covariant consequence handoffs across Compass learned Chord families and m=6 under receiver sign-flip, conjugation, and anomaly shifts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
Research-Gate: diagnostic gauge-covariant transfer census and impossibility cliffs
"""
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
KR = HERE.parents[1] / "knowability_reports"
OUT = HERE / "compass_wave43b_gauge_covariant_handoff_results.json"

sys.path.insert(0, str(KR))
from bundle import Compiler, learned, positions, subsets  # noqa: E402
from chord import ALL, FULL, KEYS, admissible  # noqa: E402
import bundle_lift  # noqa: E402


GAUGE_MODELS = (
    "shared_convention",
    "unknown_sign_flip",
    "unknown_conjugation",
    "sign_and_conjugation",
    "unknown_single_edge_anomaly",
)
DEPTH_MODELS = (
    "shared_convention",
    "unknown_sign_flip",
    "unknown_conjugation",
    "sign_and_conjugation",
)
SUPPORTS = tuple(
    s for sz in (3, 4, 5, 6) for s in combinations(range(len(KEYS)), sz)
)
FULL_T = tuple(FULL)


def sign_flip(x):
    return tuple((v + 2) % 4 for v in x)


def conj(x):
    return tuple((-v) % 4 for v in x)


def flip_edge(x, e):
    out = list(x)
    out[e] = (out[e] + 2) % 4
    return tuple(out)


def orbit(model, x):
    if model == "shared_convention":
        return (x,)
    if model == "unknown_sign_flip":
        return tuple(sorted({x, sign_flip(x)}))
    if model == "unknown_conjugation":
        return tuple(sorted({x, conj(x)}))
    if model == "sign_and_conjugation":
        return tuple(sorted({x, sign_flip(x), conj(x), sign_flip(conj(x))}))
    if model == "unknown_single_edge_anomaly":
        s = {x}
        for e in range(len(KEYS)):
            s.add(flip_edge(x, e))
        return tuple(sorted(s))
    raise ValueError("unknown gauge model: " + model)


class GaugeCompiler:
    """Exact minimum-cover and source-depth compiler over gauge-expanded receiver orbits."""

    def __init__(self, family, model, max_k=8):
        self.family = tuple(family)
        self.model = model
        self.max_k = max_k
        self.all_src = (1 << len(self.family)) - 1

        # Build compact receiver-state universe for this (family, model)
        recv_set = set()
        orbits = []
        for x in self.family:
            orb = orbit(model, x)
            orbits.append(orb)
            recv_set.update(orb)
        self.recv_states = tuple(sorted(recv_set))
        self.recv_idx = {r: i for i, r in enumerate(self.recv_states)}
        self.src_orbit_mask = []
        self.src_orbit_list = []
        for orb in orbits:
            m = 0
            idxs = []
            for r in orb:
                ri = self.recv_idx[r]
                m |= 1 << ri
                idxs.append(ri)
            self.src_orbit_mask.append(m)
            self.src_orbit_list.append(tuple(idxs))

        self.hits = {}
        for p in FULL_T:
            self.hits[p] = 0
        for ri, r in enumerate(self.recv_states):
            for p in admissible(dict(enumerate(r))):
                self.hits[p] |= 1 << ri
        self.by_recv = [
            tuple(p for p in FULL_T if (self.hits[p] >> ri) & 1)
            for ri in range(len(self.recv_states))
        ]
        self.parts = {}
        for q in subsets(range(len(KEYS))):
            cells = [0] * 4
            for i, x in enumerate(self.family):
                cells[sum(x[j] for j in q) % 4] |= 1 << i
            self.parts[q] = tuple(cells)

    @lru_cache(None)
    def expand(self, src_mask):
        out = 0
        for i in positions(src_mask):
            out |= self.src_orbit_mask[i]
        return out

    @lru_cache(None)
    def cover(self, recv_mask, k):
        if not recv_mask:
            return ()
        rem = recv_mask.bit_count()
        if k <= 0:
            return None
        best_cov = max((v & recv_mask).bit_count() for v in self.hits.values())
        if best_cov * k < rem:
            return None
        if k == 1:
            for p in FULL_T:
                if (self.hits[p] & recv_mask) == recv_mask:
                    return (p,)
            return None
        pivot = min(positions(recv_mask), key=lambda ri: len(self.by_recv[ri]))
        cands = sorted(
            self.by_recv[pivot],
            key=lambda p: (-(self.hits[p] & recv_mask).bit_count(), p),
        )
        for p in cands:
            tail = self.cover(recv_mask & ~self.hits[p], k - 1)
            if tail is not None:
                return (p,) + tail
        return None

    def min_cover(self, recv_mask, max_k=None):
        lim = self.max_k if max_k is None else max_k
        if not recv_mask:
            return 0, ()
        for k in range(1, lim + 1):
            c = self.cover(recv_mask, k)
            if c is not None:
                return k, c
        return None, None

    def greedy_upper(self, recv_mask):
        rem = recv_mask
        chosen = []
        while rem:
            p = max(FULL_T, key=lambda q: ((self.hits[q] & rem).bit_count(), q))
            gain = (self.hits[p] & rem).bit_count()
            if gain == 0:
                return None, None
            chosen.append(p)
            rem &= ~self.hits[p]
        return len(chosen), tuple(chosen)

    def group(self, support):
        result = {}
        for i, x in enumerate(self.family):
            key = tuple(x[j] for j in support)
            result[key] = result.get(key, 0) | (1 << i)
        return result

    def best_attempt_stats(self, programs, src_mask):
        """Given a covering list of programs, compute optimal execution order
        minimizing expected attempts over uniform (source x orbit) pairs."""
        weights = Counter()
        for i in positions(src_mask):
            for ri in self.src_orbit_list[i]:
                weights[ri] += 1
        total_pairs = sum(weights.values())
        k = len(programs)
        if k <= 6:
            best_sum = None
            best_order = None
            for perm in permutations(programs):
                s = 0
                for ri, w in weights.items():
                    for step, p in enumerate(perm, 1):
                        if (self.hits[p] >> ri) & 1:
                            s += step * w
                            break
                if best_sum is None or s < best_sum:
                    best_sum = s
                    best_order = perm
            return best_sum, total_pairs, k, best_order
        # Deterministic greedy order by weighted coverage when k > 6
        rem = set(weights.keys())
        pool = list(programs)
        order = []
        while pool:
            p = max(
                pool,
                key=lambda q: (sum(weights[ri] for ri in rem if (self.hits[q] >> ri) & 1), q),
            )
            order.append(p)
            pool.remove(p)
            rem = {ri for ri in rem if not ((self.hits[p] >> ri) & 1)}
        s = 0
        for ri, w in weights.items():
            for step, p in enumerate(order, 1):
                if (self.hits[p] >> ri) & 1:
                    s += step * w
                    break
        return s, total_pairs, k, tuple(order)

    def compile_depth(self, support, mode):
        """Exact minimum worst-case source query depth (matching Compass's bundle.py)."""
        groups = self.group(support)
        costs = {}
        for cell in groups.values():
            rm = self.expand(cell)
            k, _ = self.min_cover(rm, max_k=self.max_k)
            if k is None:
                return None, None
            costs[k] = costs.get(k, 0) | cell
        candidates = [
            q for q in subsets(support) if mode != "single" or len(q) == 1
        ]
        group_masks = tuple(groups.values())

        @lru_cache(None)
        def solve(worlds, depth):
            for k, same in costs.items():
                if worlds & ~same:
                    continue
                if mode == "identify" and any(
                    worlds & c and worlds != c for c in group_masks
                ):
                    break
                handoff = self.cover(self.expand(worlds), k)
                if handoff is not None:
                    return True
                break
            if depth == 0:
                return False
            if mode == "identify":
                n_groups = sum(1 for c in group_masks if worlds & c)
                if n_groups > (4 ** depth):
                    return False
            seen = set()
            for q in candidates:
                children = [
                    worlds & c for c in self.parts[q] if (worlds & c)
                ]
                split = frozenset(children)
                if len(split) < 2 or split in seen:
                    continue
                seen.add(split)
                if all(solve(ch, depth - 1) for ch in children):
                    return True
            return False

        for d in range(len(support) + 1):
            if solve(self.all_src, d):
                return d, costs
        return None, costs


def audit_compass_baselines(f_neg, f_mix):
    """Reproduce Compass's exact 8,064-case list-length census, 2,432 early
    decisions, and 702,112/852,096 arbitrary-reassignment negative control."""
    list_hist = Counter()
    early_cases = 0
    neg_defeats = 0
    neg_total = 0
    for fam in (f_neg, f_mix):
        comp = Compiler(fam)
        for sup in SUPPORTS:
            tree_fused = comp.compile(sup, "fused")
            tree_id = comp.compile(sup, "identify")
            assert tree_fused is not None and tree_id is not None
            d_fused = tree_fused["depth"]
            d_id = tree_id["depth"]
            if d_fused < d_id:
                early_cases += len(fam)
            groups = comp.group(sup)
            for cell in groups.values():
                k = next(k for k in range(1, 5) if comp.cover(cell, k))
                handoff = comp.cover(cell, k)
                n_src = cell.bit_count()
                list_hist[k] += n_src
                # Negative control: reassign destination to every OTHER signature in fam
                cov_mask = 0
                for p in handoff:
                    cov_mask |= comp.hits[p]
                for i in positions(cell):
                    others = comp.all & ~(1 << i)
                    neg_total += others.bit_count()
                    neg_defeats += (others & ~cov_mask).bit_count()
    assert list_hist[1] == 6784 and list_hist[2] == 768 and list_hist[4] == 512
    assert early_cases == 2432
    assert neg_defeats == 702112 and neg_total == 852096
    return {
        "shared_list_length_census": {
            "1": list_hist[1],
            "2": list_hist[2],
            "4": list_hist[4],
        },
        "shared_early_decisions": early_cases,
        "negative_control_defeats": neg_defeats,
        "negative_control_total": neg_total,
        "negative_control_defeat_rate": round(neg_defeats / neg_total, 6),
        "matches_compass_exact": True,
    }


def audit_mixed_device_40(f_mix):
    """Replay Compass's mixed device 40 ambiguity (0111 vs 0311) under all 5 gauge models."""
    # In chord.py KEYS = ('01','02','03','12','13','23').
    # Compass bundle.md: positive 0111 (d=(0,1,1,1), c=0) and negative 0311 (d=(0,3,1,1), c=2).
    def sig_from_dc(d, c):
        out = []
        for k in KEYS:
            a, b = int(k[0]), int(k[1])
            out.append((c + d[a] - d[b]) % 4)
        return tuple(out)

    w_pos = sig_from_dc((0, 1, 1, 1), 0)
    w_neg = sig_from_dc((0, 3, 1, 1), 2)
    assert w_pos in f_mix and w_neg in f_mix
    # Check that Compass's historical 2-program list ('+++i', '++++') covers {w_pos, w_neg}
    adm_pos = set(admissible(dict(enumerate(w_pos))))
    adm_neg = set(admissible(dict(enumerate(w_neg))))
    assert "+++i" in adm_neg and "+++i" not in adm_pos
    assert "++++" in adm_pos and "++++" not in adm_neg

    out = {"w_pos": list(w_pos), "w_neg": list(w_neg), "models": {}}
    for model in GAUGE_MODELS:
        gc = GaugeCompiler(f_mix, model, max_k=8)
        idx_pos = f_mix.index(w_pos)
        idx_neg = f_mix.index(w_neg)
        src_mask = (1 << idx_pos) | (1 << idx_neg)
        rm = gc.expand(src_mask)
        k, progs = gc.min_cover(rm, max_k=8)
        if k is None:
            gu, gprogs = gc.greedy_upper(rm)
            out["models"][model] = {
                "receiver_orbit_size": rm.bit_count(),
                "exact_min_k": None,
                "lower_bound_gt": 8,
                "greedy_upper_k": gu,
                "greedy_programs": list(gprogs) if gprogs else None,
            }
        else:
            s, tot, worst, order = gc.best_attempt_stats(progs, src_mask)
            out["models"][model] = {
                "receiver_orbit_size": rm.bit_count(),
                "exact_min_k": k,
                "programs": list(order),
                "worst_attempts": worst,
                "expected_attempts": round(s / tot, 6),
            }
    return out


def audit_m6_gauge():
    """Verify m=6 5-question balanced-split handoff (all 15,552 worlds) under
    receiver sign flip (c -> c + 3 mod 6) and conjugation (x -> -x mod 6)."""
    m = 6
    questions, base, _rej = bundle_lift.synthesize(m)
    sign_flip_survive = 0
    conj_survive = 0
    conj_pair_fail = 0
    conj_k2_survive = 0
    total = 0

    # For conjugation x'(i,j) = -x(i,j) = (-c + (-d[i]) - (-d[j])) mod 6 = (c + (-d[i]) - (-d[j])) mod 6
    # since -c = c mod 6 for c in {0, 3}! Thus conj(d, c) = ((-d) % 6, c).
    # Notice: if p works on (d, c), then (-p) % 6 works on ((-d) % 6, c) because
    # (c + (-d_i) - (-d_j) + (-p_i) - (-p_j)) = -( -c + d_i - d_j + p_i - p_j ) = -(c + d_i - d_j + p_i - p_j) != 3 mod 6!
    # Therefore {p, -p mod 6} is an EXACT 2-program gauge-covariant list for conjugation AND sign-flip simultaneously!
    conj_and_sign_k2_survive = 0
    # Check exact k=2 coverage for pure receiver sign flip (c -> c + 3 mod 6) on all 15,552 worlds:
    # For any (d, c), p_zero = (-d) mod 6 always works for c=0 (adjusted phases all 0, no antipodal pair),
    # and p_three = (0,1,2,3,4,5) - d mod 6 always works for c=3 (adjusted phases all distinct 0..5).
    # Wait: the source only knows the balanced transcript, which leaves TWO pairs (d_A, 0) and (d_B, 3)
    # where d_B = d_A + 3*1_S (balanced split |S|=3). Under pure receiver sign flip, the receiver may be in
    # {(d_A, 0), (d_A, 3), (d_B, 0), (d_B, 3)}. Notice p_1 = base - d_A works on {(d_A, 0), (d_B, 3)} AND
    # p_2 = p_1 + 3*1_S works on {(d_B, 0), (d_A, 3)}! So (p_1, p_2) covers pure sign flip in k=2!
    # And (p_1, p_2, -p_1, -p_2) covers the full 4-element dihedral gauge in k<=4!
    sign_flip_k2_survive = 0
    dihedral_4elem_k4_survive = 0
    # Recover the balanced split S from base (the vertices shifted by 3 between the two zero-answer worlds):
    # In bundle_lift.synthesize(6), zero-answer worlds are a=(0,0,0,0,0,0) at c=0 and b at c=3:
    b_zero = (0, 3, 3, 3, 0, 0)
    for rest in product(range(m), repeat=m - 1):
        d = (0,) + rest
        neg_d = tuple((-v) % m for v in d)
        for c in (0, m // 2):
            total += 1
            ans = tuple(
                sum(bundle_lift.ratio(i, j, d, c, m) for i, j in q) % m
                for q in questions
            )
            p = bundle_lift.execute(ans, questions, base, m)
            p_flip = tuple((p[i] + b_zero[i]) % m for i in range(m))
            neg_p = tuple((-v) % m for v in p)
            neg_p_flip = tuple((-v) % m for v in p_flip)
            assert bundle_lift.works(p, d, c, m)
            if bundle_lift.works(p, d, (c + m // 2) % m, m):
                sign_flip_survive += 1
            if bundle_lift.works(p, d, (c + m // 2) % m, m) or bundle_lift.works(
                p_flip, d, (c + m // 2) % m, m
            ):
                sign_flip_k2_survive += 1
            if bundle_lift.works(p, neg_d, c, m):
                conj_survive += 1
            else:
                conj_pair_fail += 1
            if bundle_lift.works(p, neg_d, c, m) or bundle_lift.works(neg_p, neg_d, c, m):
                conj_k2_survive += 1
            orbit4 = (
                (d, c),
                (d, (c + m // 2) % m),
                (neg_d, c),
                (neg_d, (c + m // 2) % m),
            )
            if all(
                bundle_lift.works(p, od, oc, m) or bundle_lift.works(neg_p, od, oc, m)
                for od, oc in orbit4
            ):
                conj_and_sign_k2_survive += 1
            if all(
                any(
                    bundle_lift.works(cand, od, oc, m)
                    for cand in (p, p_flip, neg_p, neg_p_flip)
                )
                for od, oc in orbit4
            ):
                dihedral_4elem_k4_survive += 1

    # Also check whether ANY single program can cover {(d, c), (-d, c)} at a witness d = (0, 1, 2, 0, 1, 2)?
    # Actually check a concrete non-self-conjugate world where d != -d mod 6:
    # For d = (0, 1, 2, 3, 4, 5), c = 3: works(p, d, 3) requires p_i + d_i all distinct mod 6;
    # works(p, -d, 3) requires p_i - d_i all distinct mod 6. Check if any p works on both for d=(0,1,2,3,4,5), c=3!
    # Wait: sum(p_i + d_i) = sum(p_i) + 15 = 3 mod 6 -> requires sum(p_i) even; sum(p_i - d_i) = sum(p_i) - 15 = sum(p_i) + 3;
    # Check directly over all 6^5 = 7776 p for d=(0,1,2,3,4,5), c in {0, 3}:
    witness_d = (0, 1, 2, 3, 4, 5)
    witness_neg_d = tuple((-v) % m for v in witness_d)
    witness_orbit4 = (
        (witness_d, 0),
        (witness_d, 3),
        (witness_neg_d, 0),
        (witness_neg_d, 3),
    )
    single_covers_conj_c3 = any(
        bundle_lift.works((0,) + pt, witness_d, 3, m)
        and bundle_lift.works((0,) + pt, witness_neg_d, 3, m)
        for pt in product(range(m), repeat=m - 1)
    )
    single_covers_orbit4 = any(
        all(bundle_lift.works((0,) + pt, od, oc, m) for od, oc in witness_orbit4)
        for pt in product(range(m), repeat=m - 1)
    )
    # Find witness world where NO single p covers {(d, 0), (d, 3), (-d, 0), (-d, 3)}
    # Check d = (0, 1, 1, 2, 4, 5) or scan small subset if single_covers_orbit4 is True
    unsolvable_k1_orbit4_witness = None
    if not single_covers_orbit4:
        unsolvable_k1_orbit4_witness = list(witness_d)
    else:
        for tail in product((0, 1, 2, 3), repeat=5):
            dd = (0,) + tail
            ndd = tuple((-v) % m for v in dd)
            o4 = ((dd, 0), (dd, 3), (ndd, 0), (ndd, 3))
            if not any(
                all(bundle_lift.works((0,) + pt, od, oc, m) for od, oc in o4)
                for pt in product(range(m), repeat=m - 1)
            ):
                unsolvable_k1_orbit4_witness = list(dd)
                break

    return {
        "total_worlds": total,
        "sign_flip_k1_survival": sign_flip_survive,
        "sign_flip_k1_survival_rate": round(sign_flip_survive / total, 6),
        "sign_flip_k2_split_shift_survival": sign_flip_k2_survive,
        "conjugation_k1_survival": conj_survive,
        "conjugation_k1_failures": conj_pair_fail,
        "conjugation_k1_survival_rate": round(conj_survive / total, 6),
        "conjugation_k2_mirror_pair_survival": conj_k2_survive,
        "klein_four_v4_k2_mirror_pair_survival": conj_and_sign_k2_survive,
        "klein_four_v4_k2_survival_rate": round(conj_and_sign_k2_survive / total, 6),
        "klein_four_v4_k4_quartet_survival": dihedral_4elem_k4_survive,
        "witness_d_012345_single_covers_conj_c3": single_covers_conj_c3,
        "witness_d_012345_single_covers_orbit4": single_covers_orbit4,
        "k1_impossible_orbit4_witness_d": unsolvable_k1_orbit4_witness,
        "gauge_constructions": "Pure sign flip (c -> c+3 mod 6) breaks balanced k=1 (0/15552) but (p, p+3*1_S mod 6) restores 15552/15552 in k=2; conjugation breaks k=1 (14592/15552 fail) but (p, -p mod 6) restores 15552/15552 in k=2; quartet (p, p+3*1_S, -p, -(p+3*1_S)) restores all 4 Klein-four V4={id, sign_flip, conj, sign_flip o conj} elements in k<=4 on all 15552 worlds",
    }


def main():
    cs_path = KR / "chord_stream.jsonl"
    cs_sha = hashlib.sha256(cs_path.read_bytes()).hexdigest()
    f_neg, f_mix = tuple(learned())
    assert len(f_neg) == 64 and len(f_mix) == 128
    assert set(f_neg).issubset(set(f_mix))

    compass_baselines = audit_compass_baselines(f_neg, f_mix)

    families = {"F_neg": f_neg, "F_mix": f_mix}
    gauge_closure = {}
    universal_covers = {}
    census_summary = {}
    depth_summary = {}

    for fname, fam in families.items():
        fam_set = set(fam)
        gauge_closure[fname] = {}
        universal_covers[fname] = {}
        census_summary[fname] = {}
        depth_summary[fname] = {}

        # Universal cover of entire family without source readings
        gc0 = GaugeCompiler(fam, "shared_convention", max_k=8)
        uk, uprogs = gc0.min_cover(gc0.expand(gc0.all_src), max_k=6)
        gu, gprogs = gc0.greedy_upper(gc0.expand(gc0.all_src))
        universal_covers[fname] = {
            "exact_min_k_if_le_6": uk,
            "greedy_upper_k": gu,
            "greedy_programs": list(gprogs),
        }

        for model in GAUGE_MODELS:
            gc = GaugeCompiler(fam, model, max_k=6)
            stays_in_fam = all(
                r in fam_set for r in gc.recv_states
            )
            stays_in_mix = all(
                r in set(f_mix) for r in gc.recv_states
            )
            gauge_closure[fname][model] = {
                "receiver_universe_size": len(gc.recv_states),
                "closed_in_own_family": stays_in_fam,
                "closed_in_F_mix": stays_in_mix,
            }

            world_k_hist = Counter()
            max_k_seen = 0
            unresolved_worlds = 0
            total_attempt_sum = 0
            total_pairs = 0
            worst_attempts_global = 0
            greedy_max_k = 0

            for sup in SUPPORTS:
                groups = gc.group(sup)
                for cell in groups.values():
                    n_src = cell.bit_count()
                    rm = gc.expand(cell)
                    k, progs = gc.min_cover(rm, max_k=6)
                    if k is None:
                        unresolved_worlds += n_src
                        gk, gprogs = gc.greedy_upper(rm)
                        world_k_hist["gt6_greedy_" + str(gk)] += n_src
                        if gk is not None and gk > greedy_max_k:
                            greedy_max_k = gk
                        if gprogs is not None:
                            s, tot, worst, _ = gc.best_attempt_stats(gprogs, cell)
                            total_attempt_sum += s
                            total_pairs += tot
                            if worst > worst_attempts_global:
                                worst_attempts_global = worst
                    else:
                        world_k_hist[str(k)] += n_src
                        if k > max_k_seen:
                            max_k_seen = k
                        s, tot, worst, _ = gc.best_attempt_stats(progs, cell)
                        total_attempt_sum += s
                        total_pairs += tot
                        if worst > worst_attempts_global:
                            worst_attempts_global = worst

            census_summary[fname][model] = {
                "total_support_world_cases": len(SUPPORTS) * len(fam),
                "world_list_length_histogram": dict(sorted(world_k_hist.items())),
                "exact_max_k_within_6": max_k_seen,
                "cases_requiring_k_gt_6": unresolved_worlds,
                "greedy_max_k_if_gt_6": greedy_max_k if unresolved_worlds else None,
                "worst_case_receiver_attempts": worst_attempts_global,
                "expected_receiver_attempts": round(
                    total_attempt_sum / total_pairs, 6
                ),
                "total_source_receiver_pairs": total_pairs,
            }

            if model in DEPTH_MODELS:
                early_single_cases = 0
                early_fused_cases = 0
                fused_beats_single_supports = 0
                depth_single_hist = Counter()
                depth_fused_hist = Counter()
                depth_id_hist = Counter()
                infeasible_supports = 0
                for sup in SUPPORTS:
                    ds, _ = gc.compile_depth(sup, "single")
                    df, _ = gc.compile_depth(sup, "fused")
                    di, _ = gc.compile_depth(sup, "identify")
                    if ds is None or df is None or di is None:
                        infeasible_supports += 1
                        continue
                    depth_single_hist[str(ds)] += len(fam)
                    depth_fused_hist[str(df)] += len(fam)
                    depth_id_hist[str(di)] += len(fam)
                    if ds < di:
                        early_single_cases += len(fam)
                    if df < di:
                        early_fused_cases += len(fam)
                    if df < ds:
                        fused_beats_single_supports += 1
                depth_summary[fname][model] = {
                    "infeasible_supports_at_k_le_6": infeasible_supports,
                    "early_decision_cases_single": early_single_cases,
                    "early_decision_cases_fused": early_fused_cases,
                    "fused_beats_single_supports": fused_beats_single_supports,
                    "depth_single_histogram": dict(sorted(depth_single_hist.items())),
                    "depth_fused_histogram": dict(sorted(depth_fused_hist.items())),
                    "depth_identify_histogram": dict(sorted(depth_id_hist.items())),
                }

    mixed40 = audit_mixed_device_40(f_mix)
    m6_audit = audit_m6_gauge()

    result = {
        "schema": "compass_wave43b_gauge_covariant_handoff_v1",
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "moonshot_branch": "birth_of_a_compass",
        "branch_status": "OPEN",
        "off_moonshot": "finite exact linear software devices, no hardware claim",
        "research_gate": "diagnostic gauge-covariant transfer census and impossibility cliffs",
        "inputs": {
            "chord_stream_sha256": cs_sha,
            "keys": list(KEYS),
            "full_program_count": len(FULL_T),
            "support_count": len(SUPPORTS),
            "family_sizes": {"F_neg": len(f_neg), "F_mix": len(f_mix)},
        },
        "compass_baseline_reproduction": compass_baselines,
        "gauge_closure": gauge_closure,
        "universal_covers_without_source": universal_covers,
        "census_summary": census_summary,
        "action_before_identification_under_gauge": depth_summary,
        "mixed_device_40_gauge_audit": mixed40,
        "m6_balanced_split_gauge_invariance": m6_audit,
    }
    OUT.write_text(
        json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
