"""Preregistered Research Gate compass-symmetry/002 on 3 brand-new virgin families.

FRAME: readout
OFF-FRAME: reconstruction benchmark on virgin anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B wave46b_symmetry_gate_002.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preregistered compass-symmetry/002 gate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from symmetry_core import (
    ALL_MASK,
    CAP,
    LIMIT,
    MISSING,
    N,
    PAIRS,
    Tau,
    WordObs,
    _clone_classes,
    diagnose_rack,
    predict_tau_splits,
    run_opaque_learner,
)

ALPHABET = "ab0,;:'\"<>[]{}"
DIRTY = bytes(range(151, 151 + LIMIT))
PIN = hashlib.sha256(DIRTY).hexdigest()
CONFIGS = tuple(product((False, True), repeat=4))
PLAN_PATH = (HERE / "../../../../../_research/gates/compass-symmetry/002.plan.json").resolve()
HOLDOUTS = (
    ("fresh_quoted_csv_971001", "quoted_csv", 971001),
    ("fresh_nested_tag_971002", "nested_tag", 971002),
    ("fresh_esc_record_971003", "esc_record", 971003),
)
BASELINES = (
    "shortlex_early",
    "early_random",
    "spindle_splice_early",
    "random_swap_knockout_v2",
)


def _pack(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("ascii")


def serve_quoted_csv(cfg_idx, s, erasure_ctrl=False):
    a, b, c, d = CONFIGS[cfg_idx]
    sep = ";" if a else ","
    quote = '"' if b else "'"
    doubled_ok = c if not erasure_ctrl else (c and ("\n" in s))
    drop_empty = d
    fields = []
    buf = []
    in_q = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_q:
            if ch == quote:
                if doubled_ok and i + 1 < n and s[i + 1] == quote:
                    buf.append(quote)
                    i += 2
                    continue
                in_q = False
                i += 1
                continue
            buf.append(ch)
            i += 1
        else:
            if ch == quote:
                in_q = True
                i += 1
            elif ch == sep:
                tok = "".join(buf)
                if tok or not drop_empty:
                    fields.append(tok)
                buf = []
                i += 1
            else:
                buf.append(ch)
                i += 1
    if in_q:
        return _pack(["err", "unclosed", len(fields)])
    tok = "".join(buf)
    if tok or not drop_empty:
        fields.append(tok)
    return _pack(["ok", fields])


def serve_nested_tag(cfg_idx, s):
    a, b, c, d = CONFIGS[cfg_idx]
    op, cl = ("{", "}") if a else ("<", ">")
    sep = ";" if b else ","
    allow_nested = c
    double_sep_in_tag_ok = d
    tokens = []
    buf = []
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == op:
            if depth >= 1 and not allow_nested:
                return _pack(["err", "nested", len(tokens)])
            if buf:
                tokens.append(["txt", depth, "".join(buf)])
                buf = []
            depth += 1
            tokens.append(["open", depth])
            i += 1
        elif ch == cl:
            if depth == 0:
                return _pack(["err", "stray_close", len(tokens)])
            if buf:
                tokens.append(["txt", depth, "".join(buf)])
                buf = []
            tokens.append(["close", depth])
            depth -= 1
            i += 1
        elif ch == sep:
            if depth > 0 and i + 1 < n and s[i + 1] == sep:
                if not double_sep_in_tag_ok:
                    return _pack(["err", "double_sep_in_tag", len(tokens)])
                if buf:
                    tokens.append(["txt", depth, "".join(buf)])
                    buf = []
                tokens.append(["dsep", depth])
                i += 2
                continue
            if buf:
                tokens.append(["txt", depth, "".join(buf)])
                buf = []
            tokens.append(["sep", depth])
            i += 1
        else:
            buf.append(ch)
            i += 1
    if depth != 0:
        return _pack(["err", "unclosed", depth])
    if buf:
        tokens.append(["txt", 0, "".join(buf)])
    return _pack(["ok", tokens])


def serve_esc_record(cfg_idx, s):
    a, b, c, d = CONFIGS[cfg_idx]
    op, cl = ("[", "]") if a else ("<", ">")
    delim = ";" if b else ","
    esc = '"' if c else "'"
    escaped_delim_ok = d
    records = []
    in_frame = False
    fields = []
    buf = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if not in_frame:
            if ch == op:
                in_frame = True
                fields = []
                buf = []
            elif ch == cl:
                return _pack(["err", "stray_close", len(records)])
            elif ch == delim:
                records.append(["outer_sep"])
            elif ch == esc:
                records.append(["outer_esc"])
            i += 1
        else:
            if ch == op:
                return _pack(["err", "nested_frame", len(records)])
            if ch == cl:
                fields.append("".join(buf))
                records.append(["frame", fields])
                in_frame = False
                buf = []
                i += 1
            elif ch == esc:
                if i + 1 < n and s[i + 1] == delim:
                    if not escaped_delim_ok:
                        return _pack(["err", "bad_escape", len(records)])
                    buf.append(delim)
                    i += 2
                else:
                    buf.append(esc)
                    i += 1
            elif ch == delim:
                fields.append("".join(buf))
                buf = []
                i += 1
            else:
                buf.append(ch)
                i += 1
    if in_frame:
        return _pack(["err", "unclosed_frame", len(records)])
    return _pack(["ok", records])


def serve(kind, cfg_idx, s):
    if kind == "quoted_csv":
        return serve_quoted_csv(cfg_idx, s, erasure_ctrl=False)
    if kind == "erasure_ctrl":
        return serve_quoted_csv(cfg_idx, s, erasure_ctrl=True)
    if kind == "nested_tag":
        return serve_nested_tag(cfg_idx, s)
    if kind == "esc_record":
        return serve_esc_record(cfg_idx, s)
    raise ValueError("unknown service kind: " + kind)


class CatalyticDevice:
    def __init__(self, kind):
        self.kind = kind
        self.tape = bytearray(DIRTY)
        self.cost = Counter()
        self.answers = {}
        self.restore_failures = 0

    def query(self, cfg_idx, word):
        data = word.encode("ascii")
        n = len(data)
        if not (0 < n <= LIMIT):
            raise ValueError("word length out of bounds")
        before = bytes(self.tape[:n])
        try:
            self.tape[:n] = data
            out = serve(self.kind, cfg_idx, self.tape[:n].decode("ascii"))
        finally:
            self.tape[:n] = before
        if bytes(self.tape) != DIRTY or hashlib.sha256(self.tape).hexdigest() != PIN:
            self.restore_failures += 1
            raise RuntimeError("catalytic tape restoration failed")
        self.cost.update(calls=1, inputs=n, outputs=len(out), restored=n)
        return self.answers.setdefault(out, len(self.answers))


def verify_family_separability():
    witnesses = {
        "quoted_csv": [",", ";", "'", '"', ",,", ";;", "'a''a'", '"a""a"'],
        "nested_tag": ["<", "{", ",", ";", "<<a>>", "{{a}}", "<,,>", "<;;>", "{,,}", "{;;}"],
        "esc_record": [
            "<", "[", ",", ";", "'", '"',
            "<',>", "<';>", '<",>', '<";>',
            "[',]", "[';]", '[",]', '[";]',
        ],
    }
    for kind, wlist in witnesses.items():
        sigs = {tuple(serve(kind, i, w) for w in wlist) for i in range(N)}
        if len(sigs) != N:
            raise RuntimeError("family %s only has %d/16 separable configs" % (kind, len(sigs)))
    e_in = {tuple(serve("erasure_ctrl", i, w) for w in witnesses["quoted_csv"]) for i in range(N)}
    e_nl = {
        tuple(serve("erasure_ctrl", i, w) for w in witnesses["quoted_csv"] + ["'a''\n'", '"a""\n"'])
        for i in range(N)
    }
    if len(e_in) != 8 or len(e_nl) != 16:
        raise RuntimeError("erasure control sanity failed")


def _init_candidates_v2(alphabet, obs):
    """Domain-agnostic single-char and co-partitioned paired-char involutions."""
    ci = {c: i for i, c in enumerate(alphabet)}
    active = [(ci[c], obs[c].profile, obs[c].pkey) for c in alphabet
              if c in obs and len(obs[c].profile) > 1]
    by_pkey = {}
    for idx, prof, pk in active:
        by_pkey.setdefault((prof, pk), []).append(idx)
    singles = []
    seen = set()
    # Prefer swaps within matching single-char partition classes first, plus cross-class matching profiles.
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            if active[i][1] == active[j][1]:
                a, b = sorted((active[i][0], active[j][0]))
                t = Tau(alphabet, ((a, b),))
                if t.key not in seen:
                    seen.add(t.key)
                    singles.append(t)
    paired = []
    # Co-partitioned group of 4 chars -> 3 exact commuting 2-swap involutions (e.g., paired delimiters).
    for (_prof, _pk), grp in by_pkey.items():
        if len(grp) == 4:
            g0, g1, g2, g3 = grp
            for sw in (((g0, g1), (g2, g3)), ((g0, g2), (g1, g3)), ((g0, g3), (g1, g2))):
                norm_sw = tuple(sorted((tuple(sorted(sw[0])), tuple(sorted(sw[1])))))
                t = Tau(alphabet, norm_sw)
                if t.key not in seen:
                    seen.add(t.key)
                    paired.append(t)
    # Two distinct co-partitioned groups of size 2 with matching profile -> 2 commuting 2-swap involutions.
    pitems = list(by_pkey.items())
    for i in range(len(pitems)):
        (p1, _), g1 = pitems[i]
        if len(g1) != 2:
            continue
        for j in range(i + 1, len(pitems)):
            (p2, _), g2 = pitems[j]
            if p1 != p2 or len(g2) != 2:
                continue
            for perm in ((g2[0], g2[1]), (g2[1], g2[0])):
                sw = tuple(sorted((tuple(sorted((g1[0], perm[0]))),
                                   tuple(sorted((g1[1], perm[1]))))))
                t = Tau(alphabet, sw)
                if t.key not in seen:
                    seen.add(t.key)
                    paired.append(t)
    return singles + paired


def _build_opaque_motifs(active_chars, inert_char, obs):
    """Domain-agnostic short structured motif stream built purely from opaque single-char classes."""
    # Group active chars by exact single-char partition pkey (reference-order-invariant order via ALPHABET).
    groups = []
    idx_map = {}
    for c in active_chars:
        pk = obs[c].pkey
        if pk not in idx_map:
            idx_map[pk] = len(groups)
            groups.append([c])
        else:
            groups[idx_map[pk]].append(c)
    motifs = []
    seen = set()

    def add(w):
        if w and len(w) <= LIMIT and w not in obs and w not in seen:
            seen.add(w)
            motifs.append(w)

    # Tier 1: one representative per single-char partition class for repetition & doubled-quote-like spans.
    # (Leaves dual members of each class for SymmetryTransport to discover via pi_tau!)
    reps = [g[0] for g in groups]
    for r in reps:
        add(r + r)
        add(r + inert_char + r + r + inert_char + r)
    # Tier 2: paired-member wrapping motifs for any co-partitioned group with >=2 members (purely from pkey).
    pair_groups = [g for g in groups if len(g) >= 2]
    for g in pair_groups:
        o, cl = g[0], g[1]
        add(o + o + inert_char + cl + cl)
        for r in reps:
            if r not in (o, cl):
                add(o + r + r + cl)
        for r1 in reps:
            if r1 in (o, cl):
                continue
            for r2 in reps:
                if r2 in (o, cl) or r2 == r1:
                    continue
                add(o + r1 + r2 + cl)
                add(o + r2 + r1 + cl)
    return motifs


def run_v2_learner(alphabet, ask, mode, seed, cap=CAP):
    """Run symmetry_transport_v2 or random_swap_knockout_v2 with IDENTICAL Phase 1 & Phase 3."""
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
        "motif_queries": 0,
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

    # Phase 1: single characters (identical across both arms).
    for c in alphabet:
        if len(words) >= cap or resolved == ALL_MASK:
            break
        query(c)

    active_chars = [c for c in alphabet if c in obs and len(obs[c].profile) > 1]
    inert_char = next((c for c in alphabet if c not in active_chars), alphabet[0])
    motif_queue = _build_opaque_motifs(active_chars, inert_char, obs)
    motif_idx = 0
    cands = _init_candidates_v2(alphabet, obs) if mode == "symmetry_transport_v2" else []
    meta["candidates_initial"] = len(cands)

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
        if mode == "random_swap_knockout_v2":
            usable = [words[i] for i in parents if len(words[i]) >= 2]
            if not usable:
                return None
            for _ in range(24):
                w = rng.choice(usable)
                if rng.random() < 0.35 and len(alphabet) >= 4:
                    a, b, c, d = rng.sample(range(len(alphabet)), 4)
                    sw = tuple(sorted((tuple(sorted((a, b))), tuple(sorted((c, d))))))
                else:
                    a, b = sorted(rng.sample(range(len(alphabet)), 2))
                    sw = ((a, b),)
                tw = Tau(alphabet, sw).apply(w)
                if tw != w and tw not in obs and len(tw) <= LIMIT:
                    return (1, len(sw), tw, w)
            return None

        if not cands:
            return None
        clones = _clone_classes(list(obs.values()))
        # Only transport multi-char witnesses that actually split unresolved-class structure.
        split_words = [w for w in words if len(w) >= 2 and obs[w].mask]
        if not split_words:
            return None
        best_opt = None
        for tau in cands:
            valid_parents = [
                w for w in split_words
                if tau.apply(w) != w and tau.apply(w) not in obs and len(w) <= LIMIT
            ]
            if not valid_parents:
                continue
            preds = predict_tau_splits(obs, tau, valid_parents, clones)
            if preds is None:
                continue
            for w in valid_parents:
                p = preds.get(w, 0)
                if p > 0:
                    tw = tau.apply(w)
                    # Reference-order-invariant tie-break.
                    key = (-p, len(tau.swaps), len(tw), tw, tau.key, w)
                    if best_opt is None or key < best_opt[0]:
                        best_opt = (key, p, len(tau.swaps), tw, w)
        if best_opt is None:
            return None
        return best_opt[1], best_opt[2], best_opt[3], best_opt[4]

    def next_fallback():
        nonlocal motif_idx
        while motif_idx < len(motif_queue):
            w = motif_queue[motif_idx]
            motif_idx += 1
            if w not in obs:
                return w, None, True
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
                return w, offers[w], False
        pool = active_chars + [inert_char] if active_chars else list(alphabet)
        for _ in range(256):
            if rng.random() < 0.50:
                length = rng.choice((3, 4, 5, 6))
                w = "".join(rng.choices(pool, k=length))
            else:
                length = rng.choice((2, 3, 4, 6, 8, 12, 16, 24, 32))
                w = "".join(rng.choices(alphabet, k=length))
            if w and w not in obs and len(w) <= LIMIT:
                return w, None, False
        return None, None, False

    stalled = 0
    fresh_witness = False
    while len(words) < cap and resolved != ALL_MASK:
        # Stagnation-gated symmetry transport: fire when a newly discovered witness creates
        # an asymmetric split OR when base motif/explore stalls.
        ch = choose_transport() if (fresh_witness or stalled >= 1) else None
        if ch is not None:
            pred, _tlen, target, _parent = ch
            meta["transport_attempts"] += 1
            meta["transport_predicted_splits"] += pred
            _wo, new_splits, _g = query(target)
            meta["transport_actual_splits"] += new_splits
            if new_splits > 0:
                meta["transport_hits"] += 1
                stalled = 0
                fresh_witness = True
            else:
                stalled += 1
                fresh_witness = False
        else:
            target, edit, is_motif = next_fallback()
            if target is None:
                break
            if is_motif:
                meta["motif_queries"] += 1
            else:
                meta["fallback_queries"] += 1
            wo, new_splits, _g = query(target)
            if edit is not None:
                ii, jj, _l, _r, _g2, kd = edit
                mi, mj = masks[ii], masks[jj]
                for pidx in range(len(PAIRS)):
                    fk = kd + str(2 * ((mi >> pidx) & 1) + ((mj >> pidx) & 1))
                    row = stats.setdefault(fk, [0, 0])
                    row[0] += (wo.mask >> pidx) & 1
                    row[1] += 1
            if new_splits > 0:
                stalled = 0
                fresh_witness = True
            else:
                stalled += 1
                fresh_witness = False
        if mode == "symmetry_transport_v2":
            prune_cands()

    if mode == "symmetry_transport_v2":
        prune_cands()
        meta["candidates_final"] = len(cands)
        if resolved != ALL_MASK and choose_transport() is None:
            meta["erasure_suspect"] = True
    return words, columns, resolved, meta


def eval_arm(kind, mode, refs, racks, seed, reverse_refs=False):
    dev = CatalyticDevice(kind)
    controls = list(reversed(refs)) if reverse_refs else list(refs)
    if mode in ("symmetry_transport_v2", "random_swap_knockout_v2"):
        words, columns, resolved, meta = run_v2_learner(
            ALPHABET, lambda i, w: dev.query(controls[i], w), mode, seed=seed, cap=CAP
        )
    else:
        words, columns, resolved, meta = run_opaque_learner(
            ALPHABET, lambda i, w: dev.query(controls[i], w), mode, seed=seed, cap=CAP
        )
    signatures = list(zip(*columns))
    by_cfg = {cfg: signatures[i] for i, cfg in enumerate(controls)}
    work = Counter()
    unresolved = 0
    max_calls = 0
    traces = []
    for rack in racks:
        support, trace = diagnose_rack(
            words, columns, lambda i, w: dev.query(rack[i], w), work
        )
        expected = {
            i: {j for j, sig in enumerate(signatures) if sig == by_cfg[cfg]}
            for i, cfg in enumerate(rack)
        }
        if support != expected:
            raise RuntimeError("matching support mismatch")
        if not all(signatures[controls.index(rack[i])][j] == val for i, j, val in trace):
            raise RuntimeError("trace answer mismatch")
        unresolved += int(any(len(grp) > 1 for grp in expected.values()))
        max_calls = max(max_calls, len(trace))
        traces.append([(i, j) for i, j, _ in trace])
    bill = dev.cost["calls"] * 16 + dev.cost["inputs"] + 4096 * unresolved
    return {
        "mode": mode,
        "bill": bill,
        "unresolved_racks": unresolved,
        "complete_racks": len(racks) - unresolved,
        "missing_pairs": len(PAIRS) - resolved.bit_count(),
        "costs": {
            "columns": len(words),
            "bytes": max((len(w) for w in words), default=0),
            "diagnostic_calls_per_rack": max_calls,
            "tape_restore_failures": dev.restore_failures,
        },
        "total_calls": dev.cost["calls"],
        "total_inputs": dev.cost["inputs"],
        "total_restored": dev.cost["restored"],
        "meta": meta,
        "words": words,
        "traces": traces,
    }


def main():
    verify_family_separability()
    plan_bytes = PLAN_PATH.read_bytes()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    plan = json.loads(plan_bytes.decode("utf-8"))
    if plan["holdouts"] != [h[0] for h in HOLDOUTS]:
        raise RuntimeError("holdout mismatch vs frozen plan")

    rows = {}
    full_families = {}
    for h_name, kind, seed in HOLDOUTS:
        rng = Random(seed)
        refs = rng.sample(range(N), N)
        racks = [rng.sample(range(N), N) for _ in range(96)]
        learner_seed = seed + 1000
        cand = eval_arm(kind, "symmetry_transport_v2", refs, racks, learner_seed, reverse_refs=False)
        rev = eval_arm(kind, "symmetry_transport_v2", refs, racks, learner_seed, reverse_refs=True)
        word_diffs = sum(a != b for a, b in zip(cand["words"], rev["words"])) + abs(
            len(cand["words"]) - len(rev["words"])
        )
        trace_diffs = sum(a != b for a, b in zip(cand["traces"], rev["traces"], strict=True))
        noise = word_diffs + trace_diffs

        base_arms = {}
        for bm in BASELINES:
            base_arms[bm] = eval_arm(kind, bm, refs, racks, learner_seed, reverse_refs=False)
        best_base_name = min(BASELINES, key=lambda bm: base_arms[bm]["bill"])
        best_base = base_arms[best_base_name]
        ko = base_arms["random_swap_knockout_v2"]

        valid = (
            cand["unresolved_racks"] == 0
            and cand["costs"]["tape_restore_failures"] == 0
            and best_base["costs"]["tape_restore_failures"] == 0
        )
        signal = max(0, ko["bill"] - cand["bill"])
        rows[h_name] = {
            "candidate": {"value": cand["bill"], "costs": cand["costs"]},
            "baseline": {"value": best_base["bill"], "costs": best_base["costs"]},
            "uncertainty": 0,
            "noise": noise,
            "valid": valid,
            "signal": signal,
        }
        full_families[h_name] = {
            "kind": kind,
            "seed": seed,
            "best_baseline": best_base_name,
            "candidate": {k: v for k, v in cand.items() if k not in ("words", "traces")},
            "reverse_check": {
                "bill": rev["bill"],
                "word_diffs": word_diffs,
                "trace_diffs": trace_diffs,
                "noise": noise,
            },
            "baselines": {
                bm: {k: v for k, v in vdict.items() if k not in ("words", "traces")}
                for bm, vdict in base_arms.items()
            },
        }
        print(
            "%s | cand=%d (%d/96, cols=%d, hits=%d/%d) | best_base=%s:%d (%d/96) | ko=%d (%d/96) | sig=%d | noise=%d"
            % (
                h_name,
                cand["bill"],
                cand["complete_racks"],
                cand["costs"]["columns"],
                cand["meta"]["transport_hits"],
                cand["meta"]["transport_attempts"],
                best_base_name,
                best_base["bill"],
                best_base["complete_racks"],
                ko["bill"],
                ko["complete_racks"],
                signal,
                noise,
            )
        )

    # Auxiliary erasure control (outside gate rows).
    erng = Random(971004)
    erefs = erng.sample(range(N), N)
    eracks = [erng.sample(range(N), N) for _ in range(96)]
    ecand = eval_arm("erasure_ctrl", "symmetry_transport_v2", erefs, eracks, 972004, reverse_refs=False)
    print(
        "erasure_ctrl_971004 (aux) | cand=%d (%d/96, hits=%d/%d, erasure_suspect=%s)"
        % (
            ecand["bill"],
            ecand["complete_racks"],
            ecand["meta"]["transport_hits"],
            ecand["meta"]["transport_attempts"],
            ecand["meta"]["erasure_suspect"],
        )
    )

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": ["active-motif-stagnation-symmetry-v2"],
        "rows": rows,
    }
    full_obj = {
        "schema": "wave46b.compass_symmetry_002.v1",
        "plan_sha256": plan_sha,
        "alphabet": ALPHABET,
        "dirty_pin": PIN,
        "families": full_families,
        "auxiliary_erasure_control": {
            k: v for k, v in ecand.items() if k not in ("words", "traces")
        },
    }
    pairs_path = HERE / "wave46b_symmetry_002_pairs.json"
    full_path = HERE / "wave46b_symmetry_002_full.json"
    pairs_path.write_text(json.dumps(pairs_obj, indent=2, sort_keys=True) + "\n", encoding="ascii")
    full_path.write_text(json.dumps(full_obj, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("wrote", pairs_path.name, "and", full_path.name)


if __name__ == "__main__":
    main()
