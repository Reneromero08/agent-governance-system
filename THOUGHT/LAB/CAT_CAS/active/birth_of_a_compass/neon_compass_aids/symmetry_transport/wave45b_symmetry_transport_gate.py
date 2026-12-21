"""Preregistered Research Gate compass-symmetry/001 on 3 virgin service families.

FRAME: readout
OFF-FRAME: reconstruction benchmark on virgin anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B wave45b_symmetry_transport_gate.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preregistered compass-symmetry/001 gate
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

from symmetry_core import ALL_MASK, CAP, LIMIT, N, PAIRS, diagnose_rack, run_opaque_learner

ALPHABET = "ab01,;=:'\"()[]"
DIRTY = bytes(range(151, 151 + LIMIT))
PIN = hashlib.sha256(DIRTY).hexdigest()
CONFIGS = tuple(product((False, True), repeat=4))
PLAN_PATH = (HERE / "../../../../../_research/gates/compass-symmetry/001.plan.json").resolve()
HOLDOUTS = (
    ("fresh_kv_dsl_961001", "kv_dsl", 961001),
    ("fresh_bracket_lex_961002", "bracket_lex", 961002),
    ("fresh_framed_proto_961003", "framed_proto", 961003),
)
BASELINES = ("shortlex_early", "early_random", "spindle_splice_early", "random_swap_knockout")


def _pack(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("ascii")


def serve_kv_dsl(cfg_idx, s, erasure_ctrl=False):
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


def serve_bracket_lex(cfg_idx, s):
    a, b, c, d = CONFIGS[cfg_idx]
    op, cl = ("[", "]") if a else ("(", ")")
    sep = ";" if b else ","
    allow_nested = c
    keep_empty = d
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
                tokens.append(("txt", depth, "".join(buf)))
                buf = []
            depth += 1
            tokens.append(("open", depth))
        elif ch == cl:
            if depth == 0:
                return _pack(["err", "unmatched_close", len(tokens)])
            if buf:
                tokens.append(("txt", depth, "".join(buf)))
                buf = []
            elif keep_empty and tokens and tokens[-1] == ("sep", depth):
                tokens.append(("empty", depth))
            tokens.append(("close", depth))
            depth -= 1
        elif ch == sep:
            if buf:
                tokens.append(("txt", depth, "".join(buf)))
                buf = []
            elif keep_empty:
                tokens.append(("empty", depth))
            tokens.append(("sep", depth))
        else:
            buf.append(ch)
        i += 1
    if depth != 0:
        return _pack(["err", "unclosed", depth])
    if buf:
        tokens.append(("txt", 0, "".join(buf)))
    return _pack(["ok", tokens])


def serve_framed_proto(cfg_idx, s):
    a, b, c, d = CONFIGS[cfg_idx]
    op, cl = ("[", "]") if a else ("(", ")")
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
    if kind == "kv_dsl":
        return serve_kv_dsl(cfg_idx, s, erasure_ctrl=False)
    if kind == "erasure_ctrl":
        return serve_kv_dsl(cfg_idx, s, erasure_ctrl=True)
    if kind == "bracket_lex":
        return serve_bracket_lex(cfg_idx, s)
    if kind == "framed_proto":
        return serve_framed_proto(cfg_idx, s)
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
        "kv_dsl": [",", ";", "'", '"', ",,", ";;", "'a''a'", '"a""a"'],
        "bracket_lex": ["(", "[", ",", ";", "((a))", "[[a]]", "(a,)", "[a,]", "(a;)", "[a;]"],
        "framed_proto": [
            "(", "[", ",", ";", "'", '"',
            "(',)", "(';)", '(",)', '(";)',
            "[',]", "[';]", '[",]', '[";]',
        ],
    }
    for kind, wlist in witnesses.items():
        sigs = set()
        for cfg_idx in range(N):
            sigs.add(tuple(serve(kind, cfg_idx, w) for w in wlist))
        if len(sigs) != N:
            raise RuntimeError("family %s only has %d/16 separable configs" % (kind, len(sigs)))
    # Verify erasure_ctrl has only 8 distinct signatures over ALPHABET short+witness probes
    # and all 16 when '\n' (outside ALPHABET) is allowed.
    e_sigs_in = {tuple(serve("erasure_ctrl", i, w) for w in witnesses["kv_dsl"]) for i in range(N)}
    e_sigs_nl = {
        tuple(serve("erasure_ctrl", i, w) for w in witnesses["kv_dsl"] + ["'a''\n'", '"a""\n"'])
        for i in range(N)
    }
    if len(e_sigs_in) != 8 or len(e_sigs_nl) != 16:
        raise RuntimeError("erasure control sanity failed")


def eval_arm(kind, mode, refs, racks, seed, reverse_refs=False):
    dev = CatalyticDevice(kind)
    controls = list(reversed(refs)) if reverse_refs else list(refs)
    # ZERO kind passed to learner: purely opaque ask(i, w) -> int.
    words, columns, resolved, meta = run_opaque_learner(
        ALPHABET,
        lambda i, w: dev.query(controls[i], w),
        mode,
        seed=seed,
        cap=CAP,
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
        cand = eval_arm(kind, "symmetry_transport", refs, racks, learner_seed, reverse_refs=False)
        rev = eval_arm(kind, "symmetry_transport", refs, racks, learner_seed, reverse_refs=True)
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
        ko = base_arms["random_swap_knockout"]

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
            "reverse_check": {"bill": rev["bill"], "word_diffs": word_diffs, "trace_diffs": trace_diffs, "noise": noise},
            "baselines": {
                bm: {k: v for k, v in vdict.items() if k not in ("words", "traces")}
                for bm, vdict in base_arms.items()
            },
        }
        print(
            "%s | cand=%d (%d/96, hits=%d/%d) | best_base=%s:%d (%d/96) | ko=%d (%d/96) | sig=%d | noise=%d"
            % (
                h_name,
                cand["bill"],
                cand["complete_racks"],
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
    erng = Random(961004)
    erefs = erng.sample(range(N), N)
    eracks = [erng.sample(range(N), N) for _ in range(96)]
    ecand = eval_arm("erasure_ctrl", "symmetry_transport", erefs, eracks, 962004, reverse_refs=False)
    print(
        "erasure_ctrl_961004 (aux) | cand=%d (%d/96, hits=%d/%d, erasure_suspect=%s)"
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
        "trials": ["symmetry-transport-v1"],
        "rows": rows,
    }
    full_obj = {
        "schema": "wave45b.compass_symmetry_001.v1",
        "plan_sha256": plan_sha,
        "alphabet": ALPHABET,
        "dirty_pin": PIN,
        "families": full_families,
        "auxiliary_erasure_control": {
            k: v for k, v in ecand.items() if k not in ("words", "traces")
        },
    }
    pairs_path = HERE / "wave45b_symmetry_pairs.json"
    full_path = HERE / "wave45b_symmetry_full.json"
    pairs_path.write_text(json.dumps(pairs_obj, indent=2, sort_keys=True) + "\n", encoding="ascii")
    full_path.write_text(json.dumps(full_obj, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("wrote", pairs_path.name, "and", full_path.name)


if __name__ == "__main__":
    main()
