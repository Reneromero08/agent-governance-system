"""Autonomous symmetry-transport discovery on Compass's exact spindle benchmark.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B wave45a_spindle_symmetry_transport.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, autonomous experiment-transform discovery on spindle services
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
KB = (HERE / "../../knowability_reports").resolve()
if str(KB) not in sys.path:
    sys.path.insert(0, str(KB))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_spindle as audit
import spindle
from symmetry_core import ALL_MASK, CAP, N, PAIRS, diagnose_rack, run_opaque_learner

FAMILIES = ("csv.reader", "shlex", "textwrap")
MODES = (
    "symmetry_transport",
    "random_swap_knockout",
    "spindle_splice_early",
    "shortlex_early",
    "early_random",
)
PUBLISHED_SPINDLE_LIVE = {
    "csv.reader": {"bill": 487208, "unresolved": 96},
    "shlex": {"bill": 80959, "unresolved": 0},
    "textwrap": {"bill": 481588, "unresolved": 96},
}


def eval_mode(family, mode, refs, racks, reverse_refs=False):
    dev = audit.Device(family)
    controls = list(reversed(refs)) if reverse_refs else list(refs)
    words, columns, resolved, meta = run_opaque_learner(
        spindle.ALPHABET,
        lambda i, w: dev.query(controls[i], w),
        mode,
        seed=117081 + family,
        cap=CAP,
    )
    setup = dict(dev.cost)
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
    missing_pairs = len(PAIRS) - resolved.bit_count()
    return {
        "mode": mode,
        "bill": bill,
        "unresolved_racks": unresolved,
        "complete_racks": len(racks) - unresolved,
        "missing_pairs": missing_pairs,
        "columns": len(words),
        "max_word_len": max((len(w) for w in words), default=0),
        "max_diag_calls": max_calls,
        "setup_calls": setup["calls"],
        "total_calls": dev.cost["calls"],
        "total_inputs": dev.cost["inputs"],
        "total_restored": dev.cost["restored"],
        "meta": meta,
        "words": words,
        "traces": traces,
    }


def main():
    report = {
        "schema": "wave45a.spindle_symmetry_transport.v1",
        "published_spindle_live": PUBLISHED_SPINDLE_LIVE,
        "families": {},
    }
    for f, name in enumerate(FAMILIES):
        rng = Random(951701 + f)
        refs = rng.sample(range(N), N)
        racks = [rng.sample(range(N), N) for _ in range(96)]
        fam_res = {}
        live = None
        for mode in MODES:
            res = eval_mode(f, mode, refs, racks, reverse_refs=False)
            if mode == "symmetry_transport":
                live = res
            fam_res[mode] = {k: v for k, v in res.items() if k not in ("words", "traces")}
        rev = eval_mode(f, "symmetry_transport", refs, racks, reverse_refs=True)
        word_diffs = sum(a != b for a, b in zip(live["words"], rev["words"])) + abs(
            len(live["words"]) - len(rev["words"])
        )
        trace_diffs = sum(a != b for a, b in zip(live["traces"], rev["traces"], strict=True))
        noise = word_diffs + trace_diffs
        fam_res["reverse_check"] = {
            "bill": rev["bill"],
            "word_diffs": word_diffs,
            "trace_diffs": trace_diffs,
            "noise": noise,
        }
        report["families"][name] = fam_res
        st = fam_res["symmetry_transport"]
        ko = fam_res["random_swap_knockout"]
        er = fam_res["early_random"]
        print(
            "%s | sym=%d (%d/96, hits=%d/%d, erasure=%s) | ko=%d (%d/96) | early_rand=%d (%d/96) | rev_noise=%d"
            % (
                name,
                st["bill"],
                st["complete_racks"],
                st["meta"]["transport_hits"],
                st["meta"]["transport_attempts"],
                st["meta"]["erasure_suspect"],
                ko["bill"],
                ko["complete_racks"],
                er["bill"],
                er["complete_racks"],
                noise,
            )
        )
    out_path = HERE / "wave45a_spindle_symmetry_results.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("wrote", out_path.name)


if __name__ == "__main__":
    main()
