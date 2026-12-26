"""Look up the four obligation proofs or certify a finite safe-forgetting cut."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .obligation_library import MODULES, ObligationLibrary
from .recovery import load_cases
from .theorem_library import require

DEMO = Path(__file__).resolve().parents[1] / "forgetting_cases.json"


def _validate(rows):
    require(type(rows) is list and rows, "expected a nonempty array of histories")
    shape = None
    for row in rows:
        require(type(row) is dict and set(row) == {"future", "permutation"},
                "each history needs exactly future and permutation")
        future, p = row["future"], row["permutation"]
        for xs in (future, p):
            require(type(xs) is list and all(type(x) is int and x >= 0 for x in xs),
                    "future and permutation must be arrays of natural numbers")
        require(p and sorted(p) == list(range(len(p))), "invalid tape permutation")
        shape = shape or (len(future), len(p))
        require(shape == (len(future), len(p)), "inconsistent future or tape domain")


def _plan(rows):
    """Number distinct pairs in first-occurrence order separately for each z."""
    n = len(rows[0]["permutation"])
    book = [[] for _ in range(n)]
    index = [{} for _ in range(n)]
    codes, inverse = [], []
    first, collision = {}, None
    for i, row in enumerate(rows):
        future = tuple(row["future"])
        undo = [0] * n
        for d, z in enumerate(row["permutation"]):
            undo[z] = d
        inverse.append(undo)
        code = []
        j = first.setdefault(future, i)
        for z, d in enumerate(undo):
            if collision is None and inverse[j][z] != d:
                collision = [j, i, z]
            pair = (future, d)
            if pair not in index[z]:
                index[z][pair] = len(book[z])
                book[z].append([list(future), d])
            code.append(index[z][pair])
        codes.append(code)
    labels = max(map(len, book))
    return dict(labels=labels, bits=(labels - 1).bit_length(), predictive_safe=collision is None,
                collision=collision, inverse=inverse, encode=codes, decode=book)


def _certificate(rows, plan):
    # All tokens come from our own finite types or validated natural numbers.
    # Rows and codes retain duplicates, so indices identify the user's histories.
    def array(xs):
        return "[" + ", ".join(xs) + "]"

    history = array(f"⟨{r['future']}, {r['permutation']}, {inv}⟩"
                    for r, inv in zip(rows, plan["inverse"], strict=True))
    book = array(array(f"({future}, {d})" for future, d in group)
                 for group in plan["decode"])
    collision = plan["collision"]
    case = "none" if collision is None else f"(some {tuple(collision)})"
    prediction = "true" if plan["predictive_safe"] else "false"
    n = len(rows[0]["permutation"])
    return f"""
namespace FormalGen.Forget
set_option maxHeartbeats 4000000
def histories : List Row := {history}
theorem submitted_cut :
    checkPlan histories {n} {plan['labels']} {plan['bits']} {plan['encode']} {book} {case} = true ∧
    predictive histories = {prediction} := by decide +kernel
theorem submitted_minimum :
    (∀ m, Fits request histories (List.range {n}) m ↔ {plan['labels']} ≤ m) ∧
    Fits request histories (List.range {n}) (2^{plan['bits']}) ∧
    ∀ b, b < {plan['bits']} → ¬Fits request histories (List.range {n}) (2^b) :=
  checked_minimum _ _ _ _ _ _ _ submitted_cut.1
end FormalGen.Forget
"""


def assess(rows):
    _validate(rows)
    plan = _plan(rows)
    proof = ObligationLibrary().certify(["forget"], _certificate(rows, plan))
    return dict(plan=plan, proof=proof)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--show", metavar="MODULE.THEOREM")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--demo", action="store_true")
    group.add_argument("--assess", metavar="JSON_OR_STDIN")
    parser.add_argument("--require-predictive", action="store_true",
                        help="exit 2 if the future label alone is unsafe")
    args = parser.parse_args(argv)
    if args.require_predictive and not (args.demo or args.assess):
        parser.error("--require-predictive requires --demo or --assess")
    try:
        if args.list:
            for module, entry in MODULES.items():
                for name in entry["named"]:
                    print(module + "." + name)
            return 0
        if args.show:
            result = ObligationLibrary().lookup(args.show)
        elif args.verify:
            result = ObligationLibrary().verify()
        else:
            result = assess(load_cases(DEMO if args.demo else args.assess))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if args.require_predictive and not result["plan"]["predictive_safe"]:
            return 2
        return 0
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"[formalgen obligations] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
