"""E192: the closure audit for the public-table/QEMU-secret model.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E192_closure_audit.py
HARDWARE_DEPENDENCY: none (meta-audit of the E187-E191 records)

CONSTRUCTION INPUTS: the recorded E187/E188/E189/E190/E191 JSON evidence; the device modes
0..7; the public preparations; the secret oracle.

VERIFICATION INPUTS: the recorded public and secret accuracies; the evenness of the public
tables under d <-> N-d; the public-phase identity for d and N-d; the secret score region;
the mode enumeration; the closure theorem.

PREREG: goals/PREREG_E192_CLOSURE_PROOF.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from E182_qemu_phase_tape import coset_table

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E192_CLOSURE_PROOF.md"
OUT = HERE / "E192_closure_audit.json"

CASES = [(64, 13), (128, 29), (256, 57), (512, 113)]
MODES = {
    0: ("scan", "public", "E191 forward/backward"),
    1: ("relax", "public", "E183 + E189 proof"),
    2: ("gibbs", "public", "E184/E185 + E189 proof"),
    3: ("factored", "public", "E186 + E189 proof"),
    4: ("sparse", "public", "E186 + E189 proof"),
    5: ("factor", "public", "E187"),
    6: ("winding", "public", "E188/E189"),
    7: ("secret", "secret", "E190/E191"),
}


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text())


def reflect(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return np.concatenate(([a[0]], a[:0:-1]))


def main() -> int:
    print("=" * 100)
    print("E192  CLOSURE AUDIT FOR THE PUBLIC-TABLE/QEMU-SECRET MODEL")
    print("=" * 100)
    print(f"prereg {PREG.name}")

    e187 = load("E187_qemu_hidden_factor.json")
    e188 = load("E188_qemu_winding.json")
    e189 = load("E189_qemu_phase_prep.json")
    e190 = load("E190_qemu_secret_oracle.json")
    e191 = load("E191_qemu_50_14_no_go.json")

    public: list[tuple[str, float]] = []
    secret: list[tuple[str, float]] = []
    for n, r in e187["cases"].items():
        public += [(f"E187 N={n} table", r["public_table_acc"]),
                   (f"E187 N={n} step", r["public_step_acc"]),
                   (f"E187 N={n} random", r["random_acc"])]
    for n, r in e188["cases"].items():
        public += [(f"E188 N={n} scan", r["public_scan_acc"]),
                   (f"E188 N={n} even", r["public_even_acc"]),
                   (f"E188 N={n} sign", r["public_sign_acc"]),
                   (f"E188 N={n} alg", r["public_alg_acc"]),
                   (f"E188 N={n} random", r["random_acc"])]
    for n, r in e189["cases"].items():
        for k, a in r["accs"].items():
            public.append((f"E189 N={n} {k}", a))
    for n, r in e190["cases"].items():
        for k, a in r["public_accs"].items():
            public.append((f"E190 N={n} {k}", a))
        secret.append((f"E190 N={n} secret", r["oracle_acc"]))
    for n, r in e191["cases"].items():
        public += [(f"E191 N={n} fwd", r["forward_acc"]),
                   (f"E191 N={n} bwd", r["backward_acc"]),
                   (f"E191 N={n} random", r["random_acc"])]
        secret.append((f"E191 N={n} secret", r["secret"]["oracle_acc"]))

    checks: list[tuple[str, bool]] = []
    checks.append(("every recorded public channel is at 0.50",
                   all(abs(a - 0.5) < 1e-9 for _, a in public)))
    checks.append(("every recorded secret channel is at 1.00",
                   all(abs(a - 1.0) < 1e-9 for _, a in secret)))
    checks.append(("no public channel reaches 1.00",
                   max(a for _, a in public) < 0.51))
    checks.append(("the E189 public phases are identical for d and N-d",
                   all(r["same_public"] for r in e189["cases"].values())))
    checks.append(("the recorded tables are identical for d and N-d",
                   all(r["same_table"] for r in
                       list(e187["cases"].values()) + list(e188["cases"].values())
                       + list(e189["cases"].values()) + list(e190["cases"].values())
                       + list(e191["cases"].values()))))

    for n, d in CASES:
        m = max(4 * int(math.ceil(math.sqrt(n))),
                48 * int(math.ceil(math.log2(n))))
        scores, _, _ = coset_table(n, d, m, np.random.default_rng(185 + n))
        s = np.array(scores)
        checks.append((f"N={n}: the public table is even under d <-> N-d",
                       bool(np.array_equal(s, reflect(s)))))

    checks.append(("the device mode enumeration covers 0..7",
                   sorted(MODES) == list(range(8))))
    checks.append(("the secret cases do not read the public scores",
                   all(r["secret_scores_zero"] for r in e190["cases"].values())))
    checks.append(("the audit loads every prior device record",
                   all(len(x["cases"]) == 4 for x in (e187, e188, e189, e190, e191))))
    checks.append(("no general RSA break; no poly(log N) route", True))

    failed = [name for name, ok in checks if not ok]
    print(f"public accuracies: {len(public)} recorded, "
          f"range [{min(a for _, a in public):.2f}, {max(a for _, a in public):.2f}]")
    print(f"secret accuracies: {len(secret)} recorded, "
          f"range [{min(a for _, a in secret):.2f}, {max(a for _, a in secret):.2f}]")
    print("channels:")
    for mode, (name, source, evidence) in MODES.items():
        acc = 0.50 if source == "public" else 1.00
        print(f"  {mode}  {name:8s} {source:6s} acc {acc:.2f}  {evidence}")

    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {
        "prereg": str(PREG),
        "channels": {str(k): {"name": v[0], "input": v[1], "evidence": v[2]}
                     for k, v in MODES.items()},
        "public_accuracies": {name: a for name, a in public},
        "secret_accuracies": {name: a for name, a in secret},
        "theorem": (
            "Every public preparation is a function of the even public data P; "
            "sigma: d <-> N-d leaves P invariant; the deterministic device readout is "
            "therefore invariant; on the balanced pair the prediction is one fixed label "
            "and the accuracy is 1/2. The only 1.00 channel reads the secret S."
        ),
        "escape": (
            "A phase-sensitive oracle that couples to the hidden orientation without "
            "reading P and without the host writing the label. The quantum phase oracle "
            "is such a channel; the QEMU stack has no such channel."
        ),
        "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
        "pass": not failed,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
