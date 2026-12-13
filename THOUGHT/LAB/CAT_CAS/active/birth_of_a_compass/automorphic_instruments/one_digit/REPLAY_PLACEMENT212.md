# Replay the placement and stopping tests

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Use the [212–214 environment](REPLAY212.md) and the same
managed disk-backed Scratch. Run from this directory. The
[launcher](../compass_cpu.sh) pins every numerical job to the
same four logical CPUs and reduces priority. No GPU is required.
All programs below reuse their committed inputs and compare
their outputs with saved bytes. The reference calculation takes
several minutes. These commands run in sequence.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_placement() {
    bash ../compass_cpu.sh "$@"
}
run_placement shift212.py --check --workers 2
run_placement compare_shift212.py --check --workers 3
run_placement residual212.py --check --workers 2
run_placement grade_shift212.py --check
run_placement bracket212.py --check
run_placement verify_shift212.py --check
run_placement backtest212.py predict --check --workers 2
run_placement grade_backtest212.py --check
run_placement figure_shift212.py --check
run_placement -m unittest -q test_shift212 test_cut212 test_rules212 \
    test_choice210 test_game210 test_witness210 test_support210 \
    test_208 test_four208 test_journal208 test_joint208 test_gas_boxes208
run_placement -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_placement ../../../../../FORMALGEN/cli.py audit . --strict
```

## Evidence order

| Commit | What was available |
|---|---|
| `ee953b6a` | [Prediction and tests](SHIFT212.md) after the results through 131 |
| `b6e31cc9` | [Nine designs per packet](t212_shift.json) before computing the six new comparison weights |
| `3738ba4b` | [Weighted inverse audit](t212_residual.json) and [comparison lemma](ResidualBox.lean) before scoring |
| `37873f10` | [Separate modular and projection comparisons](t212_shift_refs.json) |
| `e1c8061e` | [First grade](t212_shift_grade.json) including every miss |
| `377f1437` | [Follow-up protocol](BRACKET212.md) after seeing the first grade |
| `0e3066f0` | [Finite products, interval endpoints and guide choices](t212_bracket.json) |
| `ae21bbdd` | [Live Lean checks](t212_shift_proofs.json) and [wave rule](WaveGuide.lean) |
| `8fe25fbc` | [Backtest protocol](BACKTEST212.md) with fixed guide allowances |
| `a04916c9` | [65 earlier packets](t212_backtest.json) with choices before grading the new products |
| `4d92e12f` | [Backtest grade](t212_back_grade.json) including the original abstentions and reference fault |

## What was independently checked

The [forecast](shift212.py) and [earlier-band forecast](backtest212.py)
disable ordinary Python file opens inside prediction after loading
the inputs. The latter uses the committed supplemental wave and
46-pair fits for the three previous abstentions. The 108 design
executes alone in that run. Reverse submission order reproduces
the saved weights and choices. The [comparison run](compare_shift212.py)
regenerated all three reference values for each of 210 new
state and prime combinations in reverse order. The [first
grade](grade_shift212.py) additionally requires bitwise reproduction
of the old 61-pair weight vectors.

[The independent control](test_shift212.py) enumerates primes
again and accumulates each normalized Euler factor using
mpmath at 60 decimal places. It checks the maximum error against
both original meshes and the selected minimum against the wave,
including the quarantined state. All 100 choices and all 1,000
threshold decisions agreed. The largest absolute discrepancy in
relative error was below $3\times10^{-15}$. The test uses the
same input weights and stored wave and mesh values. It does
not recompute the underlying direct integrations. That procedure
is in the [previous replay](REPLAY212.md).

[The proof runner](verify_shift212.py) uses `certify_lean_source`
via the Lab wrapper and requires a live Lean 4.35.0 kernel.
It records engine hashes before and after execution, prints
axiom dependencies, checks eight statements and verifies
6,006 supplied rational comparisons in groups. The 5,088
interval comparisons concern the two rectangle families. The
918 remaining comparisons concern guide margins, the wave
premise on both meshes and contraction factors. The comparisons
apply to 212–214. The earlier panels use the same general rule
with Python rational checks. [The interval implementation](gas_boxes208.py)
and [the matrix products](residual212.py) remain Python checks.

The strict FormalGen directory audit additionally covers the two
existing mechanism files and their evidence seals. It is separate
from the new theorem verification. The regression run passed
63 tests and the FormalGen integrity suite passed 21.

[Interpretation and figure](PLACEMENT212.md)

carrier: catalytic_tape
geometry: replaying ten prime cutoffs with conditional error bounds
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh verify_shift212.py --check
hardware dependency: none
