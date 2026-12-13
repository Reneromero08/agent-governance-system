# Replaying the 218–220 experiment and checking the proofs

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

See the [band results](BAND218.md), [scalar search](PHASE_RESULT218.md)
and [single-weight interventions](INTERVENTION218.md). Use the
[previous setup](REPLAY212.md) with PARI/GP 2.17.3, library paths
and Lean 4.35.0. Set `PARI_GP` and `THOUGHT_LEAN_BIN` to the
respective binaries. Use the existing managed disk-backed
Scratch payload for `TMPDIR`. The [launcher](../compass_cpu.sh)
sets CPU affinity to logical CPUs 8–11, runs at nice 14
and limits numerical library thread counts. No GPU is required.

Run from this directory in a single Bash session. These checks
compare with committed bytes and refuse to overwrite results.

### Full measurements

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass218() {
    bash ../compass_cpu.sh "$@"
}
run_compass218 rules218.py --check
for stage in panel search edges predict extend sparse select queue policy
do
    run_compass218 band218.py "$stage" --check --workers 1
done
run_compass218 strategy218.py --check --workers 1
run_compass218 phase218.py --check --workers 1
run_compass218 reach218.py --check --workers 1
for stage in wave match fourth weights fold
do
    run_compass218 observe218.py "$stage" --check --workers 1
done
run_compass218 observe218.py direct --gp "$PARI_GP" --check --workers 3
```

The direct check requires the complete [journal](t218_integrals.jsonl).
It recomputes the two direct meshes in reverse submission order
without using cached answers. Every result must agree with the
journal, including the bindings to the executable, inputs and
source. The [integrated data](t218_direct.json) have SHA-256
`073ea0e30736b68834f2b79175abce1897d8264c6e3d7fa03f52a0e7c99894d7`.

### Shorter audit of existing records

After defining the function above, the following checks verify
the scores and proofs without repeating the integrations.

```bash
for stage in grade judge verify interval pivot evaluate questions theory cross figure
do
    run_compass218 "${stage}218.py" --check --workers 1
done
run_compass218 -m unittest -q test_reach218 test_218 test_216 test_prefer214 \
    test_replace214 test_fold214 test_shift212 test_cut212 test_rules212 \
    test_choice210 test_game210 test_witness210 test_support210 test_208 \
    test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass218 -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_compass218 ../../../../../FORMALGEN/cli.py audit . --strict
```

### Evidence order

| Commit | Record |
|---|---|
| `a531a445` | [Transfer rules](TRANSFER218.md) |
| `8331e9cd` | [Abstract counterexample](SELECTIVE218.md) and conditional policy laws |
| `7d1d385c` | Original survey, blinded packets, initial search and [sampling diagnostic](PHASE218.md) |
| `138026f2` | All four forecast arms, local trials and product decisions |
| `ef58f68c` | [One-site test](INTERVAL218.md) during generation of the comparison wave |
| `2f0ff783` | Comparison wave and reciprocal assignments |
| `cc9c0893` | All held-out fourth predictions |
| `e2aa221e` | [One changed weight](REACH218.md) during the first direct integration pass |
| `b0431f2a` | [Exploratory predictions](t218_reach.json) before inspecting gas or weight references |
| `1d14625e` | Complete direct numerical results and input-bound journal |
| `ac6f1196` | Separate scalar sampling comparison |
| `fb9184b7` | [Disclosure test](QUESTIONS218.md) after preliminary feasibility inspection |
| `47ad72e6` | Counterfactuals and exact disclosure subsets |
| `96548fdc` | Interval laws and a retrospective rule for asking questions |
| `6dc9ffd0` | Independent hidden weight estimates and fivefold diagnostic |
| `fd98427f` | Main reconciliation and controls |
| `535dfa0c` | Four product policies on all four cohorts |
| `74f9db55` | Both last-weight bounds, including the development control |
| `80b10dde` | Prime interventions and feasibility on the full menu |
| `c778a73c` | Independent complex interval arithmetic |
| `04ea1527` | Exact comparisons, law checks and figure |

### What was verified

The calculation uses the current FormalGen `certify_lean_source`
entry point and the returned kernel status, lock and certificate
digests. It checks printed dependencies of named theorems and
allows only the usual standard Lean dependencies. The generated
integer comparisons must have no axioms. All 21 tracked verifier
source files had identical hashes across the proof records for
this band. The pinned Lean version was 4.35.0.

| Record | Arithmetic comparisons | Scope |
|---|---:|---|
| [Primary](t218_proofs.json) | 6,812 | Assignments, fourth predictions, hidden weights, controls, disks and corrections |
| [Minimum error](t218_interval.json) | 505 | Actual passing products ending at 163 and the development control |
| [Prime cells](t218_pivot.json) | 960 | Fixed and padded sets for 22 |
| [Interventions](t218_evaluation.json) | 3,542 | Sign and exclusion checks, deduplicated within this record |
| [Disclosures](t218_questions.json) | 165 | Disclosed answers and alternative targets |

The total of 11,984 includes shared operands and repeated
measurements. There are 47 distinct named law checks across
the records, counting each namespace and theorem name once.
The primary record lists 33 unsuccessful accuracy inequalities
at 163. They are the 32 midpoint misses plus the separate
vertex estimate on packet 6. A verified comparison can certify
failure of a numerical prediction.

The replay also ran 104 Compass tests and 21 FormalGen integrity
tests. The independent strict directory audit covers two existing
chained mechanisms, `maass_difference` and `maass_inversion`.
It does not certify the new numerical records. The specific
proof drivers above provide the Lean evidence for this band.

Python supplies the quadrature, rounding, enclosures, identities,
counts, candidate roots, extrema and comparisons. Lean checks
the conditional laws in their stated domains and the supplied
arithmetic. Mathematical completeness of the state list, validity
of the physical model and exact quadrature are outside those
claims. All reported outcomes concern the numerical panel.

carrier: catalytic_tape
geometry: reproducible measurement order and scope of the conditional laws
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh verify218.py --check
hardware dependency: none
