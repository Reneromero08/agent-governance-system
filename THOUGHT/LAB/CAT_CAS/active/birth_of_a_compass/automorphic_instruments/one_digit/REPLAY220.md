# Reproducing the 220–222 measurements and checking the proofs

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score220.py verify --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [main score](BAND220.md), [question costs](DISCLOSURE220.md)
and [bounded fits](BOUNDED220.md) use 61 JSON records plus
a journal of 34 direct integrations. The [next registration](TRANSFER222.md)
is separate. Use the [existing setup](REPLAY212.md) with PARI/GP
2.17.3, the corresponding libraries and Lean 4.35.0. Set
`PARI_GP` and `THOUGHT_LEAN_BIN` to the binaries. Use managed
disk-backed Scratch for `TMPDIR`. The [launcher](../compass_cpu.sh)
uses logical CPUs 8–11, nice 14 and one thread per math library.
The replay needs no GPU.

### Commands

Run from this directory. Every check compares with existing
evidence. None of these commands starts a fresh experiment or
replaces the saved forecasts. The direct check requires the
complete [journal](t220_integrals.jsonl) and recomputes both
meshes in reverse submission order without using cached answers.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass220() {
    bash ../compass_cpu.sh "$@"
}

for stage in panel search edges predict extend sparse select queue
do
    run_compass220 band220.py "$stage" --check --workers 1
done
for stage in policy strategy
do
    run_compass220 failures220.py "$stage" --check --workers 1
done
run_compass220 ask220.py --check --workers 1
run_compass220 cell220.py --check --workers 1
run_compass220 radius220.py freeze --check --workers 1
run_compass220 profile220.py --check --workers 1
run_compass220 band220.py phase --check --workers 1
run_compass220 paired220.py --check --workers 1

run_compass220 band220.py wave --check --workers 1
for stage in match fourth
do
    run_compass220 band220.py "$stage" --check --workers 1
    run_compass220 profile_compare220.py "$stage" --check --workers 1
done
for stage in weights fold
do
    run_compass220 band220.py "$stage" --check --workers 1
done
for stage in rank box normal gauge range free ablation
do
    run_compass220 "${stage}220.py" --check --workers 1
done
run_compass220 band220.py direct --check --workers 3 --gp "$PARI_GP"

run_compass220 deliver220.py --check --workers 1
run_compass220 radius220.py deliver --check --workers 1
run_compass220 reply220.py --check --workers 1
for stage in grade questions judge evaluate verify
do
    run_compass220 score220.py "$stage" --check --workers 1
done
for stage in rescue_score stress_score geometry cross supplement
do
    run_compass220 "${stage}220.py" --check --workers 1
done
run_compass220 digits220.py --check --workers 1 --gp "$PARI_GP"
run_compass220 figure220.py --check
run_compass220 -m unittest -q test_220 test_reach218 test_218 test_216 test_prefer214 \
    test_replace214 test_fold214 test_shift212 test_cut212 test_rules212 \
    test_choice210 test_game210 test_witness210 test_support210 test_208 \
    test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass220 -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_compass220 ../../../../../FORMALGEN/cli.py audit . --strict
```

### Record order

Git records file versions and their order. It cannot attest
to an independent clock, the operator's knowledge or a private
holdout. The numerical comparisons were generated in the same
lab as the predictions. Earlier states in the historical study
were already known. The new blind search is a separate test.

| Commit | What was recorded |
|---|---|
| `fa47f837` | [Original protocol](TRANSFER220.md) |
| `f9f25d07` | Catalogue, eleven-weight inputs, initial search, question and reply code |
| `07f50a44` | Forecasts, [budget failure](FAILURES220.md), [rounding study plan](CELL220.md), queue and policies |
| `a94c27fa` | One-weight predictions, zero original orders and cell interventions |
| `1a9ff850` | [Larger radii](RADIUS220.md) and both frozen supplementary lists |
| `9da60657` | [Profile search](PROFILE220.md) and four separate forecasts |
| `67694497` | Paired disclosure proof and scalar sampling diagnostic |
| `d27484bb` | Comparison waves and all five reciprocal assignment lists |
| `4fd10d2b` | Fourth-zero predictions |
| `1e1a98bc` | Comparison weights, folded diagnostic and exploratory rank matrices |
| `37158e5c` | One and six free weights on those matrices |
| `d2c0c0be` | Intermediate budgets, optimality law and [archival registration](GAUGE220.md) |
| `6936693b` | All 203 earlier states at three local scales |
| `5d8a96da` | Feasible projections and independent polygon vertices |
| `db0ea1d9` | Complete direct integration and journal |
| `f682dbfd` | Four restricted reply records |
| `8099bbc8` | Reply path correction and all endpoint decisions |
| `d2bc9fe0` | Original scores and empty primary disclosure set |
| `b414272c` | Four product policies |
| `9bbcb5c6` | Profile and cell outcomes, intervention table and primary proofs |
| `ff0a5537` | All disclosure subsets and alternative completions |
| `ec68635b` | Geometric method and second interval implementation |
| `1696e9cb` | Supplementary Lean comparisons |
| `98bd772b` | Free-coordinate proof, strict witnesses, regression tests and [figure](BAND220.png) |
| `eb0ed891` | Removal of 41 and high-precision cell diagnostics |

### Exceptions and independence

* [The budget wrapper](failures220.py) preserved an actual
  exception on two flagged rows as diagnostic results with no
  certified cutoff. Those rows cannot earn primary credit.
* The original decision code attempted to read
  `reply_proposal.json` after the writer had saved
  `t220_reply_proposal.json`. It stopped before producing
  decisions. The [routing wrapper](reply220.py) restricts
  input to the four expected basenames and supplies the
  same prefix as the writer. It calls the existing decision
  functions unchanged. No orders, replies or thresholds
  were changed. All decisions precede full grading.
* The [independent interval check](cross220.py) uses
  75-digit complex interval arithmetic on the same recorded
  values. Every emitted packet had one exact first-grid
  identity. Two packets disagree with second-grid rounding.
  The nearest second-grid vector separately agreed on each
  identity. Both misses are saved in the [record](t220_cross.json).
  This check includes all 320 product tests, 320 joint
  tests, 320 guide tests and 8,704 subset classifications.
* The [extra coefficient solves](digits220.py) start at the
  second grid. Their [records](t220_digits.json) preserve the
  requested precisions, grids, coefficient lists and version
  of the executable. The original discrete inputs remain
  the grading standard.

### Proof scope

The proof drivers use FormalGen's `certify_lean_source` via
[the verifier](verify188.py) and check the kernel status,
certificate, lock and printed dependencies. The seven proof
records have matching digests of 21 FormalGen source files.
The 50 distinct named checks across eleven Lean namespaces
allow only standard dependencies. The generated arithmetic
checks require no axioms.

| Record | Integer comparisons |
|---|---:|
| [Original scores and controls](t220_proofs.json) | 5,834 |
| [Interventions and certificates](t220_evaluation.json) | 3,240 |
| [Supplement and stressed questions](t220_supplement.json) | 4,801 |
| [Local separation and opposite weights](t220_free.json) | 1,369 |
| **Total, with repeated operands** | **15,244** |

The [original disclosure record](t220_questions.json) has
no arithmetic instances. See also the [two-reading proof](t220_paired.json)
and [bounded-fit proof](t220_normal.json). A verified
inequality can certify failure. The primary file includes
12 unsuccessful fourth comparisons on the two poor
forecasts repeated across three lists and two meshes.
The supplementary file includes 29 missed weights at 163
and three failed improvement tests.

The 117 Compass tests and 21 FormalGen integrity tests
passed. The strict directory audit covers the two existing
mechanisms `maass_difference` and `maass_inversion`.
Its scope excludes the new numerical records. The named
proof drivers provide their own receipts.

Python assembles the matrices, enclosures, residuals,
extrema, candidate lists and integer comparisons. Lean
checks the stated conditional laws and supplied arithmetic.
The evidence does not establish exact quadrature, completeness
of the spectrum, or a physical observation.

carrier: catalytic_tape
geometry: chronological seals, reverse replay and proof obligations for finite observers
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh score220.py verify --check
hardware dependency: none
