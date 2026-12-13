# Replaying the 216–218 measurements and their conditional proofs

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

See [the main score](BAND216.md), [search geometry](EDGE_RESULT216.md)
and [the decisive reading](PIVOT_RESULT216.md). Run from this
directory with the [same environment](REPLAY212.md), including
PARI/GP 2.17.3, its libraries and Lean 4.35.0. Set `TMPDIR`
to an existing managed disk-backed Scratch payload. Set
`PARI_GP` and `THOUGHT_LEAN_BIN` to those executables. The
[launcher](../compass_cpu.sh) pins the numerical work to the
same logical CPUs 8–11 at nice 14, caps numerical library
threads and keeps caches on disk. No GPU is needed.

### Full numerical replay

Run these blocks in order from one Bash session. Each check
requires the committed inputs and compares the regenerated
record with the stored bytes. The journal check recomputes all
34 states in reverse submission order using both direct meshes.
It does not reuse completed values for the calculation. The
journal also binds the GP binary and source digests.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass216() {
    bash ../compass_cpu.sh "$@"
}
for stage in panel search edges predict extend sparse select
do
    run_compass216 band216.py "$stage" --check --workers 1
done
for program in queue216 policy216
do
    run_compass216 "$program.py" --check --workers 1
done
for stage in wave match fourth
do
    run_compass216 observe216.py "$stage" --check --workers 1
done
run_compass216 jump216.py --check --workers 1
for stage in match fourth
do
    run_compass216 bend216.py "$stage" --check --workers 1
done
run_compass216 observe216.py direct --gp "$PARI_GP" --check --workers 3
for stage in weights fold
do
    run_compass216 observe216.py "$stage" --check --workers 1
done
for program in pencil216 curve216 center216
do
    run_compass216 "$program.py" --check --workers 1
done
run_compass216 move216.py forecast --check --workers 1
```

### Short audit on the committed measurements

Use the same launcher function and environment. The [reference
ledger](t216_integrals.jsonl) and [direct record](t216_direct.json)
support an audit without reintegrating. The SHA-256 of the
direct record is
`6cc925795f7884677f1b06c57a3b599c8c3f4a0df6f151dac81cdb201f6e915e`.

```bash
for program in grade216 judge216 moved216 verify216 gap216 face216 cells216 pivot216 cross216 guard216 figure216
do
    run_compass216 "$program.py" --check --workers 1
done
run_compass216 -m unittest -q test_216 test_prefer214 test_replace214 test_fold214 \
    test_shift212 test_cut212 test_rules212 test_choice210 test_game210 test_witness210 \
    test_support210 test_208 test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass216 -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_compass216 ../../../../../FORMALGEN/cli.py audit . --strict
```

## Evidence order

The original score and the later diagnoses have different
evidential status. In particular, the last two rescued packets
were compared with a panel that had already been computed.
The primary forecast commit preceded that panel.

| Commit | What became available |
|---|---|
| `f5149dc3` | [Prospective protocol](TRANSFER216.md) |
| `bc116c1a` | [Survey](t216_survey.json), [search](t216_search.json), [edge logs](t216_edges.json) and [unpaired-grid follow-up](PENCIL216.md) |
| `96641f35` | [Predictions](t216_predictions.json), [extension](t216_extension.json), [sparse guide](t216_sparse.json), [selection](t216_selection.json), [queue](t216_queue.json) and [policy](t216_policy.json) before comparison waves |
| `3850d7ed` | [One more fit](JUMP216.md) after reading the failure logs |
| `81d89808` | [Comparison waves](t216_waves.json), [initial](t216_matches.json) and [primary matches](t216_primary_matches.json) |
| `9d643519` | [Initial](t216_fourths.json) and [primary fourths](t216_primary_fourths.json) before direct reference scoring |
| `026d2f90` | [Supplementary forecasts](t216_jump.json) |
| `a1ca07ac` | [Augmented assignment](t216_jump_matches.json) |
| `0917f175` | [Augmented fourths](t216_jump_fourths.json) |
| `711e9064` | [Three-sample theorem](EdgeWindow.lean) and [retrospective protocol](CURVE216.md) |
| `2d962617` | [Archived triples](t216_curve.json) |
| `9477e364` | [Reference weights](t216_weights.json) and [one-call test](CENTER216.md) |
| `ed1a2f2e` | [Local calls](t216_center.json) with and without the eight-step cap |
| `5f7ba1a7` | [Harmonic checks](t216_fold.json), [grid diagnosis](t216_pencil.json) and [placement intervention](MOVE216.md) after seeing the original coefficient errors |
| `55cbc785` | [Moved fit](t216_move.json) and menu choices before inspecting the direct errors |
| `71948d63` | Both meshes and the complete journal |
| `a052b1a5` | [Measurements](t216_results.json) on the three search budgets |
| `4f5ca760` | [Decision ledger](t216_judgment.json) |
| `e697415b` | [Placement scores](t216_moved.json) |
| `9117ec9f` | [Minimum-error calculation plan](GAP216.md) |
| `5fb73c42` | [First proof bundle](t216_proofs.json), [gap](t216_gap.json), [face test](FACE216.md) |
| `d73160f5` | [Endpoint reductions](t216_face.json) and [rounding-cell test](CELLS216.md) |
| `6a1999f8` | [Individual cells](t216_cells.json) and [subset protocol](PIVOT216.md) |
| `00d6fc32` | [Subset classification and target threshold](t216_pivot.json) |
| `f36dcc3d` | [Independent 75-digit cross-check](t216_cross.json) |
| `68fa57db` | [Sharp limits for one window](t216_guard.json) on the archived paths |

## Verification boundary

The 66 sweeps cost 2,042,650,512 global products. The initial
190 local fits became 232 with edge continuations and 335
with the queue. This primary search used 830,941,902 local
products. Two later fits added 3,429,216 local products. The
46-pair initialization, 61-pair fit, comparison waves,
projection checks and integrations are additional work.

The 72-term wave comparison and 47-term reader use different
reconstructions. The direct integration uses the second
47-term comparison vector and a different numerical method.
The maximum disagreements of the two meshes were below
$7.732\times10^{-10}$ for zeros and $2.472\times10^{-9}$ for
relative gas ratios. The comparison wave's first three zeros
agreed with the meshes to within .000104551. The largest
weight comparison spread was below $1.578\times10^{-9}$.
These checks share catalogue and model assumptions. They
cannot rule out common error or missing states.

| Lean receipt | General statements | Exact comparisons |
|---|---:|---:|
| [Wave, edge and prefix laws](t216_proofs.json) | 17 | 4,825 |
| [Minimum discrepancy](t216_gap.json) | 0 | 1,659 |
| [Euler product face reduction](t216_face.json) | 3 | 71 |
| [Recorded rounding intervals](t216_cells.json) | 0 | 2,805 |
| [Monotonicity and subsets](t216_pivot.json) | 3 | 936 |
| [Sharp one-step guards](t216_guard.json) | 3 | 0 |
| Total | 26 | 10,296 |

The live FormalGen certifier compiles the supplied source
with Lean 4.35.0. We check the reported dependencies of each
general statement. All five generated arithmetic proofs have
empty axiom lists. Some general laws were proved in prior
panels and are rechecked here. The 10,296 comparisons include
negative outcomes and repeated data across policies. Python
supplies the operands, extrema, transcendental enclosures,
subdivision checks and mapping from packets to comparisons.
Lean verifies the stated implications and integer arithmetic.
It does not verify the solver, quadrature, adequacy of an
uncertainty region or any claim about an actual singularity.

The [independent calculation](cross216.py) uses 75-digit
complex intervals to check the critical exclusions and
witnesses. It shares the numerical inputs and does not repeat
the optimizer. The regression run passed 91 Compass tests and
21 FormalGen integrity tests. The separate strict directory
audit verified both existing chained mechanisms. Its result
does not certify the new numerical model.

carrier: catalytic_tape
geometry: audit of staged wave and prime comparisons, sharp intervals and reading subsets
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh verify216.py --check
hardware dependency: none
