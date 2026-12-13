# Replaying the sparse wave and the conditional error tests

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

See the [measurements](BAND214.md) and [counterfactuals](COMPENSATION214.md).
Use the [212 environment](REPLAY212.md) with the same installed
GP executable, its libraries, Python, numerical dependencies,
Matplotlib and Lean 4.35.0. Set `TMPDIR` to managed on-disk
Lab Scratch, `PARI_GP` to the PARI/GP 2.17.3 executable and
`THOUGHT_LEAN_BIN` to Lean. Run here. The
[launcher](../compass_cpu.sh) restricts the processes to the
same four logical CPUs, reduces priority and caps numerical
library threads. No GPU is required. The commands below run
sequentially. The single-worker settings trade time for headroom.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass214() {
    bash ../compass_cpu.sh "$@"
}
for stage in panel search edges predict extend
do
    run_compass214 band214.py "$stage" --check --workers 1
done
run_compass214 sparse214.py --check --workers 1
run_compass214 select214.py --check
run_compass214 queue214.py --check
for stage in wave match fourth
do
    run_compass214 observe214.py "$stage" --check --workers 1
done
run_compass214 observe214.py direct --gp "$PARI_GP" --check --workers 3
run_compass214 weights214.py --check --workers 1
run_compass214 budget214.py --check
run_compass214 disc214.py --check
run_compass214 fold214.py --check
```

A saved [journal](t214_integrals.jsonl) binds each state to
its inputs and GP binary. The write path can resume completed
states. The check path requires all 34 records, regenerates
both meshes uncached in reverse order and checks every record.
The [72-term comparison wave](t214_waves.json) has a different
reconstruction from the 47-term forecast signal. The direct
integrals use the second 47-term reference vector. Shared
model and catalogue assumptions remain. Reverse execution
checks reproducibility. It adds no new states.

For a shorter audit using the existing evidence, run the
following block after defining `run_compass214` as above.

```bash
for program in grade214 diagnose214 verify214 replace214 prefix214 prefer214 figure214
do
    run_compass214 "$program.py" --check
done
run_compass214 -m unittest -q test_prefer214 test_replace214 test_fold214 test_shift212 \
    test_cut212 test_rules212 test_choice210 test_game210 test_witness210 \
    test_support210 test_208 test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass214 -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_compass214 ../../../../../FORMALGEN/cli.py audit . --strict
```

## Evidence order

| Commit | What became available |
|---|---|
| `0cd1d1c0` | [Original prediction](TRANSFER214.md) before generating the band |
| `958c0bcf` | [Panel](t214_survey.json), [sweeps](t214_search.json), [edge repairs](t214_edges.json) and [supplemental protocol](QUEUE214.md) |
| `59082f87` | [Dense forecasts](t214_predictions.json), [initialization](t214_extension.json), [sparse forecasts](t214_sparse.json), [choices](t214_selection.json), [queue continuation](t214_queue.json) |
| `7df5d38a` | [Matches](t214_matches.json) and [supplemental matches](t214_extra_matches.json) before fourth zeros |
| `7b0d0b72` | [Fourth zeros](t214_fourths.json) and [supplemental fourth zeros](t214_extra_fourths.json) before direct integration |
| `d5fef22d` | [Conditional charge rule](FOLD214.md) during integration, before inspecting direct errors |
| `af33d99e` | [Correction budgets](t214_budget.json) before measuring the harmonic |
| `3269b0fc` | [Disk protocol](DISC214.md) after inspecting guide gaps, before direct errors |
| `3ef638ed` | [Disk predictions and opposite witnesses](t214_disc.json) |
| `72105a5e` | [Reference weights](t214_weights.json), [harmonic measurements](t214_fold.json), [rational lemmas](FoldBudget.lean) |
| `a6254d7f` | [Direct meshes](t214_direct.json) and complete journal |
| `a190c64d` | [Original and supplementary grades](t214_results.json) |
| `c70f92c3` | [Error and decision checks](t214_diagnostic.json) |
| `add55051` | [FormalGen results](t214_proofs.json), [figure](BAND214.png), [single-weight intervention plan](LAST214.md) |
| `9646ae4a` | [First intervention](t214_last.json) and [earlier-weight test](PREFIX214.md) |
| `f0f9d23a` | [Full menu intervention](t214_prefix.json) and [independent 60-digit checks](test_replace214.py) |
| `064a7764` | [Conditional prefix law](SafePrefix.lean) and [retrospective policy comparison](t214_prefer.json) |

## What is verified

* The [panel audit](panel_audit214.py) checks catalogue coverage,
  both mesh differences, the 72-term reference triples, journal
  identities, search costs, the resolved sign counts of the
  reconstructed signals, the reciprocal rule and the fourth
  errors. The first search spent 63 sweeps and 139 local fits,
  149 fits including edge repairs, 155 with the continuation.
  Total global products were 1,933,408,314. The edge-inclusive
  local and response counts were 341,857,584 and 675,778,176.
  The continuation added 14,952,726 and 27,212,544 respectively.
  These are search costs. Both the 46-pair initialization and
  the 61-pair refit are additional. The fine diagnostic costs
  31,335 heights on the original forecasts, 32,287 with the
  continuation.
* The largest disagreement between integration rules was
  below $3.29\times10^{-10}$ for zeros and $7.22\times10^{-10}$
  for ratios. The largest reference triple difference was below
  0.00001229. All 232-mode comparison solves had rank 231,
  residual below $7.14\times10^{-11}$ and error through 47
  below $7.24\times10^{-10}$. For primes 53–163, two further
  projections chose the strongest denominator of three heights
  separately on each grid. The worst spread among these three
  estimates was below $9.62\times10^{-10}$. These are measured
  agreements, without a rigorous bound on the common error.
* [FormalGen](verify214.py) submits seven general rational
  statements to the pinned Lean kernel and audits their axioms.
  The finite proof checks 3,242 supplied comparisons including
  the continuation, the 28 weight failures at 163 and 102
  comparisons on the three uncertainty witnesses. The
  [last-weight](replace214.py) and [prefix](prefix214.py)
  checks add 377 and 1,383 endpoint comparisons. The
  [prefix policy](prefer214.py) adds three general statements and
  1,764 comparisons of disk premises and inclusion conditions,
  for 10 general statements and 6,766 comparisons in all. The generated
  arithmetic proofs have empty axiom lists. Python forms the
  operands, chooses extrema and checks the interval partitions.
  Lean does not verify the numerical solver, transcendental
  enclosures, physical model or validity of the guide radii.
* [Regression tests](test_fold214.py) recompute gas products
  and gamma corrections to 55 digits, verify conservative
  rounding and test both kinds of tangency, missing data and
  bad premises. A separate 60-digit test recomputes the original
  and substituted weights, every interval endpoint in the
  single-weight test and two reference vectors for every
  candidate in the prefix test. The strict FormalGen directory
  audit is a separate check of the two existing chained
  mechanisms. It is independent of the new Lean certificates.
  The full run passed 79 Compass tests and 21 FormalGen integrity
  tests. The uncached reverse integration reproduced the direct
  record with SHA-256
  `87181b7d5e378b076ef23ef45d1829959a982e8d40933f00b94d28345e7839ef`.

carrier: catalytic_tape
geometry: sealed stages, independent references and interval arithmetic
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh verify214.py --check
hardware dependency: none
