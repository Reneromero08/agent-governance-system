# Replaying the 212–214 Compass measurements

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh order212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Use the same software as the [previous panel](REPLAY210.md).
Run from this directory with Python 3.14, NumPy 2.3.5, SciPy
1.16.3, mpmath 1.3.0, Matplotlib 3.11.2, PARI/GP 2.17.3
and Lean 4.35.0. Set `TMPDIR` to the existing managed disk
Scratch payload and `PARI_GP` and `THOUGHT_LEAN_BIN` to the
corresponding executables. The [launcher](../compass_cpu.sh)
restricts all invocations together to logical CPUs 8–11 and
low priority on this workstation. It caps numerical libraries
at one thread. No GPU access is necessary.

The complete replay includes long independent integrations,
comparison grids and reference projections. Run the blocks in
order in the same Bash session. The smaller checks at the end
can also use the committed evidence directly.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass212() {
    bash ../compass_cpu.sh "$@"
}
for stage in panel search
do
    run_compass212 band212.py "$stage" --workers 4 --check
done
for stage in edges predict extend four fifth
do
    run_compass212 forecast212.py "$stage" --workers 4 --check
done
run_compass212 choose212.py --workers 1 --check
for stage in wave match fourth
do
    run_compass212 measure212.py "$stage" --workers 4 --check
done
run_compass212 measure212.py direct --workers 4 --gp "$PARI_GP" --check
```

The [direct journal](t212_integrals.jsonl) binds each form and
the installed GP executable. The original write can resume
completed records. A check requires a complete first pass,
recalculates every integral with reverse submission order and
checks each record against the stored bytes. This guards against
caching or replay errors. Both runs use the same mathematical
integration code. The two meshes check a different source of
numerical sensitivity.

```bash
for stage in base high next geometry judge four correction optimum joint score gas
do
    run_compass212 score212.py "$stage" --workers 1 --check
done
for program in reflect212 place212 audit_reflect212 reach212 lengths212
do
    run_compass212 "$program.py" --workers 1 --check
done
for program in enclose212 decision212 span212 pool212 order212 bridges212 colors212 paired212 transfer_codes212 figure212
do
    run_compass212 "$program.py" --check
done
run_compass212 -m unittest -q test_cut212 test_rules212 test_choice210 test_game210 \
    test_witness210 test_support210 test_208 test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass212 -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
```

## What was frozen when

Replaying a forecast on a now known panel verifies its bytes.
The following sequence establishes its original interpretation.

| Commit | Evidence |
|---|---|
| `12c794ee` | [Main registration](TRANSFER212.md), before the new panel |
| `1ea3b33b` | Provisional abstentions, endpoint trajectories, first four readings |
| `79bf26e9` | Fifth residual and frozen choices for every binary partition of four lengths |
| `4fb1df12` | 72-term wave triples and reciprocal matches |
| `b5ce2c58` | Withheld fourth zeros before launching the direct integrations |
| `73edb7f4` | Secondary joint fits at 52 and 61 pairs |
| `b977d84b` | Every predicted contiguous length response before reading direct ratios |
| `2b9019da` | Equal-count and equal-range controls before reading the 107 references |
| `7b464ec9` | Reference grids and estimates graded through 107 |
| `6d9d20c4` | Predictions for 109, 113, 127 and 131 before generating their references |
| `b1d3febb` | First-pass integrals, interval judgments and ordered protocol proof |
| `4d8c0561` | Three-band reply census, lower and upper certificates |
| `d7b8dc44` | Joint two-site feasibility and replay of the six pooled partitions |

The later fits are diagnostics. The comparison grids and
integrations were running while some diagnostics were designed.
Only the main registration predates generation of the band.
The later 61-pair forecast uses eleven inputs and the stored
precursor. It selects heights from the recovered spectral
parameter. The [control](place212.py) reuses kernel entries
at shared heights and supplies each fit exactly its nominated
rows. Pair counts describe one final design, excluding the
shared search and precursor.

## Lean and FormalGen

The proofs are propositions, so this replay calls the Lab
library's `certify_lean_source` directly, via [the checked
wrapper](verify188.py). The [ordered proof](t212_order.json)
records the engine file hashes, Lean version, source and lock
digests and axiom audit. [The three-reply proof](t212_colors.json)
requires that same engine snapshot. A changed installation
requires reviewing its results against the recorded hashes.
The script retains the original receipts.

The kernel checks the logic in [PrimeCuts](PrimeCuts.lean)
and [ThreeReplies](ThreeReplies.lean). The second part checks
integer inequalities obtained by clearing rational denominators.
Python computes the error boxes and translations into these
inequalities. The kernel does not verify the quadrature, the
analytic model, the packet-to-state correspondence or the
interval arithmetic implementation. There is no new FormalGen
mechanism chain in this panel. The [old equation receipts](REPLAY210.md)
have a different scope.

The earlier feedback audit also checks its eleven laws and
140 optimality certificates. The 58 local tests include all
two-site, four-length binary tables, random six-length systems,
an obstruction with touching intervals, common-vector controls
and the Hecke derivatives. The separate FormalGen integrity
suite contains 21 tests. See [numerical results](BAND212.md)
and [the communication model](MESSAGES212.md).

carrier: catalytic_tape
geometry: one shared CPU budget and a verified order of prediction and measurement
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh order212.py --check
hardware dependency: none
