# Replaying the 210–212 measurements and decisions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh advice210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Start in this directory with the same Python stack as the
[previous band](REPLAY208.md). Use Python 3.14, NumPy 2.3.5,
SciPy 1.16.3, mpmath 1.3.0, Matplotlib 3.11.2 with Agg,
PARI/GP 2.17.3 and Lean 4.35.0. Set `PARI_GP` and
`THOUGHT_LEAN_BIN` to the corresponding executables and
`TMPDIR` to a writable managed disk-backed Scratch payload.
The launcher verifies the disk and cache directories, limits
each numerical library to one thread and runs all descendants
at nice 14 on CPUs 8–11 of this workstation. Use the same
Bash session for both blocks. The [launcher](../compass_cpu.sh)
changes no host settings.

## Reconstruct the panel and predictions

The complete recipe includes the initial catalogue and grid
generation. The [recorded order](BAND210.md) controls the
interpretation of the results. Replaying a prediction after
seeing an answer cannot restore blindness.

```bash
set -e -o pipefail
compass_cpu="$(realpath ../compass_cpu.sh)"
run_compass210() {
    bash "$compass_cpu" "$@"
}
for stage in panel search predict extend
do
    run_compass210 band210.py "$stage" --workers 4 --check
done
run_compass210 retry210.py --workers 3 --check
for stage in four fifth choices
do
    run_compass210 batch210.py "$stage" --workers 3 --check
done
run_compass210 menu210.py --check
run_compass210 band210.py wave --workers 4 --check
run_compass210 band210.py match --check
run_compass210 batch210.py match --check
run_compass210 band210.py fourth --check
run_compass210 batch210.py fourth --check
run_compass210 band210.py direct --gp "$PARI_GP" --workers 4 --check
for stage in base high next geometry judge extra_geometry extra_judge four correction optimum joint score extra_score gas
do
    run_compass210 score210.py "$stage" --workers 1 --check
done
for stage in judge210 witness210 prove210 wave_audit210 support210 cover210 ambiguity210 advice210 plot_advice210
do
    run_compass210 "$stage.py" --check
done
run_compass210 -m unittest -q test_choice210 test_game210 test_witness210 test_support210 test_208 test_four208 test_journal208 test_joint208 test_gas_boxes208
```

Use `batch210.py` for the four and fifth reflection readings.
The original reader needs complete coverage at these stages
and stopped before writing four readings. The batch reader
[adds only three absent packets](batch210.py). Matching and
fourth-zero checks still run separately on the two populations.
The updated [cost accounting](score210.py) charges four
additional local fits to the supplemental calculation.

The [journal](t210_integrals.jsonl) has one synced, hashed
entry per completed state and covers 32 states. A first pass
can reuse completed entries after interruption. A `--check`
requires a complete journal and redoes every integration in
reverse submission order. The fresh run reproduced every
stored record and the [direct output](t210_direct.json) exactly.
This checks reproducibility with the same code and executable.
The two different integration meshes check numerical sensitivity.

| SHA-256 | Value |
|---|---|
| GP binary | `66e8dde557113d01e4172e2589672ce2303c4cac8d4f9a229243d2feea9439bf` |
| Direct output | `15574ba8b544b8b470809163cd441a89e3d9489f5ec4db87c441e0d927731af6` |

The replays of the final scores, counterexamples, tight bounds,
diagnostic wave changes and figure matched the stored files.
All 43 local tests passed. The original panel generation and
expensive grids have stored sources and hashes. The reverse
integration check concerns the integrals alone. PNG comparison
can depend on the local font stack.

## Live FormalGen and Lean verification

```bash
cd ../probe210
fg=../../../../../FORMALGEN/cli.py
pair=(maass_probe_span.mechanism.json maass_probe_pivot.mechanism.json)
engine_snapshot210() {
    sha256sum "$fg" ../../../../../FORMALGEN/formalgen/*.py | sha256sum
}
before="$(engine_snapshot210)"
printf '%s\n' "$before"
run_compass210 "$fg" check --require-equations "${pair[@]}"
run_compass210 "$fg" chain --require-equations "${pair[@]}"
run_compass210 certify.py --check
run_compass210 test_integrity.py -v
run_compass210 "$fg" audit . --strict
run_compass210 -m pytest -o addopts='' -q -p no:cacheprovider ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
test "$before" = "$(engine_snapshot210)"
printf '%s\n' "$before"
```

The relative-path digest of the CLI and library was
`7ba3ca8de0be3bf37d86396676e3fe714b49d77b54cf3f1cbb83d62810600df4`
before and after verification. The [driver](../probe210/certify.py)
uses `formalgen.paired.verify_pair` and
`certify_mechanism_with_evidence` with exact numerical counts.
The [bridge](../probe210/binding.py) checks the local package
path, sources, transfer values, evaluated equations and point
witnesses for all 32 tables. A synthetic tie and crossing pass.
An inverted pair and a negative input fail. The [span](../probe210/evidence_span.json)
and [pivot](../probe210/evidence_pivot.json) records replayed
exactly with one verified parent link. The strict audit, five
[local integrity checks](../probe210/test_integrity.py) and
21 engine checks passed. The records keep state 17 for arithmetic
only, explicitly excluded from experimental credit. Creation
was a one-time operation. Use `--check` on existing evidence.

| Evidence | Scope |
|---|---|
| [Correction](t210_optimal.json) | 11 Lean laws and 128 sets of rational premises checked in Python |
| [Probe game](t210_proof.json) | 13 general Lean laws and 4,096 kernel-checked integer comparisons |
| [Cross-band coverage](t210_cover.json) | 256 exclusions, 42 comparisons for 21 competing pairs and 7 single-site counterexamples |
| [Changing uncertainty](t210_ambiguity.json) | 1,003 comparisons covering the state 26 tables, two bracket endpoints and the remaining 63 states |
| [Message rule](t210_advice.json) | Five Lean theorems, 56 bindings between observed classifications and the Lean predicates, all 15 partitions enumerated in Python |

The linked FormalGen equations cover the sum, gap, pivot and
radius of the lower score tables. The additional Lean checks
use the Lab's kernel interface separately. The interval arithmetic,
construction of weight boxes, numerical integrations and
[derivative bounds](support210.py) remain outside the formal
proof. Five tests on the directional bounds include an independent
80-digit derivative check and small-box corner evaluations.

[Return to the numerical results](BAND210.md) or
[inspect the measurement argument](ADVICE210.md).

carrier: catalytic_tape
geometry: separate the arithmetic proofs from the assumptions about the measured ratios
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh advice210.py --check
hardware dependency: none
