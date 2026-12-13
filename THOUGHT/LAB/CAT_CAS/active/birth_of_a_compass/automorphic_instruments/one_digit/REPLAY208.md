# Replaying the 208–210 numerical and proof checks

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Start in this directory with the Lab's disk-backed managed
Scratch for temporary files and caches. Set `PARI_GP` and
`THOUGHT_LEAN_BIN` to the executables. These checks used Python
3.14, NumPy 2.3.5, SciPy 1.16.3, mpmath 1.3.0, Matplotlib
3.11.2 with Agg, PARI/GP 2.17.3 and Lean 4.35.0. The figure
check compares PNG bytes and can depend on font rendering.

Run the two blocks in the same Bash session, one job at a time.
The [CPU launcher](../compass_cpu.sh) puts every invocation
and its children on the same four logical CPUs (8 through 11
on this workstation), at reduced priority with one thread per
numerical library. This keeps overlapping processes within a
shared CPU budget. It makes no persistent changes. On other
hosts choose an available group of at most four CPUs.

Set `TMPDIR` to a writable managed Scratch payload before
launching. The launcher checks the disk and cache directories
and refuses to start Python if this session lacks write
access. The launcher applies to jobs started through it.
Other processes keep their own settings.

```bash
set -e -o pipefail
compass_cpu="$(realpath ../compass_cpu.sh)"
run_compass208() {
    bash "$compass_cpu" "$@"
}
run_compass208 reference208.py panel --workers 3 --check
run_compass208 reader208.py search --workers 3 --check
run_compass208 reader208.py predict --workers 3 --check
run_compass208 predict208.py --workers 3 --check
run_compass208 test_208.py -v
run_compass208 grid208.py base --workers 3 --check
run_compass208 grid208.py high --workers 3 --check
run_compass208 grade208.py --check
run_compass208 judge208.py --check
run_compass208 test_joint208.py -v
run_compass208 joint208.py --check
run_compass208 reference208.py wave --workers 3 --check
run_compass208 reader208.py match --check
run_compass208 reader208.py fourth --check
run_compass208 test_journal208.py -v
run_compass208 direct208.py --gp "$PARI_GP" --workers 4 --check
run_compass208 score208.py --check
run_compass208 test_four208.py -v
run_compass208 four208.py predict --workers 2 --check
run_compass208 four208.py hold --workers 2 --check
run_compass208 grid_four208.py --workers 2 --check
run_compass208 check_four208.py --check
run_compass208 feedback208.py --check
run_compass208 certify_feedback208.py --check
run_compass208 test_gas_boxes208.py -v
run_compass208 gas_gap208.py --check
run_compass208 gas_sites208.py --check
run_compass208 gas_refine208.py --check
run_compass208 plot_sites208.py --check
```

## Interruption and custody

The [order of commitments](BAND208.md) distinguishes the
original predictions from later analysis. A replay checks the
stored calculations. It cannot recreate a blind forecast.
A successful replay must retain the miss at 61, the initial
miss-detection failure at 67, the shortfall on the signed
correction at 71 and the later missed count at 103.

[Direct integration](direct208.py) checks the wave and match
inputs against Git before starting. In the initial `--write`
run, it locks the [journal](t208_integrals.jsonl), appends and
syncs each completed state and rejects duplicate, incomplete or
inconsistent entries. The run key covers sources, inputs and
the GP executable. A valid unfinished first pass can reuse
completed rows when relaunched. It does not relaunch itself.
Use `--check` for the completed experiment. That mode requires
a complete journal and recomputes every integral in reverse
submission order, without substituting saved values.

The fresh replay matched all 33 states and the saved
[direct results](t208_direct.json) byte for byte.

| SHA-256 | Value |
|---|---|
| GP binary | `66e8dde557113d01e4172e2589672ce2303c4cac8d4f9a229243d2feea9439bf` |
| Direct results | `7fb03d65fdaebd5bad3a27ce02ff048914f44717d3d0f150037aa0de05230999` |

## Live Lean and FormalGen verification

```bash
cd ../tail208
set -eo pipefail
fg=../../../../../FORMALGEN/cli.py
engine_snapshot() {
    sha256sum "$fg" ../../../../../FORMALGEN/formalgen/*.py | sha256sum
}
before="$(engine_snapshot)"
printf '%s\n' "$before"
run_compass208 "$fg" wires | sed -n '1p'
run_compass208 "$fg" check --require-equations maass_tail_contrast.mechanism.json maass_tail_solve.mechanism.json
run_compass208 "$fg" chain --require-equations maass_tail_contrast.mechanism.json maass_tail_solve.mechanism.json
run_compass208 certify.py --check
run_compass208 test_integrity.py -v
run_compass208 "$fg" audit . --strict
run_compass208 -m pytest -o addopts='' -q -p no:cacheprovider ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
test "$before" = "$(engine_snapshot)"
printf '%s\n' "$before"
```

The relative-path digest of the live CLI and library was
`7ba3ca8de0be3bf37d86396676e3fe714b49d77b54cf3f1cbb83d62810600df4`
before and after verification. Four [local tests](../tail208/test_integrity.py)
and 21 engine integrity tests passed. A different engine
revision needs its own replay before claiming compatibility.

The [driver](../tail208/certify.py) calls `formalgen.paired.verify_pair`
and `certify_mechanism_with_evidence` with zero-tolerance
`NumericalTestSpec` counts. The [bridge](../tail208/bridge.py)
checks the Lab package path, the exact transfer and outputs,
33 kernel-verified equation witnesses and 66 attaining vectors.
It rejects opaque laws, unresolved conditions and interface-only
steps. Both [contrast](../tail208/evidence_contrast.json) and
[solution](../tail208/evidence_solve.json) receipts replayed byte
for byte with one resolved upstream link. The counts refer to
the sealed predictions and their error model. They do not use
the reference answers. `--create` was used only on first issue.

The 14 laws in [Tail.lean](Tail.lean) cover the paired readings.
The 11 laws in [Correction.lean](Correction.lean) cover the
later [correction](TAIL208.md). The [exact replay](t208_optimal.json)
checks 132 sets of premises. For the [gas comparison](PROBES208.md),
five additional Lean theorems discharged 132 integer exclusions
and seven single-site comparisons with no axioms. Those proofs
start with the supplied integer bounds. They leave the numerical
integration, enclosure implementation and physics outside their
scope.

carrier: catalytic_tape
geometry: reproducing the successful predictions and failed controls
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B score208.py --check
hardware dependency: none
