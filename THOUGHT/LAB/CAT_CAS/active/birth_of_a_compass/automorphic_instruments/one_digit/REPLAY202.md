# How to replay the 202–204 calculations

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Run from this directory in the existing Lab environment with
Python, NumPy, SciPy, PARI/GP 2.17.3 and Lean 4.35.0. Use managed
disk-backed Scratch for temporary files. Set `PARI_GP` and
`THOUGHT_LEAN_BIN` to the local binaries when needed. Use
`--check` to recompute and compare the stored bytes. The
reference panel and wave stages are separate from the reader.
The initial evidence used `--write`, and `--create` for the
linked receipts. Do not overwrite the committed data.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B reference202.py panel --workers 4 --check
python3 -B forecast202.py fit --workers 4 --check
python3 -B exact202.py --check
python3 -B reference202.py wave --workers 5 --check
python3 -B forecast202.py match --check
python3 -B forecast202.py fourth --check
python3 -B reference202.py direct --gp "$PARI_GP" --workers 8 --check
python3 -B geometry202.py --check
python3 -B sources202.py --check
python3 -B score202.py --check
python3 -B predict53.py --workers 3 --check
python3 -B check53.py reference --workers 4 --check
python3 -B check53.py score --check
python3 -B placement202.py predict --workers 4 --check
python3 -B placement202.py score --check
python3 -B fixed202.py predict --workers 3 --check
python3 -B fixed202.py score --check
python3 -B turning202.py --check
python3 -B test_202.py -v
```

## FormalGen

These equations use local labels for Hecke-weight errors.
They are absent from the shared vocabulary. Independent checks
of both records and the live chain are separate from the audit.
The [paired driver](../monitor202/certify.py) checks the current
source hashes relative to the evidence directory, replays the
rational projection, runs the six theorem dependency checks and
compares both linked receipts byte for byte. The input checks
bind each result to the requested state and all three intermediate
errors. An out-of-bounds negative control must yield no output.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fg=../../../../../FORMALGEN/cli.py
python3 -B "$fg" wires
cd ../monitor202
python3 -B "$fg" check --require-equations maass_monitor_errors.mechanism.json maass_monitor_losses.mechanism.json
python3 -B "$fg" chain maass_monitor_errors.mechanism.json maass_monitor_losses.mechanism.json --require-equations
python3 -B certify.py --check
python3 -B "$fg" audit . --strict
```

The live chain requires `equation_witness_verified`, the actual
`computed_output` and exact transfers. The audit checks custody
and connectivity. It does not replay the numerical experiment.

carrier: catalytic_tape
geometry: frozen transfer, exact residual projection and placement controls
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score202.py --check
hardware dependency: none
