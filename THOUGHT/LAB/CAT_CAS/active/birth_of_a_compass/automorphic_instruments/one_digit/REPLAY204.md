# Replaying the 204–206 study

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Use the existing Lab Python, NumPy, SciPy, PARI/GP 2.17.3 and
Lean 4.35.0. Work from this directory with the launcher's
disk-backed Scratch environment. Set `PARI_GP` and
`THOUGHT_LEAN_BIN` to the corresponding binaries. The commands
below compare the saved bytes. Replaying a saved experiment
cannot recreate a blind test. See the [commit order](BAND204.md)
for the original forecast boundaries.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B reference204.py panel --workers 4 --check
python3 -B forecast204.py plan --workers 4 --check
python3 -B forecast204.py predict --workers 4 --check
python3 -B rescue204.py --workers 3 --check
python3 -B grid204.py --workers 3 --check
python3 -B reference204.py wave --workers 5 --check
python3 -B compare204.py match --check
python3 -B compare204.py fourth --check
python3 -B reference204.py direct --gp "$PARI_GP" --workers 8 --check
python3 -B grade204.py --check
python3 -B score204.py --check
python3 -B predict67.py --workers 3 --check
python3 -B grid67.py --workers 3 --check
python3 -B score67.py --check
python3 -B verify67.py --workers 4 --check
python3 -B exact204.py --check
python3 -B test_204.py -v
```

Use `compare204.py` for both matching stages. It checks that the
secondary predictions replace only the primary abstentions and
binds the combined comparison to the diagnostic input. The
original two-arm entry points cannot replay the three-arm files.
`score67.py` must report a failed reference criterion, even on a
successful replay. The subsequent test stores its own result.

## Lean and FormalGen

[The live verifier](../profile204/certify.py) imports the Lab
package, requires the pinned Lean version, checks the eight
[theorems](Profile.lean) and uses the paired verification API.
The shared wire vocabulary had no equivalent profiled Gram
entries. Both local mechanisms use the same labels, units and
exact intermediate values. The design variables are scaled by
a common power of two. The singular and out-of-range controls
must leave `computed_output` empty.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fg=../../../../../FORMALGEN/cli.py
python3 -B "$fg" wires
cd ../profile204
python3 -B -m pytest -q -p no:cacheprovider ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
python3 -B "$fg" check --require-equations maass_profile_gram.mechanism.json maass_profile_inverse.mechanism.json
python3 -B "$fg" chain --require-equations maass_profile_gram.mechanism.json maass_profile_inverse.mechanism.json
python3 -B certify.py --check
python3 -B test_integrity.py -v
python3 -B "$fg" audit . --strict
```

The verifier runs the exact rational ordering for 7,590 designs
and requires complete equation witnesses on 60 selected inputs.
It checks the actual input, intermediate and output fields,
the two kernel statuses, the saved numerical tests, the receipt
link and both regenerated evidence files. Use `--check` for
replay. `--create` was only used for initial issue. A directory
audit alone checks the records and their seals without replaying
every numerical forecast.

The verification was repeated during an update to FormalGen. The
CLI and library digest below was identical at start and finish.
Both linked receipts reproduced without changing the original
evidence. All 21 tests in the shared integrity module passed.
The [four local tests](../profile204/test_integrity.py) check
both the intact link and in-memory examples of missing or
modified inputs. The engine hash records a stable run of the updated code.
Recheck the hash after replay when using a changing checkout.

```bash
# In profile204, with the Bash shell
sha256sum ../../../../../FORMALGEN/cli.py ../../../../../FORMALGEN/formalgen/*.py | sha256sum
# 7ba3ca8de0be3bf37d86396676e3fe714b49d77b54cf3f1cbb83d62810600df4
```

The [separate sensitivity check](exact204.py) uses FormalGen's
Lean source verifier and checks five theorem dependencies and
a rational replay. Its output is a Lab calculation with pinned
inputs, separate from the two linked mechanism receipts.

carrier: catalytic_tape
geometry: paired variance witnesses and a numerical sensitivity check
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score204.py --check
hardware dependency: none
