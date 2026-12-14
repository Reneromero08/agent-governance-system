# Replaying the 224–226 Compass and the independent resolution check

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolution224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

### Single-file arithmetic check

[check_resolution.py](check_resolution.py) can be sent on its
own. Use `python3 -I -S -B check_resolution.py`. This verifies
the bounds used at 31 and 37 with exact fractions. It needs no
Maass data. The [short proof](RESOLUTION224.md) explains what
the program checks and what its one-free-variable model permits.

[The shared filter](shared_log.py) also runs independently
with `python3 -I -S -B shared_log.py`. The [Fourier argument](SHARED_LOG.md)
explains the assumptions and the numerical comparisons.
[The gate](gas_preflight.py) prints example decisions under
`python3 -I -S -B gas_preflight.py`.

### Full Lab replay

Use the [previous environment](REPLAY222.md). The long replay
requires local experiment inputs, including earlier bands,
PARI/GP 2.17.3 and Lean 4.35.0. Set `PARI_GP` and
`THOUGHT_LEAN_BIN` to the executable paths and `TMPDIR`
to writable, managed, disk-backed Scratch. Work in this
directory. The launcher uses low priority, a fixed set of
four logical CPUs and single-threaded math libraries. Run
the steps sequentially. No GPU is needed.

The commands below read the committed records. They do not
regenerate the registrations or overwrite forecasts. Direct
replay inside `window224.py` runs both integrations anew,
checks the journal and also repeats the supplemental limits.
The shorter `band224.py direct --check --workers 4 --gp "$PARI_GP"`
alone would skip the additional limits. The revised
`digits224.py` includes the untransmitted disagreement at 37.
Some other stages change traversal order in check mode.
The prediction and evaluation stages use the same saved
state identifiers, with all admissions retained.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass224() {
    bash ../compass_cpu.sh "$@"
}

run_compass224 band224.py panel --check --workers 2
run_compass224 band224.py search --check --workers 2
run_compass224 band224.py edges --check --workers 2
run_compass224 band224.py predict --check --workers 2
run_compass224 band224.py extend --check --workers 2
run_compass224 band224.py sparse --check --workers 2
run_compass224 band224.py select --check --workers 2
run_compass224 band224.py queue --check --workers 2
run_compass224 band224.py policy --check --workers 2
run_compass224 band224.py strategy --check --workers 2
run_compass224 repeat224.py queries ask --check --workers 2
run_compass224 repeat224.py radius --check --workers 2
run_compass224 repeat224.py queries profile --check --workers 2
run_compass224 repeat224.py queries clip --check --workers 2
run_compass224 repeat224.py shared freeze --check --workers 2
run_compass224 repeat224.py cutoff archive --check --workers 2
run_compass224 synthesis224.py --check --workers 2
run_compass224 trials224.py supply --check --workers 2
run_compass224 trials224.py project --check --workers 2
run_compass224 warning224.py --check --workers 2
run_compass224 band224.py wave --check --workers 2
run_compass224 band224.py match --check --workers 2
run_compass224 repeat224.py sealed match --check --workers 2
run_compass224 assign224.py match --check --workers 2
run_compass224 band224.py fourth --check --workers 2
run_compass224 repeat224.py sealed fourth --check --workers 2
run_compass224 assign224.py fourth --check --workers 2
run_compass224 window224.py --check --workers 4 --gp "$PARI_GP"
run_compass224 band224.py weights --check --workers 2
run_compass224 band224.py fold --check --workers 2
run_compass224 band224.py phase --check --workers 3
run_compass224 band224.py pencil --check --workers 3

run_compass224 couple224.py --check --workers 1
run_compass224 repeat224.py sealed deliver --check --workers 1
run_compass224 repeat224.py shared deliver --check --workers 1
run_compass224 repeat224.py sealed respond --check --workers 1
run_compass224 repeat224.py shared respond --check --workers 1
run_compass224 repeat224.py sealed grade --check --workers 1
run_compass224 repeat224.py sealed questions --check --workers 1
run_compass224 local224.py gauge --check --workers 1
run_compass224 repeat224.py sealed judge --check --workers 1
run_compass224 local224.py local --check --workers 1
run_compass224 repeat224.py cutoff study --check --workers 1
run_compass224 repeat224.py primary grade --check --workers 1
run_compass224 repeat224.py sealed evaluate --check --workers 1
run_compass224 repeat224.py disclose paired --check --workers 1
run_compass224 repeat224.py sealed verify --check --workers 1
run_compass224 repeat224.py observer grade --check --workers 1
run_compass224 repeat224.py cutoff verify --check --workers 1
run_compass224 grade224.py --check --workers 1
run_compass224 two_heights.py transfer --check --workers 1
run_compass224 check_heights.py transfer --check --workers 1
run_compass224 height_menu.py transfer --check --workers 1
run_compass224 score_warning.py transfer --check --workers 1
run_compass224 resolution224.py --check --workers 1
run_compass224 figure224.py --check --workers 1
run_compass224 tail224.py history --check --workers 1
run_compass224 tail224.py transfer --check --workers 1
run_compass224 audit_tail224.py history --check --workers 1
run_compass224 audit_tail224.py transfer --check --workers 1
run_compass224 third224.py --check --workers 1
run_compass224 repeat224.py disclose stress --check --workers 1
run_compass224 digits224.py --check --workers 4 --gp "$PARI_GP"
run_compass224 repeat224.py disclose original --check --workers 1
run_compass224 repeat224.py disclose shared --check --workers 1
run_compass224 repeat224.py disclose geometry --check --workers 1
run_compass224 repeat224.py disclose cross --check --workers 1
run_compass224 repeat224.py disclose single --check --workers 1
run_compass224 repeat224.py disclose pooled --check --workers 1
run_compass224 repeat224.py confirm --check --workers 1

run_compass224 sensitivity224.py --check --workers 1
run_compass224 packet224.py --check --workers 1
run_compass224 figure_cutoff224.py --check --workers 1
run_compass224 verify_disk224.py --check --workers 1
run_compass224 preflight224.py --check --workers 1
run_compass224 sigma224.py --check --workers 1
run_compass224 -I -S gas_preflight.py
run_compass224 -I -S shared_log.py
run_compass224 verify_filter224.py --check --workers 1
run_compass224 brackets224.py --check --workers 1
run_compass224 filter224.py --check --workers 1
run_compass224 harmonic224.py --check --workers 1
run_compass224 figure_filter224.py --check --workers 1
run_compass224 figure_harmonic224.py --check --workers 1
run_compass224 -I -S check_resolution.py
run_compass224 -m unittest -q test_filter224 test_224 test_readings222 test_222 test_220 test_reach218 test_218 test_216 test_prefer214 test_replace214 test_fold214 test_shift212 test_cut212 test_rules212 test_choice210 test_game210 test_witness210 test_support210 test_208 test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass224 -m pytest -o addopts='' -q -p no:cacheprovider ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_compass224 ../../../../../FORMALGEN/cli.py audit . --strict
```

The [registrations](TRANSFER224.md) and commits document order
in this repository. As with the [previous replay](REPLAY222.md),
the protocol does not have external attestation of timing,
independence or spectral completeness. The checks concern
specific rational inequalities, numerical reconstructions,
stored receipts and finite candidate sets.

carrier: catalytic_tape
geometry: reproduce the wave and cutoff tests and verify the free-coordinate threshold
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh resolution224.py --check
hardware dependency: none
