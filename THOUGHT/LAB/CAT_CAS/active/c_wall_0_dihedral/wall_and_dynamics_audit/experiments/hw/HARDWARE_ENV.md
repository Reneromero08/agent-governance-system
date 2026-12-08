# Hardware environment and reproduction

Host `catcas` (Tailscale `catcas-ts`): AMD Phenom II X6 1090T, 6 cores, 31 GB,
Debian 13, kernel 6.12.86, isolcpus 2-5, gcc 14.2.0, Rust 1.96.0.

The local Ryzen 9 5900X is a different host: its Linux timing port is dead (E140).
The native carrier is the Phenom. Do not use Wine, QEMU, or a Windows PE target to
recover a result; E152 is a retired compatibility footnote.

## Sources in this directory

```text
chiral/chiral_dual_lane_fullcontrol.c   base for E144-E147, E149, E151
chiral/chiral_dual_lane_fixed.c         E144, true candidate 2x
chiral/chiral_dual_lane_fixed5.c        E145, true candidate 5x
chiral/chiral_dual_lane_fixed16.c       E146, true candidate 16x
chiral/chiral_dual_lane_half.c          E147, half-frequency public tape
chiral/chiral_dual_lane_sine.c          E149, 50.14 sine quadrature
chiral/chiral_dual_lane_phase.c         E151, phase-encoded drive
chiral/chiral_dual_lane_full.c          first dual-lane harness
chiral/chiral_dual_lane_lockin.c        slot2-lineage lock-in
chiral/chiral_dual_lane.c               history
chiral/chiral_dual_lane_corrected.c     history

slot2/slot2_pdn_lockin.c                E148 slot2 harness source
slot2/slot2_pdn_run.h                   E148 slot2 orchestration header
slot2/slot2_pdn_analyze.py              E148 analysis
slot2/run_fast_topology.sh              topology sweep
slot2/run_controls.sh                   silent/scramble controls
slot2/run_sweep.sh                      matrix sweep
slot2/run_topology_sweep.sh             topology sweep
slot2/run_t300.sh                       long 300-trial matrix
slot2/final_aggregate.sh                aggregate helper
slot2/aggregate.py                      aggregate helper
slot2/finalize.py                       finalize helper
```

The Rust timing harness is at
`THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/08_chiral_phase_kickback/rust_baremetal/chiral_pdn_half.rs`.

## Build and run

```bash
# Phenom chiral harness (E151 example; fixed/fixed5/fixed16/half/sine are the same)
gcc -O2 -pthread -march=amdfam10 -Wall -Wextra chiral_dual_lane_phase.c \
    -o dual_lane_phase -lm
./dual_lane_phase --n 8 --trials 42 --seed 42 --csv dual_lane_phase.csv

# slot2 harness
gcc -O2 -pthread -march=amdfam10 -Wall -Wextra slot2_pdn_lockin.c -o slot2 -lm
# the control scripts also use ./slot2ctrl; build it from the same source
cp slot2 slot2ctrl
./run_fast_topology.sh

# native Rust half harness (E153)
rustc -O chiral_pdn_half.rs -o chiral_pdn_half_native
./chiral_pdn_half_native results_half_native half-only
```

## Audio cosine oracle (E66b/E67/E154)

The E40 chain is on the local Ryzen: EVO4 playback `hw:1,0`, HDA line-in capture
`hw:2,0`, 48 kHz. E154/E155 use N=1024/4096, `f_k = 500 + k*46.875` or
`500 + k*11.71875` Hz, `k=1..256`, a 0.8 s tone and a 1.0 s capture. The 500 Hz base is
common-mode and cancels in the reference subtraction; the delay slope is still
`2 pi d/N`. The phase window is fixed at 0.35-0.75 s inside the tone; the RMS-chosen
window was contaminated by the low-frequency start transient. The raw run logs print
`k*F0` in the calibration table, not the base-shifted tone; the JSON and the phase fit
use the base.

## Retired compatibility lane (E152)

E152 ran a Windows-target PE under Wine on the Ryzen. It is a compatibility footnote,
not a native result. Do not rebuild it. The native half hidden control is E153 on the
Phenom.

## Environment notes

- `chrt -f 50` is available; the Ryzen Linux port stays dead (E140).
- The Linux build `results/chiral_pdn_half` is ignored by `results/.gitignore`.
- Python venv: `.../agent-governance-system/.venv-linux/bin/python`.
- Dependencies: `requirements-lab.txt` at the lab root.
- Temperatures: the harness vetoes at 68 C on the Phenom; the slot2 runs use the
  same k10temp path.
