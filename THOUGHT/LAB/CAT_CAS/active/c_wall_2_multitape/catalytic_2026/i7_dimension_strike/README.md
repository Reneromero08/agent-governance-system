# i7_dimension_strike

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: m=5 I7 homogeneous-D5 dimension strike artifacts index
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite m=5 homogeneous D=5 layer; no unrestricted Boolean or wall claim

Files for the deterministic m=5 homogeneous-D5 dimension strike:

- `i7_d5_solver.c` -- C99 sparse GF(2) solver and certificate emitter.
- `i7_dimension_probe.py` -- pure-stdlib Python driver and verifier.
- `REPORT.md` -- findings, tables, limits, and replay commands.
- `i7_dimension_results.json` -- generated deterministic results.

Run from the repository root with the repository venv:

```sh
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/i7_dimension_strike/i7_dimension_probe.py
```

All labels are homogeneous total-degree-5 layer results; no unrestricted
Boolean or wall-crossing claim is made. All walls remain OPEN.
