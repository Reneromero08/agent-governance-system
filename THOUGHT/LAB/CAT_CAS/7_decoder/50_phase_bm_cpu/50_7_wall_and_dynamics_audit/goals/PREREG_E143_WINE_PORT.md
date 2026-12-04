# PREREG E143 - the Windows binary under Wine

**SUPERSEDED (2026-12-02):** no E143 experiment or report exists. The Wine even-control
and half-carrier runs are recorded in E152; this prereg is historical.

**Status:** declared while the Wine even-control run is in progress (the run was launched
before this file was written; the formal readout is after it completes).

**Frame:** readout, OFF-FRAME. A hardware control for the Linux/Wine port question.

**Hypothesis:** the Windows `.exe` run under Wine on the same Ryzen may reproduce the
live Windows timing channel (the Windows even hidden control is AUC 1.000; the Linux port
is dead, E140). If Wine is live, the half carrier can be tested locally. If Wine is dead,
it is not a substitute for the Windows/Phenom hardware.

**Predicted barrier:** Wine uses the Linux scheduler and timer underneath, so the channel
is likely dead even though the binary is the Windows build. The Windows reference stays
the only live environment; the half-carrier question remains a hardware handoff.

## The object

```text
source: chiral_pdn_half.rs (half modes, Windows affinity module)
build:  Docker rust:1.97.1-bookworm, mingw-w64, target x86_64-pc-windows-gnu
binary: results/chiral_pdn_half.exe
run:    wine results/chiral_pdn_half.exe results_even_wine
then:   wine results/chiral_pdn_half.exe results_half_wine half-only (if even is live)
```

## Tests

```text
T1  the Windows .exe is built and Wine runs it.
T2  the Wine even hidden control is live (AUC >= 0.99) or not.
T3  if live, the half hidden/public/search cells are valid; if dead, they are confounded.
T4  the fold magnitude is exact and the pins are true.
T5  the Windows reference is live; the Linux port is dead (E140).
```
