# PREREG E140 - the real-time Linux port

**Status:** declared before the E140 verifier run (the physical run is already recorded
in `results_even_rt/run.txt`).

**Frame:** readout, OFF-FRAME. A control for the E139 hardware confound.

**Hypothesis:** `SCHED_FIFO` priority restores the Linux port of the timing carrier. If
the even hidden control comes alive under `chrt -f 50`, the half-carrier test can be run
locally; if not, the Linux port is dead for a reason beyond scheduling priority and the
half-carrier question is blocked on Windows/Phenom.

**Predicted barrier:** the Linux even hidden control stays at chance under FIFO; the
Windows even hidden control remains the live reference. The half-carrier question is
then a hardware handoff, not a local measurement.

## Tests

```text
T1  the real-time priority is available (chrt -f 50 true, rtprio limit >= 50).
T2  the real-time even hidden control is not live.
T3  the real-time even candidate hidden gate is not live.
T4  the Windows even hidden control is live (reference).
T5  the real-time pins are true and the fold magnitude is exact.
```
