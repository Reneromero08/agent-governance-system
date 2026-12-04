# PREREG E139 - the half-frequency physical carrier

**Status:** declared before the E139 verifier run (the physical half-carrier run is
already recorded in `results_half/run.txt`; the verifier is the formal readout).

**Resolved by E152/E153 (2026-12-02):** E152's Wine compatibility lane was live for the
even hidden control (0.911/0.928) and the half hidden control (0.965, candidate hidden
0.938), but E153 reran the half hidden control natively on the Phenom: 0.611 / null
0.679, NOT LIVE; candidate hidden 0.406 / null 0.580, NOT LIVE. The Wine result did not
reproduce. The E139 Ryzen Linux inconclusive was the Ryzen port, not the carrier; the
native half carrier is not established. The public tape is null.

**Frame:** readout, OFF-FRAME. A physical wall measurement, not a forward bridge.

**Hypothesis:** the half-frequency fold-odd pattern `cos(pi k d/N)` might light the
hidden orientation lane and the public one-bit search on the local Ryzen timing
carrier, where the even `cos(2 pi k d/N)` does not.

**Predicted barrier:** the half pattern is not a load-time carrier. The hidden half
control may not be live, the public half cell stays a null, and the candidate search
stays at chance. The even carrier's hidden control is the liveness reference.

**Amended in place 2026-12-02, after the same-OS control.** The "half carrier is not
live" reading is withdrawn. The Linux even hidden control is at chance (0.592/0.681 at
n=8, 0.627/0.692 at n=10), while the Windows even hidden control is 1.000. The Linux
port of the timing carrier is not live, so the half-carrier null is confounded and the
result is `INCONCLUSIVE_LINUX_PORT_NOT_LIVE`, not a half-carrier negative.

## The object

```text
even reference: results/chiral_pdn_native_result.json (hidden AUC 1.000)
half run:       results_half/chiral_pdn_native_result.json
half search:    results_half/chiral_pdn_candidate_search_result.json
half carrier:   chiral_pdn_half.rs (half flag, Linux sched_setaffinity pin)
```

## Tests

```text
T1  the even hidden control is live (AUC >= 0.99).
T2  the half hidden control is not live (AUC <= null95 + 0.03).
T3  the half public cell is no crossing.
T4  the half candidate search is no crossing.
T5  the half hidden candidate gate is not live.
T6  the fold magnitude is exact (1.000) and the pins are true.
```
