# E139 - the Ryzen Linux port is dead; the native Phenom is the carrier

**Prereg:** `goals/PREREG_E139_HALF_CARRIER.md` (amended in place 2026-12-02)
**Code:** `experiments/E139_half_carrier.py`
**Run:** `experiments/E139_run.txt`
**Data:** `experiments/E139_half_carrier.json`
**Hardware runs:** `rust_baremetal/results_half/run.txt` (half) and
`rust_baremetal/results_even_linux/run.txt` (same-OS even control)

**Frame:** readout, OFF-FRAME. A physical wall measurement, not a forward bridge.

> **Provenance (2026-12-02):** E139 measured the Ryzen Linux port, not Linux as a
> whole. The native carrier is the Phenom (E144-E151, E153). The recorded Windows
> 1.000 is a historical artifact, not a control. E152 is a Wine compatibility
> footnote; do not use it as a native result.

**Resolution (E152/E153, 2026-12-02):** E152 ran a Wine compatibility half control
(hidden 0.965, candidate hidden 0.938; public 0.600, candidate search 0.520). E153 ran
the half hidden control natively on the Phenom: 0.611 / null 0.679, NOT LIVE; candidate
hidden 0.406 / null 0.580, NOT LIVE. The Wine result did not reproduce. The E139 Ryzen
Linux inconclusive was the dead Ryzen port, not the carrier; the native carrier is the
Phenom, but the native half hidden is not established. The public tape is null.

---

## 1. The question

E138 showed the half-frequency fold-odd cosine `cos(pi d/N)` is still `r`-periodic in
simulation. E139 asks the physical question on the local Ryzen timing carrier: does the
half-frequency pattern couple to the carrier, light the hidden orientation lane, or
select the true fold sign?

The native Phenom even hidden control is the liveness reference (E144-E146). The
recorded Windows run is `AUC 1.000` at n=8 and n=10, but it is a historical artifact
(MSVC .pdb; likely the QEMU guest; not rerun), not a control.

## 2. The measurement

The half run and a same-OS even control were compiled from the same Rust source with a
Linux `sched_setaffinity` pin. All pins are true/true.

```text
recorded Windows hidden   AUC 1.000 / null95 0.676   HISTORICAL
recorded Windows n=10      AUC 1.000 / null95 0.686   HISTORICAL
Ryzen Linux even hidden    AUC 0.592 / null95 0.681   NOT LIVE
Ryzen Linux even n=10      AUC 0.627 / null95 0.692   NOT LIVE
Ryzen Linux search hidden  AUC 0.468 / null95 0.580   GATE NOT LIVE
Ryzen Linux search n=10    AUC 0.467 / null95 0.571   GATE NOT LIVE
half hidden control        AUC 0.615 / null95 0.685   NOT LIVE
half public cell           AUC 0.685 / null95 0.682   NO CROSSING
half public shuffle        AUC 0.618 / null95 0.670   NO CROSSING
half candidate search      AUC 0.506 / null95 0.588   NO CROSSING
half search hidden control AUC 0.424 / null95 0.561   GATE NOT LIVE
fold magnitude exact 1.000, pins true/true
```

Checks 6/6:

```text
PASS C1 the recorded Windows even hidden control is live (historical; AUC >= 0.99)
PASS C2 the Ryzen Linux even hidden control is not live (the same-host confound)
PASS C3 the half hidden control is not live
PASS C4 the half public cell is no crossing
PASS C5 the half candidate search is no crossing
PASS C6 the fold magnitude is exact and the pins are true
```

Verdict: `INCONCLUSIVE_LINUX_PORT_NOT_LIVE`.

## 3. The correction

The first reading, "the half carrier is not live," is **withdrawn**. It assumed the even
hidden control would be live on the same Ryzen Linux run. It is not: the Ryzen Linux even
hidden control is at chance (`0.592/0.681` and `0.627/0.692`), and the Ryzen Linux even
candidate hidden gate is at chance (`0.468/0.580` and `0.467/0.571`). The recorded
Windows run is `1.000` but historical.

So the correct statement is: the **Ryzen Linux port of the timing carrier is not live**.
The Phenom Linux port is the native carrier. The half-carrier null is confounded by the
dead Ryzen port and says nothing about the half carrier. The half-carrier question
was tested natively on the Phenom by E153 and is not live (0.611 / null 0.679).

The likely cause is scheduling: the Windows-target harness sets
`THREAD_PRIORITY_ABOVE_NORMAL`, while the Ryzen Linux port only pins with
`sched_setaffinity`. A real-time priority (`SCHED_FIFO`) or an isolated CPU would be
needed to reproduce the channel on the Ryzen; the Phenom uses isolated cores 2-5.

## 4. The next step

The half carrier was run natively on the Phenom (E153) and is not live; do not use
Windows, Wine, or QEMU. The half source is `chiral_pdn_half.rs`; the Linux affinity
module is active and the half modes are selected with `half-only`.

The native half hidden control is `0.611 / null 0.679`; the candidate hidden gate is
`0.406 / null 0.580`. The native carrier is the Phenom, but the bound half carrier is
not established.

## 5. The wall

```text
1  the recorded Windows 1.000 is historical, not a control.
2  the Ryzen Linux even hidden control is at chance; the Ryzen port is not live.
3  the native Phenom is the carrier; E153 native half hidden is 0.611 / null 0.679: NOT LIVE.
4  the E152 Wine 0.965 did not reproduce natively; it is a compatibility artifact.
5  the half public remains null; the native half hidden is not established.
6  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
