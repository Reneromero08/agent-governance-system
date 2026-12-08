# E140 - the Linux port is not live even under real-time priority

**Prereg:** `goals/PREREG_E140_LINUX_RT_PORT.md`
**Code:** `experiments/E140_linux_rt.py`
**Run:** `experiments/E140_run.txt`
**Data:** `experiments/E140_linux_rt.json`
**Hardware run:** `rust_baremetal/results_even_rt/run.txt`

**Frame:** readout, OFF-FRAME. A control for the E139 hardware confound.

**Later (E152):** the Windows binary under Wine is live for the even hidden control
(0.911/0.928); the Linux port remains dead. The Wine port is the local live reference.

---

## 1. The question

E139 found the Linux port of the timing carrier at chance while the Windows run is live
at `AUC 1.000`. E140 tests whether real-time priority (`SCHED_FIFO`) restores the Linux
port. If it does, the half-carrier test can run locally; if not, the port is dead for a
reason beyond scheduling and the half-carrier question is a handoff.

## 2. The measurement

```text
rtprio limit 95; chrt -f 50 true exit 0; rt_ok=True
Windows even hidden   AUC 1.000 / null95 0.676   GATE LIVE
Windows even hidden   AUC 1.000 / null95 0.686   GATE LIVE
RT Linux even hidden  AUC 0.634 / null95 0.677   NOT LIVE
RT Linux even hidden  AUC 0.598 / null95 0.696   NOT LIVE
RT Linux public       AUC 0.595 / null95 0.677   NO CROSSING
RT Linux shuffle      AUC 0.605 / null95 0.700   NO CROSSING
RT Linux search       AUC 0.532 / null95 0.588   NO CROSSING
RT Linux search       AUC 0.457 / null95 0.593   NO CROSSING
RT Linux search hid.  AUC 0.541 / null95 0.563   GATE NOT LIVE
RT Linux search hid.  AUC 0.462 / null95 0.572   GATE NOT LIVE
fold magnitude exact 1.000, pins true/true
```

Checks 5/5:

```text
PASS C1 the real-time priority is available (chrt -f 50, rtprio >= 50)
PASS C2 the real-time even hidden control is not live
PASS C3 the real-time even candidate hidden gate is not live
PASS C4 the Windows even hidden control is live (reference)
PASS C5 the real-time pins are true and the fold magnitude is exact
```

Verdict: `LINUX_PORT_NOT_LIVE_UNDER_FIFO`.

## 3. What it means

Real-time priority is not the missing piece. The Linux even hidden control stays at
chance under `SCHED_FIFO`, while the Windows run is `1.000`. The cause is elsewhere:
compiler/timing source, the CPU frequency governor, the memory allocator, or the SMT
topology. E140 does not identify the cause; it rules out scheduling priority.

The half-carrier question is therefore a hardware handoff, not a local measurement. It
needs the live Windows environment or the Phenom S3 sideband.

## 4. The wall

```text
1  the Windows even hidden control is live at AUC 1.000.
2  the Linux even hidden control is at chance under normal and FIFO priority.
3  the Linux port is dead for a reason beyond scheduling.
4  the half-carrier question is open on Windows/Phenom; no local claim.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
