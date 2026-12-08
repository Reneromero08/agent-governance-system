# E124 - the physical S3 chiral PDN reconciliation

**Prereg:** `goals/PREREG_E124_S3_PHYSICAL.md`
**Code:** `experiments/E124_s3_physical.py`
**Run:** `experiments/E124_run.txt`
**Data:** `experiments/E124_s3_physical.json`

**Frame:** readout, OFF-FRAME. Verifies the existing physical run and corrects the audit.

---

## 1. The finding

E121's audit listed the chiral PDN native run as "physical, unlaunched". That is wrong.
The run exists in the repo and was executed on this host: AMD Ryzen 9 5900X, sender
CPU 4, receiver CPU 5, 64 slots, 144 s, per-slot timing lock-in, no privileged hardware
writes. E124 loads all three result files and checks every cell.

```text
native public n=8   AUC 0.620  null95 0.690  NO_CROSSING
native public n=10  AUC 0.571  null95 0.675  NO_CROSSING
native hidden n=8   AUC 1.000  null95 0.676  HIDDEN_LIVE
native hidden n=10  AUC 1.000  null95 0.686  HIDDEN_LIVE

candidate search public n=8   AUC 0.566  null95 0.570  NO_CROSSING
candidate search public n=10  AUC 0.494  null95 0.573  NO_CROSSING
candidate search hidden      AUC 1.000  both n      HIDDEN_LIVE

microstep direction public n=8/10  AUC 0.505/0.518  null95 0.593/0.570  NOT_RESOLVED
microstep search public n=8/10     AUC 0.505/0.468  null95 0.559/0.586  NO_CROSSING
microstep search hidden           AUC 1.000  both n  HIDDEN_LIVE
fold magnitude exact 1.000 in every cell
```

Checks 28/28. Every public mode is at chance; every hidden pre-projection control is
1.000; every fold magnitude is exact; every cell is pinned.

## 2. What it means

The physical carrier is live: when the phase is bound to the hidden orientation before
the projection, the receiver sees it at AUC 1.000. When the carrier is driven by the
public even data, the receiver is at chance. This is the physical form of E119's
information-absence theorem. The orientation is not in the public data; no physical
carrier, on the Ryzen or the Phenom, can manufacture it.

The Phenom-specific replication is therefore not the missing piece. The public-data
question is already answered by the live local channel plus the E119 theorem. The only
way the physical channel orients is the hidden control, which binds `d` before the
projection, i.e., the smuggled lane that no public algorithm has.

## 3. The audit correction

```text
E121 audit row:              "chiral PDN native run: physical, unlaunched"
corrected:                   physical, LAUNCHED on the local Ryzen (144 s),
                             public NO_CROSSING, hidden 1.000
Phenom-specific replication: not the missing piece; the information is absent.
```

## 4. The wall

```text
1  the physical carrier is live (hidden 1.000, fold exact 1.000).
2  the public even data cannot orient it (all public modes at chance).
3  the Phenom replication cannot add the missing phase; it is E119, not hardware.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
