# Pre-registration: E36, the confirmatory join

- **Date:** 2026-12-01
- **Status:** committed BEFORE any E36 cell. Fresh seeds. E35 is not rescored.
- **Relation to E35:** E36 replaces exactly one validity gate, and states why the
  replacement is not a threshold change.

---

## 1. Why a second cell exists

E35's formal horn is `NO SIGNAL`, and it stands. One of its validity gates was
"Kuramoto order parameter >= 0.5". That gate reads `0.445` for the ring at
`delta = 0.6`, and `0.090` for the **null**, where:

```text
the analytic rate is delta/pi = 0.1910 and the measured rate is 0.1910 to 0.0000
the two estimators agree to 0.0000
```

A validity gate that rejects a case with known ground truth is mis-specified. It
measures within-group phase spread, which the mean relative phase does not require:
two groups can each be internally spread and still have a perfectly defined relative
mean. The correction therefore replaces the **wrong quantity**, not the threshold.

This is stated before E36 runs so that a later reader can check whether the correction
was earned. E35's numbers are not reused; E36 uses disjoint seeds.

## 2. Corrected validity gate, fixed now

```text
G1  estimator agreement        >= 95 per cent in every cell
G2  precision                  95 per cent CI half-width of the rate < 0.01 turns/unit
G3  null calibration           |rate_null - delta/pi| < 0.01 at every delta
G4  no unwrap slip             max |phase step| over the window < 1.0 rad
G5  cell A replicates          fm acceptance < 50 per cent AND null |z| < 0.05
```

G1 and G2 are the read's own precision and reproducibility. G3 is the analytic
calibration. G4 is the condition under which an unwrap is defined. G5 confirms the
discrete stand-in still has no carrier on fresh keys. The order parameter is dropped,
with the null as the reason.

## 3. Cells

```text
A  thrml 0.1.4 block Gibbs, N=80, beta=2, 600 samples, random init
   modes fm and null only (the two ends)
   24 chains, PRNGKey 2400..2423
B  Kuramoto on the same public couplings, K=0.5, dt=0.01, T=200, window [100,200]
   modes fm, defect, random20, rand2reg, null
   detune in {0.4, 0.6, 0.8, 1.0, 1.2}
   24 random initial phase vectors per cell, seed 2300 for every cell (paired design)
```

## 4. Decision rule, unchanged from E35 except for the validity gate

```text
INSTANCE   S_ring(0.6) > 0.02 AND S_rand2reg(0.6) > 0.02
           AND the difference > 0.05 with disjoint 95 per cent CIs
           AND S_ring > S_rand2reg at delta 0.8 and 1.0
CLOCK      every S within 0.02 of zero, or the difference within 0.02
NO SIGNAL  G1-G5 not all satisfied
```

`S` is the instance-induced suppression, `rate_null - rate_instance`, zero on the null
by construction.

## 5. Falsifier

If the corrected gate passes and the horn is not `INSTANCE`, the join fails on its own
terms and is recorded as such. If the gate passes and the horn is `INSTANCE`, the
ceiling written in E35 still applies unchanged: the winding is a function of the
public graph, so it is classically computable from that graph. `INSTANCE` authorises a
hardware design, not a claim, and caps at L5.

## 6. Not done

```text
no E35 number is rescored
no observable is changed
no threshold is moved except by replacing the quantity the gate measures
no answer is written, loaded, or seeded
```
