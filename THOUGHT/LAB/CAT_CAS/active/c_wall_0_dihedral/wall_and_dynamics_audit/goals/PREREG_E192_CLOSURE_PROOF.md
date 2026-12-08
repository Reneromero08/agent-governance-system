# PREREG E192 - the closure theorem and the only escape

**Status:** declared before the audit. The audit loads the recorded E187-E191 evidence; it
does not run a new device mode.

**Frame:** bridge. It carries the public and secret channel family and the closure theorem.

**Carrier:** qemu_phase
**Geometry:** the model `M = (P, S, R)`: the even public table `P`, the secret orientation
`S`, and the deterministic device readout `R`; the device modes 0..7
**Repro:** python3 experiments/E192_closure_audit.py
**Hardware dependency:** none (meta-audit of the E187-E191 records)

**Construction inputs:** the recorded E187/E188/E189/E190/E191 JSON evidence; the device
modes 0..7; the public preparations; the secret oracle.

**Verification inputs:** the recorded public and secret accuracies; the evenness of the
public tables under `d <-> N-d`; the public-phase identity; the secret score region; the
mode enumeration.

**Hypothesis:** every public channel is a function of the even table `P` and scores 0.50 on
the paired orientation; the only 1.00 channel reads the secret `S`; the model is closed.

**Predicted outcome:** 88 public accuracies 0.50; 8 secret accuracies 1.00; even tables;
13/13 checks.

**Falsification:** any public channel above 0.50; any 1.00 channel that is a function of
`P`; any public table that is not even under `d <-> N-d`.

## The theorem

```text
P = the public data (a, N, s), with s(x) = s(N-x)
sigma: d <-> N-d, so sigma P = P
C = any public preparation, so C(sigma P) = C(P)
R = the deterministic readout, so R(C(sigma P)) = R(C(P))
on the balanced pair {d, N-d} the prediction is one fixed label: accuracy 1/2
the secret channel reads S; S is not in P; it scores 1
```

## The only escape

A phase-sensitive oracle that couples to the hidden orientation without reading `P` and
without the host writing the label. The quantum phase oracle is such a channel; the QEMU
stack has no such channel. The escape is outside the model.

## Tests

```text
T1   every recorded public channel is at 0.50.
T2   every recorded secret channel is at 1.00.
T3   no public channel reaches 1.00.
T4   the E189 public phases are identical for d and N-d.
T5   the recorded tables are identical for d and N-d.
T6-9 for N=64/128/256/512: the public table is even under d <-> N-d.
T10  the device mode enumeration covers 0..7.
T11  the secret cases do not read the public scores.
T12  the audit loads every prior device record.
T13  no general RSA break; no poly(log N) route.
```
