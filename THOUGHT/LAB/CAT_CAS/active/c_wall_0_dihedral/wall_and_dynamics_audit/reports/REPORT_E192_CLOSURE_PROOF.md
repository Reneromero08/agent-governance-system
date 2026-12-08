# E192 - the closure theorem and the only escape

**Prereg:** `goals/PREREG_E192_CLOSURE_PROOF.md`
**Code:** `experiments/E192_closure_audit.py`
**Run:** `experiments/E192_run.txt`
**Data:** `experiments/E192_closure_audit.json`

**Frame:** bridge. It carries the public and secret channel family and the closure theorem.

---

## 1. The model

```text
M = (P, S, R)
P = the public data (a, N, s), with s(x) = s(N-x)
S = the secret orientation (d or N-d)
R = the deterministic qemu_phase_tape readout
```

The device modes are 0 scan, 1 relax, 2 gibbs, 3 factored, 4 sparse, 5 factor, 6 winding,
and 7 secret. Modes 0-6 read the public table or a public preparation; mode 7 reads the
secret register.

## 2. The theorem

```text
Every public preparation C is a function of P, and sigma: d <-> N-d leaves P invariant.
So C(sigma P) = C(P), and the deterministic readout R(C(sigma P)) = R(C(P)).
On the balanced pair {d, N-d} the prediction is one fixed label: accuracy 1/2.
The secret channel reads S, which is not in P; it scores 1.
```

## 3. The channel enumeration

```text
mode  channel    input    accuracy   evidence
0     scan       public   0.50       E191 forward/backward
1     relax      public   0.50       E183 + E189 proof
2     gibbs      public   0.50       E184/E185 + E189 proof
3     factored   public   0.50       E186 + E189 proof
4     sparse     public   0.50       E186 + E189 proof
5     factor     public   0.50       E187
6     winding    public   0.50       E188/E189
7     secret     secret   1.00       E190/E191

public accuracies   88 recorded, range [0.50, 0.50]
secret accuracies    8 recorded, range [1.00, 1.00]
```

The public preparations include the scan, the relax/Gibbs sample, the rank-1 factor, the
sparse edge list, the explicit factor, the winding, the even phase, the sign phase, the
algebraic map, the algebraic ramp, the order ramp, and the random null. Every one is at
0.50. The only 1.00 is the secret oracle.

## 4. The audit

```text
PASS  13/13
```

The checks cover the 88 public accuracies, the 8 secret accuracies, the no-public-1.00
gate, the public-phase identity, the table identity, the evenness at N=64/128/256/512, the
mode enumeration, the zero score region for the secret cases, the record load, and the
no-jackpot clause.

## 5. The only escape

A phase-sensitive oracle that couples to the hidden orientation without reading `P` and
without the host writing the label. The quantum phase oracle is such a channel; the QEMU
stack has no such channel. The escape is outside the model.

## 6. The closure

The public-table/QEMU-secret model is closed. Every public channel is at 0.50; the only
1.00 channel reads the secret; the secret is the hidden order. No further QEMU device mode
can advance the line.

Verdict: `PUBLIC_TABLE_QEMU_MODEL_CLOSED_ONLY_NONPUBLIC_ORACLE_ESCAPES`.

No general RSA break. No `poly(log N)` route. No jackpot.

## Next step

```text
carrier: qemu_phase
geometry: the model M is exhausted; the only escape is a non-public phase oracle
tape-native loop: public -> pair -> no sign (closed); secret -> ramp (1.00)
repro: python3 experiments/E192_closure_audit.py
hardware dependency: none (meta-audit); the escape requires a physical oracle not in QEMU
```

The next move is outside the QEMU stack: either a physical phase-sensitive oracle, which
the lab does not have, or the record stays closed. Another public preparation or device
mode would repeat E190/E191.

No jackpot.
