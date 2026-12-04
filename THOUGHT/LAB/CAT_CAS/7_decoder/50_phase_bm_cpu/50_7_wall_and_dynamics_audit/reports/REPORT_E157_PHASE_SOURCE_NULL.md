# E157 - the blind control-size and phase-source sampling null

**Prereg:** `goals/PREREG_E157_PHASE_SOURCE_NULL.md`
**Code:** `experiments/E157_phase_source_null.py`
**Run:** `experiments/E157_run.txt`
**Data:** `experiments/E157_phase_source_null.json`

**Frame:** bridge. It carries the family `r=64/256/1024`, the control-size and
control-sample curves, and the random-base null.

---

## 1. Why this run exists

E156 prepared the exact orbit state for a small-order public base and recovered the
order, but it used the known `r` as the continued-fraction bound. That is a shortcut:
the recovery could scan multiples of a divisor up to `r` because `r` was supplied.

E157 removes the shortcut. The recovery uses `limit_denominator(M)` for a control
prefix of size `M`, or `limit_denominator(K)` for a control sample of size `K`. The
minimal-order reduction is applied after the first `pow(a,d,N)==1`. If the phase source
needs the full orbit, recovery must fail below `M~r` and below `K~r`, while the E156
full-orbit case `M=2r` still passes.

## 2. Control-size prefix

```text
r=64      M=16,32 FAIL; 64,128,256 PASS
r=256     M=16,32,64,128 FAIL; 256,512,1024 PASS
r=1024    M=16,32,64,128,256,512 FAIL; 1024,2048,4096 PASS
```

The E156 full-orbit case `M=2r` passes in all three cases: `128`, `512`, `2048`.
The threshold is exactly `M >= r`.

## 3. Phase-source control sample

The full control register is `M=2r`; a random sample of `K` control indices is kept.
The blind bound is `K`, not `M`, because `K` is the number of phase-source samples.

```text
r=64      K<64: 0/20;  K=64: 20/20;  K=128: 20/20
r=256     K<256: 0/20; K=256: 20/20; K=512: 20/20
r=1024    K<1024: 0/20; K=1024: 20/20; K=2048: 20/20
```

The threshold is exactly `K >= r`. Sampling only the work-register orbit values while
keeping the full control register was the prototype confound; it is not this test. The
sample is the phase-source control register.

## 4. Checks

```text
PASS  19/19
T1    N is 2048 bits and p, q are prime
T2    each base has exact order r
T3    control-size prefix fails for every M < r
T4    control-size prefix passes for every M >= r
T5    the E156 full-orbit M=2r passes
T6    control-sample fails for every K < r
T7    control-sample passes for every K >= r
T8    the blind recovery uses limit_denominator(M) or (K), not r
T9    the random-base null is 2038 bits; the required control/sample is ~2^2038
T10   the small-order state cap is at most 2^22 amplitudes
```

## 5. What it means

The phase source is not compressible below the order with the blind bound. The
control register or the control sample must be at least `r`:

```text
M < r      no recovery
M >= r     recovery
K < r      no recovery
K >= r     recovery
```

For the E156 small-order bases, `r <= 1024`, so the state is at most `2^22` amplitudes
and the full orbit passes. For a random base, the orbit is `lambda ~ 2^2038`, so the
required control/sample is exponential. The small-order factor is conditional; the
random-base null is the wall.

## 6. The wall

```text
1  the blind control-size threshold is M >= r.
2  the blind control-sample threshold is K >= r.
3  the E156 full-orbit M=2r passes without the known-r shortcut.
4  the random-base null is 2038 bits; the required control/sample is ~2^2038.
5  the small-order state cap is 2^22; no random-base compression.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit tape and the 2^20-cell capacity wall
tape-native loop: write the orbit, read the period, uncompute, SHA verify
repro: python3 experiments/E176_tape_capacity.py
hardware dependency: none
```
