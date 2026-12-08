# E127 - the full-v injective signature and the physical timing probe

**Prereg:** `goals/PREREG_E127_FULL_V_SIGNATURE.md`
**Code:** `experiments/E127_full_v_signature.py`, `/tmp/opencode/timing_probe.c`
**Run:** `experiments/E127_run.txt`
**Data:** `experiments/E127_full_v_signature.json`

**Frame:** readout, OFF-FRAME. Resolves the signature-size and timing questions.

---

## 1. The correction to E126

E126 concluded that "an injective signature needs `Omega(r)` values." That is the
**image size**, not the description. The full value

```text
signature(x) = v = a^x mod N
```

is injective on the orbit (the orbit elements are distinct) and is only `w` bits, which
is `poly(log N)`. The compressed rich hash had a collision wall because it was a hash;
the full value does not.

The full-v birthday collision, `L = 4 sqrt(r)` samples in `[0, 8r)`, exact collisions,
gcd of the distances, exact `pow`:

```text
N=47053  r=7770   w=16  L=353   unique 7770/7770   recovery 1.00  null 0.00
N=67591  r=2096   w=17  L=183   unique 2096/2096   recovery 1.00  null 0.00
N=136891 r=22692  w=18  L=603   unique 22692/22692 recovery 1.00  null 0.00
N=272483 r=67860  w=19  L=1042  unique 67860/67860 recovery 1.00  null 0.00
```

So the signature size is not the wall. The wall is the `O(sqrt r)` birthday sample
count, which for RSA is `2^1024`, the class-group/ECM scale, not `poly(log N)`.

## 2. The physical timing probe

A C `rdtsc` probe timed `K = 1e6` fixed-`v` multiplications `(v*a)%N` on this Ryzen,
for 128 orbit values, 8 repeats each:

```text
F varied 2.2-3.6 across runs (unstable); the between/within test is not the gate.
spread ~300,000-460,000 cycles over 1e6 multiplications
within-v SE ~40,000-47,000 cycles
clusters at 3 SE: 1 of 128 (stable)
pairs within 3 SE: 84-86% (stable)
```

The instruction timing carries no usable per-value signature: the means overlap almost
completely (1 cluster, 84-86% of pairs within the tolerance). The one-way `F` is not
stable across runs (2.2-3.6), so the overlap, not `F`, is the gate. An earlier 32-value
run gave `F=3.57`; it was a subset fluke. The duplicate-v means are not separated from the different-v means. The
physical timing cannot replace the full-v signature.

The physical timing route is therefore closed for the collision readout. The E124
power/rail channel is the only remaining physical proxy, and it is a compressed scalar
subject to the same collision wall.

## 3. The wall

```text
1  the full-v signature is injective and w bits (poly(log N)), not Omega(r).
2  the full-v collision recovers r at O(sqrt r), exact pow, null 0.00.
3  instruction timing is flat and non-injective; the physical timing cannot replace v.
4  the wall is the O(sqrt r) birthday sample count, not the signature size.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
