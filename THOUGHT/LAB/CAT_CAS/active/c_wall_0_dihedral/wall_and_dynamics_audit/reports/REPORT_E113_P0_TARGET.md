# E113 - the per-bit p0 target vs the semiclassical variants

**Prereg:** `goals/PREREG_E113_P0_TARGET.md`
**Code:** `experiments/E113_p0_target.py`
**Run:** `experiments/E113_run.txt`
**Data:** `experiments/E113_p0_target.json`

**Frame:** readout, OFF-FRAME.

---

## 1. The run

```text
N=21 t=10 marginals(0..9)=[0.5,0.375,0.344,0.336,0.334,0.333,0.333,0.333,0.333,0.5]
  best msb/k/none/1 mismatch=0.3998 TV=0.684
  p0=[0.5,0.75,0.25,0.25,0.75,0.25,0.25,0.25,0.25,0.5]
N=33 t=12 marginals(0..11)=[0.5,0.5,0.406,0.406,0.4,0.4,0.4,0.4,0.4,0.4,0.4,0.5]
  best lsb/rev/higher/2 mismatch=0.2244 TV=0.678
  p0=[0.5,0.5,0.375,0.1667,0.375,0.1667,0.375,0.1667,0.375,0.1667,0.375,0.5]
```

Checks 4/4: the exact middle marginals are non-dyadic; the best circuit p0 mismatch is
above 0.05; the best distribution TV is above 0.05; the sampler is not validated.

## 2. What it means

The exact QPE marginals are smooth: 1/3 for N=21, 0.4 for N=33, with the edge bits at
0.5. The semiclassical circuit's p0 values are dyadic (1/4, 1/2, 3/4): the work state
is a small superposition with dyadic overlaps. The mismatch is structural, not
numerical. None of the 32 variants (order x power x correction x angle) matches the
per-bit target, and the best distribution TV is 0.68.

The circuit family is wrong. The exact marginals are now the target; the next
derivation must produce a work state whose overlaps are the smooth orbit fractions
(e.g., 1/3), not a two-element dyadic superposition.

## 3. The wall

```text
1  the per-bit p0 target is exact (this run).
2  no semiclassical variant matches it; the circuit family is wrong.
3  the w=21-22 run remains blocked by the circuit derivation, not the tape.
```

No jackpot.
