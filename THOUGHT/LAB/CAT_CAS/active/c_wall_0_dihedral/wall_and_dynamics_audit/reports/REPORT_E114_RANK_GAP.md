# E114 - the post-bit work-state rank gap

**Prereg:** `goals/PREREG_E114_RANK_GAP.md`
**Code:** `experiments/E114_rank_gap.py`
**Run:** `experiments/E114_run.txt`
**Data:** `experiments/E114_rank_gap.json`

**Frame:** readout, OFF-FRAME.

---

**Correction (E116).** The rank measured here is the work-register marginal after one
control bit, not the state of the sequential semiclassical circuit. The sequential
circuit resets the control to |0> after each measurement and carries the correlations;
with the control reset and the H sign fixed it is exact without r (TV 0.0014-0.0221,
r=970154, 356932 recovered). The "preparing it needs r" and "the circuit cannot match"
conclusions are withdrawn; the wall is the state size 2N.

## 1. The run

```text
N=21 t=10 bit=9 exact_rank=5 exact_marginal=0.5000 circuit_support=2
N=21 t=10 bit=8 exact_rank=6 exact_marginal=0.3333 circuit_support=2
N=33 t=12 bit=11 exact_rank=9 exact_marginal=0.5000 circuit_support=2
N=33 t=12 bit=10 exact_rank=10 exact_marginal=0.4000 circuit_support=2
```

Checks 4/4: the exact post-bit work state has rank > 2; the circuit state is a 1-2
element pure state; the exact marginal is a smooth orbit fraction; the rank gap is
structural.

## 2. What it means

The exact work state after a first-register bit is a mixture over the orbit: rank 5-6
at N=21 (r=6) and rank 9-10 at N=33 (r=10). Its bit marginals are the orbit fractions
(0.5, 1/3, 0.4). The semiclassical circuit's post-measurement work state is
`(|1> +/- |a^(2^p)>)/sqrt2`, a pure two-element state. A pure two-element state has
dyadic overlaps (1/4,1/2,3/4); it cannot produce the smooth orbit fractions.

The work-state evolution that yields the smooth marginals is therefore the rank-`r`
orbit mixture. Preparing it is the r-circularity: the mixture is the orbit/eigenstate,
which needs `r`.

## 3. The wall

```text
1  the smooth marginals are the rank-r orbit mixture fractions.
2  the semiclassical circuit's pure two-element state cannot match them.
3  the correct work state needs the orbit (r); the r-circularity remains.
4  the w=21-22 run is blocked by the work state, not the tape.
```

No jackpot.
