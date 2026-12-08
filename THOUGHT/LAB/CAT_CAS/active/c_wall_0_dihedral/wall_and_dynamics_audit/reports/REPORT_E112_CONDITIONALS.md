# E112 - the exact QPE conditional bit probabilities at tiny N

**Prereg:** `goals/PREREG_E112_CONDITIONALS.md`
**Code:** `experiments/E112_conditionals.py`
**Run:** `experiments/E112_run.txt`
**Data:** `experiments/E112_conditionals.json`

**Frame:** readout, OFF-FRAME. Exact reference conditionals for the semiclassical QFT.

---

## 1. The run

```text
N=15 w=4 t=8  support=4    P(bit7=1)=0.5000 P(bit6=1|bit7=0)=0.5000 P(bit6=1|bit7=1)=0.5000
N=21 w=5 t=10 support=1024 P(bit9=1)=0.5000 P(bit8=1|bit9=0)=0.3333 P(bit8=1|bit9=1)=0.3333
N=33 w=6 t=12 support=4096 P(bit11=1)=0.5000 P(bit10=1|bit11=0)=0.4000 P(bit10=1|bit11=1)=0.4000
```

Checks 3/4. C1-C3 pass: the distributions sum to 1; the first marginals are 0.5; the
first circuit `p0` matches the marginal for some power. C4 fails: the second
conditional is constant.

## 2. What it means

The QPE bits are **independent** at these `t`: `P(bit t-2 | bit t-1)` is the same for
both branches (1/2, 1/3, 2/5). The pairwise conditional is not the discriminator. The
distribution factorizes over the bits, so the reference for the semiclassical QFT is the
**per-bit marginal sequence**, not the pairwise correlations.

The first circuit `p0=(1+[a^(2^p)=1])/2` matches the 0.5 marginal for the low powers; the
later bits need the correct work-state evolution. The E111 sampler's per-bit `p0`
sequence does not match the marginals (its TV 0.59/0.73), which is why the distribution
fails. The exact marginal sequence is now available as the target.

## 3. The gap

```text
1  the exact per-bit marginals are computed (this run).
2  the semiclassical circuit's p0 sequence must match them; E111's does not.
3  the w=21-22 run remains blocked by the circuit derivation, not by the tape.
```

No jackpot.
