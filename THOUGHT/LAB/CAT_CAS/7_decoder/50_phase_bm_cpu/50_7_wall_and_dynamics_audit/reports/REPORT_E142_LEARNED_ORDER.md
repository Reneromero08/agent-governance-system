# E142 - the learned order-finder

**Prereg:** `goals/PREREG_E142_LEARNED_ORDER.md`
**Code:** `experiments/E142_learned_order.py`
**Run:** `experiments/E142_run.txt`
**Data:** `experiments/E142_learned_order.json`

**Frame:** bridge. CONSTRUCTION INPUTS: the public bits of `(N, a)`, the split by `N`,
the labels `r = ord_N(a)`, and the 2-layer MLP. VERIFICATION INPUTS: the held-out `N`,
the predicted `r`, `pow(a,r,N) == 1`, the minimality, the exact match, and the
shuffled-label null.

---

## 1. The candidate

This is outside the smooth-part, fold, black-box, and constraint-solving families: a
learning/statistical family. A small MLP is trained on the public bits of `(N, a)` to
predict the order `r = ord_N(a)`, and tested on **held-out `N`** (no modulus appears in
both sides).

```text
1035 examples; 276 semiprimes N = p*q, p,q in [3,97]; a in {2,3,5,7}
w = 14 bits; input = bits(N) + bits(a); output = bits(r)
model = 17-256-14 MLP, ReLU, sigmoid, 2500 epochs, Adam
split = by N: 220 train N (820 ex), 56 test N (215 ex)
labels exact: 1035/1035 (pow and minimality)
```

## 2. The measurement

```text
true model  train_exact=1.000  train_bit=1.000  test_exact=0.000
            test_bit=0.696     pow=0.014        min=0.000
null model  train_exact=1.000  train_bit=1.000  test_exact=0.000
            test_bit=0.674     pow=0.023        min=0.000
```

Checks 6/6:

```text
PASS C1 the labels are exact (pow and minimality)
PASS C2 the shuffled-label model fits its training bits (capacity check)
PASS C3 the true-label held-out exact match is low (<= 0.05)
PASS C4 the true-label held-out minimality/pow rate is low (<= 0.05)
PASS C5 the shuffled-label null held-out exact match is low (<= 0.05)
PASS C6 the true model does not beat the null by more than 0.05
```

The first run mislabeled the test exact as `train_exact`; the corrected run reports the
true training exact (`1.000`). The result is unchanged: memorization, no generalization.

## 3. What it means

The model has the capacity to memorize 820 examples perfectly (train exact `1.000`), and
it memorizes the shuffled labels just as well. But on unseen `N` the exact match is
`0.000`, the minimality rate is `0.000`, and the bit accuracy (`0.696`) is not better
than the null (`0.674`). The model learns nothing that transfers to a new modulus.

The order is a non-smooth function of the bits of `N`; a `poly(log N)`-parameter model
trained on small moduli does not learn it. The learned family is a **memorization
barrier**, not a `poly(log N)` route.

## 4. The wall

```text
1  the labels are exact on all 1035 examples.
2  the MLP memorizes the training moduli (train exact 1.000).
3  the held-out exact match is 0.000; the null is 0.000.
4  the bit accuracy does not beat the null (0.696 vs 0.674).
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
