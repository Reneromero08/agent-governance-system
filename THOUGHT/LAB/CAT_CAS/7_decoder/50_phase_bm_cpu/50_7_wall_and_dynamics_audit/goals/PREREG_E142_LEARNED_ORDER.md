# PREREG E142 - the learned order-finder

**Status:** declared before the formal E142 run.

**Frame:** bridge. The model carries a family of candidate maps from the public bits of
`(N, a)` to the order `r`; the run asks whether the family contains the true order on
held-out `N`.

**Hypothesis:** a small 2-layer MLP trained on `(N, a) -> r` for toy semiprimes might
learn a general map and recover `r` on unseen `N`. This is outside the smooth-part,
fold, black-box, and constraint-solving families: it is a learning/statistical family.

**Predicted barrier:** the model can fit or memorize the training `N`, but the order is
a non-smooth function of the bits of `N`. The held-out exact match is near zero, the
shuffled-label null is also near zero, and the model does not know the order. The
learning family is a barrier, not a poly(log N) route.

## The object

```text
N = p*q, p,q primes in [3, 97], a in {2,3,5,7} with gcd(a,N)=1
w = 14 bits
r = lcm(ord_p(a), ord_q(a)) = ord_N(a)
input = LSB-first bits of N (14) and a (3)
model = 2-layer MLP, 256 hidden, ReLU, 14 sigmoid outputs
split = by N: 80% train N, 20% held-out N (no N leakage)
loss = binary cross-entropy per output bit
```

## Tests

```text
T1  the labels are exact: pow(a, r, N) == 1 and the minimality holds.
T2  the model has capacity: the shuffled-label model fits its training labels.
T3  the true-label held-out exact match is low (<= 0.05).
T4  the true-label held-out minimality/pow rate is low (<= 0.05).
T5  the shuffled-label null held-out exact match is low (<= 0.05).
T6  the true model does not beat the null by more than 0.05 on held-out exact match.
```
