# E133 - the bounded-character smooth part vs p-1 vs ECM

**Prereg:** `goals/PREREG_E133_CHARACTER_VS_ECM.md`
**Code:** `experiments/E133_character_vs_ecm.py`
**Run:** `experiments/E133_run.txt`
**Data:** `experiments/E133_character_vs_ecm.json`

**Frame:** readout, OFF-FRAME. A record consolidation across the factor baselines.

---

## 1. The head-to-head

The bounded-character smooth part `s` is the lcm of the character orders `<= B` (a
divisor of `r`). If `s` covers `r_p` but not `r_q`, `gcd(a^s-1,N)` factors `N`: the
character route is the p-1 method with a restricted exponent. The p-1 baseline uses
`M = lcm(1..B)`, a multiple of `s`. The ECM is the curve generalization.

```text
N=1003  p=17 q=59   r=232  s=8  table=928   char=17  p1=17  ecm=17  null=0.70 base=0.69
N=901   p=17 q=53   r=104  s=8  table=832   char=17  p1=17  ecm=17  null=0.55 base=0.70
N=1717  p=17 q=101  r=200  s=40 table=1600  char=17  p1=17  ecm=17  null=0.60 base=0.63
N=10403 p=101 q=103 r=5100 s=60 table=10200 char=None p1=None ecm=103 null=0.00 base=0.00
```

Checks 6/6:

```text
PASS C1 the character smooth part s divides r
PASS C2 the p-1 baseline finds a factor where the character does (and more)
PASS C3 the ECM finds a factor in every case
PASS C4 the character table is O(N) (size phi(N))
PASS C5 the shuffled/random-element null is at the base rate
PASS C6 the exact pow holds
```

## 2. What it means

The character smooth part is a **divisor of `r`** and a **sub-exponent of p-1**. It
factors `N` only when the smooth part covers `r_p` (the full order modulo a factor); that
is exactly the p-1 success condition. The p-1 method with `M = lcm(1..B)` is a multiple of
`s` and succeeds on the same cases. The ECM finds a factor on all cases, including
`(101,103)` where both the character and p-1 fail.

The character table is `O(N)` (`phi(N)` entries). The character route is not a new factor
algorithm: it reduces to p-1, with a table overhead. The p-1/ECM are the direct baselines.

The null at 0.55-0.70 is the base rate of the smooth 2-part in these small groups, not a
signal; the character smooth part of `a` is not a discriminative estimator.

## 3. The barrier and the new line

The character smooth part `<=` p-1. The p-1 method is subexponential in the factor size
(the smoothness of `p-1`), and the ECM is subexponential with a better constant. The
character route cannot beat the class of methods it reduces to.

The next line is the direct factor baseline: ECM/class group/NFS (E48/E95/E96/E97).
ECM is subexponential; the class group is `O(sqrt N)` (E97 slope 0.5005); GNFS-2048 is
`2^117`. The character route is closed as a factor path.

## 4. The wall

```text
1  the character smooth part is a divisor of r and a sub-exponent of p-1.
2  it factors only when it covers r_p; that is the p-1 condition.
3  the character table is O(N); the p-1/ECM are cheaper.
4  the ECM finds a factor on all cases; the character route does not.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
