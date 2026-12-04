# E96 - the class-group 2-torsion / ambiguous-form scaling

**Prereg:** `goals/PREREG_E96_CLASS_GROUP.md`
**Code:** `experiments/E96_class_group.py`
**Run:** `experiments/E96_run.txt`
**Data:** `experiments/E96_class_group.json`

**Frame:** readout, OFF-FRAME. It measures the cheapest class-group route, the `b=0`
ambiguous forms of discriminant `-4N`; it is a wall measurement.

---

## 1. The object

```text
D = -4N.  A form [a,b,c] has b^2 - 4ac = D.
The ambiguous forms of order dividing 2 include the b=0 forms [a,0,N/a] for a | N.
The principal form is [1,0,N]; the nontrivial 2-torsion is [p,0,q].
Scanning a = 1..sqrt(N) for a | N is the 2-torsion search.
```

## 2. The run

```text
n=32 N=2703539651        p=57173     q=47287     form [47287,0,57173]     iters=47287     0.001s
n=40 N=558778960547      p=1013921   q=551107    form [551107,0,1013921]   iters=551107    0.013s
n=48 N=213828553477717   p=12964823  q=16492979  form [12964823,0,16492979] iters=12964823  0.303s
n=56 N=39020388123637733 p=159307649 q=244937317 form [159307649,0,244937317] iters=159307649 3.703s
```

```text
slope log2(iterations) vs n = 0.4964
at n=2048: 2^1024 iterations, 5.70e+291 years at 1e9 iterations/s
```

Checks 6/6: the scan finds the smaller factor; `[p,0,q]` has discriminant `-4N` and is
an involution; the iteration count is `min(p,q)`; the slope is 0.4964; the 2048-bit scan
is `2^1024`; the growth is exponential.

## 3. What it establishes

```text
1  the b=0 2-torsion element is [p,0,q]; finding it is the ambiguous-form search.
2  the search takes min(p,q) ~ 2^(n/2) iterations: O(sqrt N), slope 0.5.
3  the full class group (all reduced forms) has h ~ sqrt(N) L(1,chi) elements, at
   least as expensive as the 2-torsion search.
4  at n=2048 the scan is 2^1024 iterations, ~5.7e291 years at 1e9 iterations/s.
```

The class group and its 2-torsion do factor `N`, but only in `O(sqrt N)` time. No
poly(log N). No break.
