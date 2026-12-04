# Addendum III — The Gauss Sum and the Missing Quadrature

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-28
- **Status:** fifth pass; two follow-up questions from the review of
  `REPORT_DIRECT_BOUNDARY.md`
- **Claim ceiling:** measured identities and symmetries only. No `P = BQP`, no
  `P = NP`.

## 1. The sub-Nyquist question

> The autocorrelation at lag `tau` is `sum_k c_k c_{k+tau}`, and for the modular
> exponentiation sequence this is a sum over a subgroup. Is there a Ramanujan-
> or Gauss-sum identity that gives `C(r_p)` from `poly(log N)` public data
> without enumerating the sequence?

Yes — there is an exact identity. It does **not** give a period finder, for a
reason that is precise and checkable.

### 1.1 The identity

Let `g_k = exp(2*pi*i * x_k / N)` with `x_k = a^k mod N`, and let `H = <a>` in
`(Z/NZ)^*` have order `r`. Then

```text
C(tau) = (1/r) * sum_{x in H} exp(2*pi*i * x*(1 - a^tau)/N)     (M = r)
```

If `tau` is a multiple of `r_p`, then `1 - a^tau = p*d`, and the phase becomes
`x*d/q`. Grouping `x` by `y = x mod q` gives

```text
C(r_p) = (1/r_q) * sum_{y in H_q} exp(2*pi*i * y*d/q)
```

where `H_q = <a mod q>` has order `r_q` and `d = (a^r_p - 1)/p`. This is a
**Gauss sum over the multiplicative subgroup `H_q`**.

Numerical check (full period, `N = 618,533 = 607 * 1,019`, `a = 2`):

```text
r_p = 303, r_q = 1018, r = 308,454
C(r_p) direct  = -0.000982318271
Gauss sum      = -0.000982318271
|difference|   = 7.51e-14
```

So the identity is real to machine precision.

### 1.2 The Ramanujan special case is circular

If `a` is a primitive root mod `q`, then `H_q = (Z/qZ)^*` and the sum is the
classical Ramanujan sum:

```text
C(r_p) = c_q(d)/r_q,   c_q(d) = -1  for prime q and q does not divide d.
```

Verified for `q = 101, 211, 307`: the subgroup sum matches `c_q(d)/r_q` to
`1e-12`. But `d = (a^r_p - 1)/p` requires `r_p`, so the closed form is a
**verification identity**: it tells you what `C(r_p)` is *given the period you
are trying to find*. It is not a search algorithm.

The closed form is also the worst case for detection: `|C(r_p)| = 1/(q-1)`,
which is far below the `1/sqrt(M)` noise floor once `q` is large. The "easy"
algebraic case is the hardest to see.

### 1.3 The general case is a Gauss period

If `r_q < q - 1`, the sum is a Gauss period of index `m = (q-1)/r_q`. The
character expansion is

```text
C(r_p) = (1/m) * sum_{l=0}^{m-1} tau(chi_{l*r_q}, d)
```

where `tau(chi, d)` is a Dirichlet Gauss sum. Each term is `poly(log N)`, but
there are `m` of them, and `m` can be `~sqrt(N)`. No sublinear identity is
known. So the obstruction is the Gauss-period evaluation (or the search over
`tau`), not the absence of an identity.

### 1.4 The magnitude explains the measured hit rate

The exact Gauss sum is the signal; the `M`-sample autocorrelation adds noise
`~1/sqrt(M)`. Computing both sub-period sums and taking the stronger one:

```text
bits        r_p       r_q     |G_p|     |G_q|     noise      SNR   hit?
  22        288     1,570   0.00064   0.08888   0.00619     14.4   True
  26      1,732     5,700   0.00018   0.01034   0.00312      3.3   False
  30        738    24,978   0.00004   0.03017   0.00155     19.5   True
  34    100,108    94,572   0.00001   0.00001   0.00078      0.0   False
  38    298,426    22,748   0.00888   0.00000   0.00039     22.8   True
  42  1,193,706    57,904   0.00434   0.00000   0.00019     22.3   True
```

The hit is exactly where `max(|G_p|, |G_q|)` clears the noise. The misses are
near-total Gauss-sum cancellation (`34` bits: both sums `~1e-5`), not a
sampling fluke. The `~50%` hit rate is the tail of the Gauss-sum magnitude
distribution, not a coin flip. That is the "gcd-luck boundary" given a
number-theoretic name.

### 1.5 What this does and does not settle

- **It settles the identity:** `C(r_p)` is a subgroup Gauss sum, exactly.
- **It does not settle the search:** the identity requires `tau` (or `d`), and
  finding `tau` is the period-finding problem. The classical query complexity
  of the abelian HSP is `Omega(sqrt(N))`, and no algebraic shortcut is known.
- **It is not a new hardness theorem:** the barrier is the known Gauss-period /
  abelian-HSP barrier. The contribution here is the exact reduction and the
  measured SNR law, not a lower bound.

So the honest answer is neither "yes, classical period finder" nor "no, known
hardness theorem." It is: **the identity exists, and it is a verification
identity; the search remains the `Omega(sqrt(N))` problem.**

## 2. The even-projection question

> The orientation bit (`d` vs `N-d`) is lost in the public even projection. Is
> there a way to recover it from a different public observable — e.g., the
> imaginary quadrature of a judiciously chosen correlation function?

There is a symmetry no-go, and it is stronger than the spectral argument.

### 2.1 The no-go

The public data is `c_m = cos(2*pi*m*d/N)`. It is invariant under
`m -> -m`, and the data for `N-d` is identical:

```text
N=101, d=17 vs N-d=84: max |c(d) - c(N-d)| = 7.26e-14
```

Every deterministic function of `c` is therefore identical for `d` and `N-d`:

```text
autocorrelation   max diff = 2.49e-13
dft magnitude     max diff = 3.13e-13
third-order corr  max diff = 3.10e-13
generic poly map  max diff = 1.04e-13
```

This is not "the spectrum is insufficient." It is "no function of the public
data is sufficient," because the public data is exactly symmetric.

### 2.2 Why the "judicious correlation" does not rescue it

The orientation lives in the relative sign of the two quadratures: the complex
signal `z_m = exp(2*pi*i*m*d/N)` has real part `c_m` and imaginary part
`sin(2*pi*m*d/N)`; for `N-d`, the imaginary part flips sign and the real part is
unchanged. But the public data contains only the real part.

Correlating the real data with an odd reference does not help:

```text
cross-corr with sin(2*pi*m*d/N):  +0.000000 vs -0.000000   (zero: orthogonal)
cross-corr with sin(2*pi*m/N):    +2.25e-14 vs -2.09e-13   (both ~0 for d != 1)
```

At the true frequency the cosine and sine are orthogonal, so the correlation is
zero even when you already know `d`. At a different frequency it is noise. The
missing information is the imaginary quadrature itself, not a correlation of
the real one.

### 2.3 What would break the symmetry

An **independent public odd observable**: a phase reference, a boundary
condition, a non-Hermitian coupling, or a second measurement that is not
invariant under `m -> -m`. The Shrikhande/rook analogy is right that the
spectrum is only one boundary observable, but the orientation is not a boundary
observable in the even data at all; it is the absent quadrature. The `50.6`
setup does not provide an odd observable, which is why `TERMINUS.md` measures
the construct side closed. Whether a physical odd observable exists is the open
experiment, not a mathematical question.

## 3. Claim ledger

| Claim | Status | Evidence |
|---|---|---|
| `C(r_p)` is a subgroup Gauss sum | **Yes**, exact | `7.5e-14` at `N=618,533` |
| It reduces to a Ramanujan sum when `r_q = q-1` | **Yes** | `q=101,211,307` to `1e-12` |
| That gives a `poly(log N)` period finder | **No** | `d` requires `r_p`; circular |
| The general case is a Gauss period of index `m` | **Yes** | character expansion, `m=(q-1)/r_q` |
| No sublinear evaluation is known | **Yes**, but not a proven lower bound | Gauss-period barrier |
| The hit rate is set by `max(|G_p|,|G_q|)` vs noise | **Yes** | 6/6 instances match |
| Any function of the even public data recovers `d` | **No** | symmetry no-go, `~1e-13` |
| A correlation with an odd reference recovers `d` | **No** | same-frequency correlation is zero |
| An independent public odd observable would recover `d` | **Conditional** | not present in 50.6 |

## 4. Reproduction

```text
python3 gauss_snr.py            # identity, Ramanujan case, single-lag SNR
python3 gauss_both.py           # both sub-periods, hit/miss vs SNR
python3 even_projection_test.py # symmetry no-go and odd-reference test
```

NumPy only. Results in `gauss_snr_results.json`, `gauss_both_results.json`,
and `even_projection_results.json`.
