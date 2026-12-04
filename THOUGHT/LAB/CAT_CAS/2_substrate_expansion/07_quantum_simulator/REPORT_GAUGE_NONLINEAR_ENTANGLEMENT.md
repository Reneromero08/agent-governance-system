# The Bundle Is Trivial: Wilson, Kerr, and Entanglement

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** eighth pass; tests the fiber-bundle reading of the orientation
  with a Wilson loop, a nonlinear interferometer, and the entanglement spectrum
- **Claim ceiling:** measured holonomies, nonlinear outputs, and entanglement
  spectra. No claim that these are the only possible readouts; no `P = BQP`,
  no `P = NP`.

## 0. What was asked

The previous pass found that the chiral area of the two cycles is
`+0.96825` and `-0.96825`, and the total cancels. The proposed next step was
to treat the public data as the base manifold and the orientation as the
fiber, then look for a connection:

- **G. Wilson loop / holonomy.** Does a loop enclosing both cycles retain a
  non-trivial phase that distinguishes `d` from `N-d`?
- **H. Nonlinear self-interference.** Can a Kerr medium break the even
  symmetry that linear readouts preserve?
- **I. Holographic entanglement entropy.** Does the entanglement Hamiltonian
  have a zero mode that acts as the odd reference?

Short answer: the bundle is trivial. The gauge-invariant trace and determinant
of the holonomy are even; the Kerr output is even; the entanglement spectrum
and zero-subspace projector are even. The odd part is always the section, not
the connection.

## 1. Experiment G: the Wilson loop

### G1. The construction

The base graph is `x -> a*x mod N`. The public connection is built from the
real weights `c_x = cos(2*pi*x*d/N)`. A real unit vector has Berry connection
`0` or `pi`, so the public Wilson loop is the product of the signs of `c_x`
around the cycle. The complex lift `z_x = exp(2*pi*i*x*d/N)` has Berry
connection `arg(z_x^* z_y)`; its Wilson loop is `exp(i * signed_area)`.

### G2. The loops

`N=15`, `a=2`, `d=1`:

```text
cycle              W_public   W_complex          area
[7, 14, 13, 11]     1.0000    0.5667 - 0.8239i   -0.96825
[1, 2, 4, 8]        1.0000    0.5667 + 0.8239i   +0.96825
fiber trace         1.133491
fiber determinant   1.000000
fiber difference    -1.647786i
```

`N=15`, `d=14`:

```text
fiber trace         1.133491
fiber determinant   1.000000
fiber difference    +1.647786i
```

`N=21`, `a=2`, `d=1`:

```text
cycles [3,6,12], [9,18,15], areas +0.66144 and -0.66144
fiber trace         1.578220
fiber determinant   1.000000
fiber difference    +1.228504i
```

`N=21`, `d=20`: same trace and determinant, difference `-1.228504i`.

The combined loop that traverses both cycles in the forward orientation is

```text
W1 * W2 = 1.000000 + 0.000000i   for all four cases
```

### G verdict

| Claim | Status | Evidence |
|---|---|---|
| The public connection is flat | **Yes** | `W_public = 1` on both cycles |
| The combined loop has non-trivial holonomy | **No** | `W1*W2 = 1` |
| The fiber trace distinguishes `d` | **No** | `1.133491` / `1.578220` for both |
| The fiber determinant distinguishes `d` | **No** | `1.000000` for both |
| The fiber difference distinguishes `d` | **Yes**, but needs a label | `+/-1.647786i` |
| The Wilson loop supplies the section | **No** | the difference is the section |

The trace and determinant are the gauge-invariant quantities, and they are
even. The difference flips sign, but it requires labeling which cycle is
`C1`. That labeling is the section. The Wilson loop does not supply it; it
presupposes it.

## 2. Experiment H: nonlinear self-interference

### H1. Kerr MZI

The Kerr phase is `chi * |E|^2`, which is even under `s -> -s`. The output
`I_k = |E_k|^2 (1 + cos(phi0 + chi*|E_k|^2))`:

```text
N=15: public real max|I(d)-I(N-d)| = 2.2e-16
      complex lift max|I(d)-I(N-d)| = 3.3e-16
N=21: public real max|I(d)-I(N-d)| = 3.4e-15
      complex lift max|I(d)-I(N-d)| = 3.3e-16
```

The Kerr output is identical for `d` and `N-d` to machine precision.

### H2. `chi^(2)` MZI

The `chi^(2)` phase is `chi * Re(e^{-i*phi_p} E)`. With pump phase `phi_p`:

```text
phi_p      N=15 public   N=15 complex   N=21 public   N=21 complex
0.0000       2.2e-16        4.4e-16        4.6e-15        5.8e-15
0.7854       2.2e-16        1.391843       6.8e-15        1.212154
1.5708       4.4e-16        0.586798       8.2e-15        0.591000
```

At `phi_p = 0` the medium reads the real quadrature `c`, which is even. At
`phi_p = pi/2` it reads the imaginary quadrature `s`, and the complex lift
distinguishes `d` from `N-d`; the public real field still does not. The pump
phase is the external reference.

### H3. Nonlinear autocorrelation

`C2(tau) = sum |E_k|^2 |E_{k+tau}|^2` is even. Measured differences:

```text
N=15: ~4e-16 for all tau
N=21: ~1e-15 for all tau
```

### H4. Phase-sensitive cross-correlation

`Ccross(tau) = sum E_k E_{k+tau}^* |E_k|^2`:

```text
N=15: Re diff ~1e-15, Im diff -3.873, 0, +3.873
N=21: Re diff ~1e-14, Im diff -2.646, -5.292, 0, +5.292, +2.646
```

The real part is even; the imaginary part is odd. The odd part is the missing
quadrature, and measuring it requires a phase reference.

### H verdict

| Claim | Status | Evidence |
|---|---|---|
| Kerr breaks the even symmetry | **No** | output identical to `1e-15` |
| Nonlinear autocorrelation breaks it | **No** | `C2` identical to `1e-15` |
| `chi^(2)` with `phi_p=0` breaks it | **No** | reads the even `c` quadrature |
| `chi^(2)` with `phi_p=pi/2` breaks it | **Yes**, but pump is the reference | complex lift differs |
| The phase-sensitive cross-correlation has an odd part | **Yes**, but needs a reference | imaginary part flips |

Nonlinearity does not create the odd quadrature. It can mix the quadratures
that are already present. `chi^(3)` is even; `chi^(2)` is odd only when a
coherent pump fixes the phase, and the pump is the reference.

## 3. Experiment I: entanglement entropy

### I1. The model

A Gaussian fermionic state on the functional graph with covariance

```text
C = (1/2)(I + X),   X = (P + P^dagger)/2,
```

where `P` is the (possibly weighted) permutation matrix. The entanglement
entropy of a region `A` is

```text
S(A) = - sum_k [ lambda_k log lambda_k + (1-lambda_k) log(1-lambda_k) ]
```

over the eigenvalues of `C_A`. The entanglement Hamiltonian is
`H_A = log((1-C_A)/C_A)`; its zero mode is the mode at `lambda = 1/2`.

### I2. The spectra

`N=15`, region `A = [1,2,4,8]`:

```text
state       S(public)   S(complex)   closest(public)  closest(complex)
d           1.38629436  1.38629436   0.50000000       0.50000000
N-d         1.38629436  1.38629436   0.50000000       0.50000000
```

`N=21`, region `A = [1,2,4,8,16,11]`:

```text
state       S(public)   S(complex)   closest(public)  closest(complex)
d           2.24934058  2.24934058   0.25000000       0.75000000
N-d         2.24934058  2.24934058   0.25000000       0.75000000
```

The "closest" column is the eigenvalue nearest `1/2`; for `N=21` the
spectrum has a degenerate pair at `0.25` and `0.75`, so the choice is a tie.
The relevant comparison is `d` vs `N-d` within each state, not public vs
complex. The maximum eigenvalue differences are:

```text
N=15: public 0.0, complex 2.8e-16
N=21: public 0.0, complex 2.1e-15
```

The zero-mode subspace (or the closest degenerate pair at `lambda=0.75` for
`N=21`) is the same for the public state and conjugate for the complex lift:

```text
N=15: ||P(d)-P(N-d)|| public = 0.0,  ||P(N-d)-conj(P(d))|| complex = 3.3e-16
N=21: ||P(d)-P(N-d)|| public = 0.0,  ||P(N-d)-conj(P(d))|| complex = 3.6e-15
```

### I verdict

| Claim | Status | Evidence |
|---|---|---|
| The public entanglement spectrum distinguishes `d` | **No** | `max|lambda diff| = 0` |
| The complex lift's spectrum distinguishes `d` | **No** | `2.8e-16` / `2.1e-15` |
| A zero mode acts as the odd reference | **No** | zero subspace identical/conjugate |
| The Schmidt-vector phase carries the orientation | **Yes**, but it is a gauge choice | projector is even |

The entanglement Hamiltonian has no orientation-dependent zero mode. The
spectrum and the zero-subspace projector are even. The phase of the Schmidt
vectors is a gauge choice, which is the Wilson loop / Berry phase again.

## 4. The ledger

| Experiment | Observable | Cost | Breaks the no-go without `d`? |
|---|---|---|---|
| G. Wilson loop | fiber trace / determinant / difference | `O(N)` | **No**: trace and det even, diff needs a label |
| H. Nonlinear MZI | Kerr / `chi^(2)` output | `O(N)` | **No**: Kerr even, `chi^(2)` needs a pump phase |
| I. Entanglement | spectrum and zero-subspace projector | `O(N^3)` | **No**: spectrum even, phase is a gauge choice |

All three are real readouts:

- the Wilson loop has a genuine non-trivial phase on each cycle;
- the `chi^(2)` medium can read the odd quadrature when the pump phase is fixed;
- the entanglement Hamiltonian has a genuine zero-mode subspace.

None creates the odd reference. The Wilson loop's gauge-invariant trace is
even; the Kerr output is even; the entanglement spectrum is even. The odd part
is always the section.

## 5. The fiber-bundle synthesis

The public data is the base `B = (d, N-d)`. The orientation is the fiber
`F = Z2`. The Berry connection is the connection on the bundle. The Wilson
loop is the holonomy.

What the experiments show:

```text
holonomy around C1:        exp(+i*a)
holonomy around C2:        exp(-i*a)
holonomy around C1 + C2:   1
trace of the fiber:        2*cos(a)        even
determinant of the fiber:  1               even
difference of the fibers:  2i*sin(a)       odd, needs a section
```

The total holonomy is trivial. The trace and determinant are even. The
difference is the section. A section is a choice of which cycle is the base
point; the public data does not make that choice. This is the precise
fiber-bundle statement: the bundle is trivial, and the orientation is a choice
of trivialization.

The nonlinear and entanglement experiments are the same statement in different
languages:

- Kerr is a function of `|E|^2`, so it is a function of the base, not the
  fiber.
- `chi^(2)` reads a quadrature, so it needs a phase reference (a section).
- The entanglement spectrum is invariant under conjugation, so it is a
  function of the base; the Schmidt-vector phase is a section.

## 6. What would change the verdict

- **G:** a public connection with non-zero total holonomy around a loop that
  encloses both cycles. The public connection is flat (`0` or `pi`), so the
  total is `1`.
- **H:** a nonlinearity that is odd in the field without a pump phase.
  `chi^(2)` requires a broken inversion symmetry; the pump is the reference.
- **I:** an entanglement spectrum that differs for `d` and `N-d`. The spectrum
  is invariant under conjugation; only the Schmidt vectors' phases differ.

The three experiments do not close the question by fiat. They locate it
exactly: the public data is the base, the orientation is the fiber, and the
only missing object is a section. A section is an external reference. The
next experiment would have to produce a section from a public process, not
read one.

## 7. Reproduction

```text
python3 exp_g_wilson.py          # G: loops, trace, determinant, difference
python3 exp_h_kerr.py            # H: Kerr, chi^(2), autocorrelation, cross-corr
python3 exp_i_entanglement.py    # I: entropy, spectrum, zero subspace
```

NumPy only. Results in `exp_g_wilson_results.json`,
`exp_h_kerr_results.json`, and `exp_i_entanglement_results.json`.
