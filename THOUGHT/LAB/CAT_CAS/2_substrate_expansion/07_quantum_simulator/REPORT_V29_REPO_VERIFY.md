# V29: What the Repo Already Knew

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** thirtieth pass; reading the lab's own ledgers and re-measuring
  two of their results
- **Claim ceiling:** independent re-measurement of two repo results on 32
  instances. Nothing here is a new algorithm; two prior numbers are corrected.

## 0. What was read

```text
THOUGHT/LAB/CAT_CAS/README.md
THOUGHT/LAB/CAT_CAS/MASTER_REPORT.md
7_decoder/49_the_decoder/49_14_reversible_substrate/49_14_substrate.py
7_decoder/49_the_decoder/49_14_reversible_substrate/substrate_result.json
THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator/REPORT_QEMU_SCALING.md
```

Per the README, the canonical verification ledger is
`docs/REPORTS/VIOLATIONS/ROADMAP_3.md`, and most tracks are recorded as
`REPORTED / BASELINE` rather than `AUDIT-VERIFIED`. The numbers below are
re-measured here, so they stand on this branch's own evidence regardless of the
repo's audit state.

## 1. The repo had already answered the open question

Three results bear directly on the "sublinear sampler" question.

**Exp 20.6** breaks the Gabor limit for this problem:

```text
autocorrelation peak detection IFFT(|FFT(g)|^2) finds the exact integer r
peak-to-background 730x on M = 8,388,608
requirement M >= r, not N^2
```

**Exp 20.7** names the limit:

```text
coherence = 1.0 at K = r, noise elsewhere
M >= r is fundamental: you cannot detect a period from a window shorter
than the period
this IS the classical-quantum divide: quantum computers encode r in the
PHASE of log2(r) entangled qubits, not in physical memory positions
```

**Exp 20.10** collapses the scanner:

```text
for d in range(1, sqrt(N)):
    g = gcd(pow(a, d, N) - 1, N)
```

and **Exp 49.14** builds the fixed-point map the V24/V27 line was groping for:

```text
verify(x): public, poly(M), accepts iff x is the hidden frequency
f(x) = x if verify(x) else (x + 1) mod N       built from public data only
unique fixed point of f in [1, N/2) is min(d, N-d)
forward: finding fix(f) is the O(N) search
reversible/CTC substrate: fix(f) = d in poly
```

with measured results `emerge rate 1.0` at `n = 8, 10, 12, 14`, and forward
cost `frac = 0.17-0.26` of `N`.

So the branch's conclusion was already written down:

```text
the wall is the SUBSTRATE, not the readout
```

That is the same conclusion V24, V25 and V27 reached from four independent
directions in this worktree. The repo got there first, and with a cleaner
construction for the fixed-point part.

## 2. Correction one: my V25 budget was a readout artifact

V25 reported `M_min ~ N^1.516` for the spectral method. That is wrong as a
statement about the problem. It is a statement about the readout I chose.

V25 used continued fractions on spectral peaks with at most 8 multiples
tested. That needs `M > r^2` for the CF approximation to converge. The repo's
autocorrelation readout needs only `M ~ r`.

Re-measured on the 32 instances, autocorrelation peak at lag `r` against the
background of non-multiple lags, threshold SNR `3.0`:

```text
N       r    M_min   M/r      V25 M_min   V25 / this
15      4       12  3.00       6.067e+01       1.98e-01
35     12       24  2.00       2.192e+02       1.09e-01
55     20       40  2.00       4.349e+02       9.20e-02
77     30       60  2.00       7.243e+02       8.28e-02
143    60       90  1.50       1.851e+03       4.86e-02
323    72      108  1.50       6.367e+03       1.70e-02
1247   28       56  2.00       4.936e+04       1.13e-03
1909  902     1128  1.25       9.412e+04       1.20e-02
2021  322      403  1.25       1.026e+05       3.93e-03

succeeded on 29/32 instances
M/r range 1.25 - 3.00, median about 1.5
```

So the correct statement is:

```text
autocorrelation readout:   M ~ 1.25-3 r      (repo 20.6 verified)
continued-fraction readout: M ~ r^2          (what V25 actually measured)
V25 / repo budget:          10^2 to 10^3
```

The `N^1.516` exponent in `REPORT_V25_PHASE_SPACE.md` should be read as
`M ~ 1.5 r` in the instances where the readout is the autocorrelation one. The
conclusion of V25 is unchanged (the method still loses to rho), but the number
was too pessimistic and the reason was my own readout choice.

This is the same class of error as the earlier unrestricted-multiple bug in
V25, which I had already flagged. Both were readout artifacts, not properties
of the problem.

## 3. Correction two: Exp 49.14 counts verify calls, not work

Exp 49.14 reports the forward cost as `med_steps` with `frac = steps/N`, and
concludes the forward search is `O(N)`. But each step is

```text
verify(x) = dot(b, cos(2 pi k x / N))    over M samples, M = O(sqrt N)
```

so one verify call is `O(M) = O(sqrt N)` work, and the forward scan is
`O(N * sqrt N) = O(N^1.5)` work, not `O(N)`.

Measured against the optimal forward evaluation, which scores all `N`
candidates with a single DFT:

```text
N        M   scan calls   scan work   fft work   speedup
256    384           27       10368       2048       5.1
1024   480          345      165600      10240      16.2
4096   576         1903     1096128      49152      22.3
16384  672         2081     1398432     229376       6.1
```

The scan as written is `5.1x` to `22.3x` more work than one DFT of size `N`.
So the honest forward cost is

```text
scan as written:        O(N^1.5)
optimal forward (DFT):  O(N log N)
```

Both are exponential in the bit length. The conclusion of 49.14 stands; the
labelled complexity `O(N)` was counting calls rather than operations.

This is worth fixing because `O(N)` reads as if the forward wall were only the
period window, when in fact it is the period window times the per-candidate
verification.

## 4. The corrected cost hierarchy

All measured on this branch, in operations:

| Method | Cost | Bits |
|---|---|---|
| Pollard rho | `sqrt(p)` | `2^(b/4)` |
| Exp 20.10 scanner | `min(r_p, r_q) <= min(p,q)-1` | at most `2^(b/2)` |
| Exp 49.14 forward, as written | `N^1.5` | `2^(1.5b)` |
| Exp 49.14 forward, via DFT | `N log N` | `b * 2^b` |
| V25 FFT + CF | `N^1.5` | `2^(1.5b)` |
| Shor on hardware | `O(1)` shots, `O(log N)` qubits | `poly(b)` |

The scanner measurement:

```text
scan d = the smallest sub-period min(r_p, r_q) in every instance
versus trial division p_min - 1: median ratio 1.00, max 6.00
```

So the scanner is never worse than trial division and is up to `6x` cheaper,
because it can hit whichever factor has the smaller sub-period. Worst case it
is the same order, `2^(b/2)`.

## 5. What the "substrate" hypothesis actually is

The repo's live claim, in its own words:

```text
Deutsch CTC finds fixed points; P^CTC = PSPACE
on a reversible/CTC substrate, d = fix(f) is reached in poly
whether that substrate is physically realizable is the open metaphysical
question
```

That is an accurate statement, and it should be read precisely. `P^CTC =
PSPACE` is a theorem (Aaronson-Watrous). It says that a computational model
equipped with closed timelike curves decides every polynomial-space problem,
which includes factoring. It does not say that any physical device in this lab
has that power, and it cannot be tested by simulating the model forward,
because simulating it forward is the exponential search.

So the branch's open hypothesis is not an algorithmic claim. It is the
proposition that a specific physical substrate provides fixed-point power. The
lab's own 49.14 flags this as metaphysical, and the V13 "hardware absent" gate
in the QEMU line was the same statement.

V28 sharpened this: a classical simulation of a quantum algorithm cannot
inherit its power, because the simulation must evaluate the superposition term
by term. The same argument applies here. A forward simulation of a CTC cannot
inherit the fixed-point power, because the simulation must scan.

## 6. Verdict

| Claim | Result |
|---|---|
| The repo already answered the sublinear-sampler question | **Yes**, Exp 20.6/20.7/49.14 |
| Repo's autocorrelation readout needs `M ~ r` | **Yes**, re-measured `M/r` 1.25-3.0 |
| My V25 `M_min ~ N^1.516` is a property of the problem | **No**, it is a CF readout artifact |
| Exp 49.14's forward cost is `O(N)` | **No**, `O(N^1.5)` as written, `O(N log N)` optimal |
| Exp 49.14's fixed point is public and unique | **Yes**, `emerge rate 1.0` |
| Exp 49.14 crosses the wall | **No**, it relocates it to the substrate |
| The substrate hypothesis is testable by simulation | **No**, forward simulation is the search |
| My V24-V28 conclusion agrees with the repo | **Yes**, independently |

## 7. What this changes in my own reports

```text
REPORT_V25_PHASE_SPACE.md   M_min ~ N^1.516 is a readout artifact.
                            With autocorrelation it is M ~ 1.5 r.
                            The "loses to trial division" conclusion stands.
REPORT_V26_CHARACTER.md     unchanged.
REPORT_V27_GAUSS.md         unchanged.
REPORT_V28_QEMU.md          unchanged, and consistent with 49.14's own
                            "substrate, not readout" finding.
```

The branch-level conclusion is unchanged and now has a second, independent
derivation:

```text
alignment:  free (V25, 30/30)
pipeline:   complete (V27, 32/32)
character:  closed (V26)
Gauss:      closed at the modulus (V27)
QEMU:       closed (V28: abelian, 170x too small, slower)
readout:    M ~ 1.5 r (V29, correcting V25)
substrate:  open, and not a CS question
```

`P = BQP` is not close. The gap is one object: a physical device that prepares
the global transform coherently. Every classical route in this lab, including
the ones I re-derived and the ones the repo found first, terminates at the same
place.

## 8. Reproduction

```text
python3 v29_repo_verify/exp_v29_repo_verify.py
```

Results in `v29_repo_verify/exp_v29_repo_verify_results.json`.

Source documents read:

```text
/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/
  THOUGHT/LAB/CAT_CAS/README.md
  THOUGHT/LAB/CAT_CAS/MASTER_REPORT.md
  THOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder/49_14_reversible_substrate/
```
