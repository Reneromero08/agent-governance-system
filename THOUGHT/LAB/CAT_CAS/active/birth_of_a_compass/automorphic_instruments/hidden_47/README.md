# Three missing prime weights and one skipped pair of zeros

**The Compass recovered all three weights within .01 on 29 of 29
new numerical states. The registered wave test passed 28 of 29.**
A separate, exploratory rescan found the missed pair with one extra
screening sample across this panel. The original result stays at 28.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states

## Transfer to 182–184

[The previous experiment](../hidden_41/README.md) showed that
omitting the contribution at 47 distorted estimates at 41 and 43.
Treating 47 as another unknown worked on the states that led us to
the idea. We froze the [new predictions](PROTOCOL.md) in `4635244d`
before generating this panel.

In [Hartnoll and Yang's near-singularity model](https://arxiv.org/abs/2502.02661)
the prime weights determine factors of an automorphic L-function.
Critical-line zeros give nodes of the associated wavefunction in
the dilatation basis. Our task is to recover specific missing
coefficients and identify the corresponding wave in the supplied
odd level-one model. These calculations use numerical Maass forms.
They cannot settle what occurs in an observed black hole.

The arithmetic reader had twelve labeled prime coefficients through
37, rounded to six decimals. It fitted the spectral parameter and
formed seventeen equations from modular inversion. The new fit has
one column each for 41, 43 and 47. It sees no wave or answer label.
The prime list and modular law are supplied. Additional columns
cost computation and no extra observed prime coefficients.

## Registered score

All errors below are absolute. Raw coefficient estimates were used
for grading. The controls with two columns or none give zero for
each missing component they do not estimate.

| Method | Mean error at 41 | At 43 | At 47 | All three within .01 | Match and fourth at .03 | Match and fourth at .001 |
|---|---:|---:|---:|---:|---:|---:|
| 17 sites, three weights | .000002447 | .000009279 | .0009818 | 29 | 28 | 28 |
| Chosen pair, two weights | .00004106 | .0009367 | .7708 | 0 | 28 | 28 |
| 17 sites, two weights | .001585 | .007003 | .7708 | 0 | 28 | 28 |
| Zero fill | .8432 | .7423 | .7708 | 0 | 28 | 14 |

The first-three match threshold is always .03. Only the fourth-zero
threshold changes between the last two columns. The chosen pair
recovered the first **two** weights for 29 forms. Using all 17
sites for those two alone recovered 21. The three-column fit reduced
mean error by factors of 16.8 and 100.9 versus the chosen pair for
41 and 43. It beat that pair on fourth error for 26 states. Worst
errors for 41, 43 and 47 were .00001149, .00005224 and .006824
or less. The weight and negative-control predictions passed.
Both all-state node predictions failed. [Original scores](results.json)

### What happened to state 1?

The comparison wave for candidate 1 begins at
.943472, 1.937212 and 1.966940. The independent fourth is 3.345376.
The arithmetic reader reported .943451, 3.345383 and 5.004278,
then predicted 6.018386 for the fourth. It abstained on the match.

Its own reconstruction had roots at **1.937841 and 1.966321**.
Both fell in one interval of the 1/32 sampling grid. Its endpoints
were both negative. A scanner looking for a change of sign skipped
both. This shifted the numbering of every later zero by two. The
direct reference pair straddles 1.9375. A small shift of the first
root in the reconstruction therefore changed the count the scanner
could see. The fourth-zero error grew to 2.673.

### One extra look

After seeing this failure, we applied [the same rule](probe.py) to
every state. For three neighboring samples of the same sign, look
for a local minimum of the absolute value. Fit a parabola and query
the actual reconstructed wave at its vertex. A change of sign opens
a new bracket. The parabolic prediction itself never counts as a zero.

| Sample | Signed value in the three-column reconstruction |
|---:|---:|
| 1.937500 | −.00006580 |
| **1.952022** | **+.00137314** |
| 1.968750 | −.00051516 |

The extra reading made both crossings visible. The repaired fourth
was 3.345383. The scan added one screening point in 11,136 original
grid samples per arm, plus the work of refining the two newly
bracketed roots where present. We froze triples and re-evaluated
fourths separately. Only candidate 1 changed. Across the three
nonzero methods the [exploratory replay](probe_results.json) gave
29 correct identifications and 29 fourths within .001 in each.
The largest fourth error for three columns was .00010649 or less.
With zero filling the extra probe found no reversal. That control
still had 28 matches and 14 accurate fourths at .001.

The method needs a fresh test and cannot certify completeness.
For example, on the same grid the analytic function
`1 + t/20 − 2 sin²(32πt)` is positive and increasing at every
sample and negative at every midpoint. The rule requests no extra
samples. Every grid interval contains at least two roots.
[Executable counterexample](test47.py)

## Evidence and limitations

The scan found 29 minima, all accepted by both collocation grids.
No completeness claim is made. Estimates were committed in
`fe551463`, reciprocal matches in `b90385c4`, and the original
scores in `c93a253d`. No arithmetic search endpoint was flagged.
The alternate quadrature at fixed fitted radii used a different
contour, spacing, coefficient implementation and QR solver. The
largest change was below 2.18e-9. [No decision changed](alternate.json).

The first-grid rounded radius supplied the separate wave reader.
The second grid supplied the held-out coefficients and direct
Mellin integrals. The two 47 estimates differed by at most 6.90e-8.
The direct reference meshes agreed within 1.49e-12. The separate
wave triples agreed within 5.92e-7 of those references. Numerical
agreement checks a model calculation. It gives no proof that all
possible zeros or states have been found.

## Reproduce

Use [the same versions](../hidden_41/README.md#reproduce). Run these
commands in this directory. The original scores are available without
regenerating the expensive wave and direct reference streams.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B scan47.py --workers 2 --check
python3 -B readers47.py split --check
python3 -B fit47.py --workers 2 --check
python3 -B readers47.py wave --workers 2 --check
python3 -B nodes47.py match --check
python3 -B nodes47.py fourth --workers 2 --check
python3 -B readers47.py labels --workers 2 --check
python3 -B readers47.py reference --gp gp --workers 4 --check
python3 -B score.py --check
python3 -B alternate.py --check
python3 -B probe.py match --workers 2 --check
python3 -B probe.py fourth --workers 2 --check
python3 -B probe_score.py --check
python3 -B -m unittest -v test47
```

carrier: catalytic_tape
geometry: seventeen sites and three omitted prime modes
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
