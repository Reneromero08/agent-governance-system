# Can one coarse interval contain several states?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pencil192.py generate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The two-grid residual scan on [192–194](JOINT.md) discarded
two minima. A [local rescan](NEIGHBORS.md) then found two
close pairs. That rescan knew where the disagreements occurred.
Both grids could also agree on one solution and miss another.
This is a retrospective test of an alternative candidate generator
on the whole band. The target of 30 is known. No catalogue
entries, counts as stopping criteria, prime predictions, or zeros
enter the numerical search.

## A scalar minimum can hide rank information

An exact example over a cell with coordinate $t$ is

$$A(t)\binom{1}{a}=
\binom{(t-u)(1+a)}{(t-v)(1-a)},\qquad 0<u<v<1.$$

At $u$ and $v$ there are nonzero solutions with $a=1$ and
$a=-1$, respectively. Minimizing the squared length over $a$
gives

$$\frac{4(t-u)^2(t-v)^2}{(t-u)^2+(t-v)^2}.$$

For $u=.3$, $v=.4$ this has only one sampled local minimum
on the integer grid. Outside the two roots both squared
distances change in the same direction and their harmonic
mean does too. But the determinant of the original matrix
is $-2(t-u)(t-v)$. Its roots both occur in one interval.

More generally let $A(t)=A_0+t(A_1-A_0)$ have at least as
many rows as columns. Choose a fixed projection $P$ to as
many rows as columns. Every exact null vector at $t$ survives
in the projected equation

$$-P A_0 c = t P(A_1-A_0)c.$$

If this square pencil is regular it has finitely many
generalized eigenvalues including every such $t$. Projection
may add roots. A candidate must still be tested against the
original tall system. For a nonlinear matrix the straight line
is only an approximation, and we have no completeness theorem.

## Numerical test fixed before the pencil search

* Keep both collocation grids and their degree-27 Chebyshev
  matrix interpolants. Work over all 800 cells of width .0025
  on 192–194. Use independent Gaussian projections with seeds
  538181 and 538182, orthonormalized by QR. Scale each column by
  its full polynomial coefficient norm before projection.
  On each cell solve the generalized eigenproblem between
  interpolated endpoint matrices. Keep finite proposals with
  real part between −.5 and 1.5 in cell units and imaginary part
  of magnitude at most .1. The padding avoids a hard loss at a
  boundary. Keep a count of screened eigenvalues.
* For each proposal minimize the full grid's interpolated
  residual within .000075 of its real part. Keep the lowest
  residual representative per cluster within $10^{-7}$, and
  send residuals at most $10^{-4}$ to the original unprojected
  matrix for its one-step correction. Record rejections. Pair
  the two final lists by unique agreement within .000001.
  Keep the two [original grid tests](PROTOCOL.md) including
  the .00001 coefficient and Hecke limits. Mark duplicates.
* Save all proposals, decisions and pairings before reading
  any catalogue in the comparison step. Predict a one-to-one
  correspondence with the 30 numerical candidates within
  .000001 in parameter and .00001 through coefficient 47.
  Report missing states, extra candidates, aliases and
  multiplicity per cell. An extra solution warrants inspection
  even when both approaches agree elsewhere.
* This is an audit of candidate discovery in a known band.
  Both approaches share the collocation equations and grids.
  Agreement would supply numerical support, with no guarantee
  that either resolves every state of the continuous problem.

carrier: catalytic_tape
geometry: rank loss in a matrix depending on the spectral parameter
tape-native loop: borrow, restore, propose roots by a matrix pencil, verify on both full grids
repro: python3 -B pencil192.py generate --check
hardware dependency: none
