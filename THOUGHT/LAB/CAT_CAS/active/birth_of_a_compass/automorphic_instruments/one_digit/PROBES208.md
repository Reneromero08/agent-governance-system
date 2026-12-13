# Two gas ratios separate the wave from four partial products

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas_gap208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**On this panel the readings at $5/2+50i$ and $5/2+100i$
together exclude every tested partial product, even allowing
the weights to vary.** Both ratios use the same denominator
$L(5/2)$. Every one of the 20 other pairs from our seven
sites admits a joint fit somewhere on the panel. The
[registration](GAP208.md) fixed the ranges, sites and
seven-site test before we inspected the gas answers. We
selected this pair after grading. Its transfer is open.

## What could have saved the product?

[Eleven weights and reflection](BAND208.md) gave the wave
reader all seven normalized ratios to relative error below
$10^{-5}$ on all 33 states. A product of eleven Euler factors
failed on all of them. If the weight estimates were to blame,
some nearby choice might work. We let every weight vary
independently in a range for that state.

* The reference range spans the numerical estimates from the
  catalogue or the independent projection and solution grids.
* The expanded range also includes the supplied values through
  31, the original 25-factor estimates, the three extra pair
  fit at 59 and 61, the later four-reading estimates at 89,
  97, 101 and 103 and the fifth reading's estimate of 107.
* Pad each weight range by $5\times10^{-7}$ at both ends.
  For each complex target $R=L(s)/L(5/2)$ use the rectangle
  spanning both direct integrals with $10^{-7}$ added on
  each side in each component. These are stress tests of
  numerical inputs. They provide no certified error bound
  for the integrals themselves.

The table gives the median across states of the largest point
error over seven sites and two meshes. Each product starts at
2. Only these four lengths were tested. Neither point choice
passed on any state. Both boxes were excluded on all 33 at
each length, exceeding the registered targets of 80% through
97 and 50% through 107. No state was dropped or left open
on the seven-site test.

| Last prime | Factors | Estimated weights | Reference midpoints | Expanded boxes excluded |
|---:|---:|---:|---:|---:|
| 31 | 11 | $3.42035\times10^{-4}$ | $3.41889\times10^{-4}$ | 33/33 |
| 97 | 25 | $3.78781\times10^{-5}$ | $3.77423\times10^{-5}$ | 33/33 |
| 103 | 27 | $3.65722\times10^{-5}$ | $3.65267\times10^{-5}$ | 33/33 |
| 107 | 28 | $2.68028\times10^{-5}$ | $2.67801\times10^{-5}$ | 33/33 |

For the point tests the first two products preserve the original
scores, including the miss at 61. The longer products retain
the estimates through 83 and use the later readings thereafter.
The [full record](t208_gas_gap.json) contains both meshes.

## What the two sites see

Each cell counts states excluded by one site alone, first for
the reference box and then for the expanded box. The first
two columns are real arguments. The rest give $t$ in $5/2+it$.

| Last prime | 3.5 | 4.5 | 1 | 5 | 20 | 50 | 100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 31/31 | 31/31 | 32/32 | 33/33 | 33/33 | 33/33 | 33/33 |
| 97 | 21/21 | 21/21 | 22/22 | 28/26 | 29/28 | 31/31 | 27/27 |
| 103 | 19/19 | 19/19 | 23/23 | 26/25 | 26/26 | 31/31 | 27/27 |
| 107 | 17/16 | 17/16 | 19/17 | 21/18 | 28/27 | 27/26 | 27/27 |

![Lower bounds for the last two sites for each expanded product through 107](PROBES208.png)

At 107, both bounds exclude 20 states. Six more are excluded
by the bound at 50 alone and seven by the one at 100 alone.
The empty lower left square is the test. A point in that
square would leave the pair inconclusive. It would take an
actual assignment to establish a fit.

For each state take the larger of the two lower bounds.
The closest cases at each length are shown below. Values are
rounded down and measured in units of the $10^{-5}$ limit.

| Last prime | State | Lowest guaranteed error in limit units |
|---:|---:|---:|
| 31 | 12 | 7.10647 |
| 97 | 11 | 1.17687 |
| 103 | 26 | 1.26624 |
| 107 | 19 | 1.01191 |

[Single-site witnesses](t208_sites.json) give each individual
site a state through 107 whose whole expanded box passes there.
[Joint witnesses](t208_refined.json) show why every other pair
fails as a universal test on this panel. For 19 pairs one
whole box passes both sites. For 20 and 50, one common point
of state 7's box through 107 passes both. Thus the pair is
minimal and unique among these seven ratios for these expanded
boxes. This leaves open other frequencies and other bands.

## How we checked the exclusion

Write $D_p(s)=1-\lambda_p p^{-s}+p^{-2s}$. For the selected
primes let $A=\prod_p D_p(5/2)$ and $D=\prod_p D_p(s)$.
The normalized product is $A/D$. With nonzero denominators
a pass requires

$$10^{10}|A-RD|^2 < |RD|^2.$$

If the lower bound on the left reaches the upper bound on the
right, every assignment fails. The opposite strict separation
proves an entire box passes. Overlap alone proves neither.

[Integer intervals](gas_boxes208.py) use outward endpoints at
scale $10^{30}$, integer square roots for magnitudes and a
40-term atanh series with a geometric tail for logs after
reduction by powers of two. For $t\log(p)/512\le1$ the
16-term sine and cosine sums include both the next-term bound
and input width. Nine complex squarings recover the phase.
[Tests](test_gas_boxes208.py) check high precision values and
strictness at the threshold. [Lean via FormalGen](gas_sites208.py)
checked the final integer comparisons for 132 exclusions and
seven single-site witnesses. The enclosure code and numerical
reference assumptions are outside those proofs.

A second calculation used 80-digit complex disks and analytic
variation of the normalized factors on the same inputs. It
confirmed 131 cases immediately. For state 19 through 107 it
gave $9.97109\times10^{-6}$, then $9.99509\times10^{-6}$ after
halving the interval at 107. [Four adjacent pieces](gas_refine208.py)
covered every original value and raised the minimum to
$1.00077\times10^{-5}$ or higher. No tolerance changed.

These observations concern finite products in the convergent
half-plane. They do not exclude other estimators, longer
products or weights outside these boxes. The next test should
keep the pair fixed on fresh states and report any exceptions
before trying other sites. See [replay](REPLAY208.md).

carrier: catalytic_tape
geometry: two measurements that exclude 132 finite product fits under bounded uncertainty
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B gas_gap208.py --check
hardware dependency: none
