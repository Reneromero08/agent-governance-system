# Two learned equations picked the same plane of actions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_energy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving primitive actions and a closure test from measured operator identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim

Research-Gate: diagnostic failed cost margin and post-score algebraic identity

**The learner predicted every future return on nine fresh devices.**
It recognized that its own derived actions had stopped yielding
distinctions on three of them and escaped 12 times. The longest
necessary chain in those three was three links. A direct search got
all three wrong. A solver using the same energy equation with just the
original actions solved all nine. **The registered cost test failed
in every stratum. Stop local tuning.**

[Goal](GROWTH_TEST.md) · [Protocol](ENERGY_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/004.plan.json)
d03129132 · [Learner](energy.py) and [audit](audit_energy.py) 4dd5fa01b ·
[Ledger](energy_stream.jsonl) · [Costs](energy_pairs.json) ·
[Decision](../../../../_research/gates/compass-counterfactual/004.result.json)

```sh
python3 -B audit_energy.py check
python3 -B energy_depth.py check
python3 -B energy_projector.py check
```

## What changed

The earlier [instrument](adjoint.md) expanded learned adjoints into
long experiments. I supplied two new search objectives. Find directions
whose adjoints contain no long words, and express total action energy
as a polynomial of degree at most two. I also supplied the rule that
a positive projection deficit reopens the search, a primitive order,
the finite resource limits, two family identities and training data.
The learner generated the actual directions, energy coefficients,
experiments and models. The external checker alone knew the hidden
generators. This is autonomous action selection within a designed
architecture. The learner did not invent the two objectives.

Replay recovered the earlier observation digests and adjoints for
both families. No new training measurements were needed beyond those
billed below. From the stored bilinear forms the learner computed the
action of the target S = sum over j of A_j* A_j on the training spans.
It fit an ordinary word polynomial using all 21 independent columns
through degree two in each family. A separate symbolic expansion
checked the identities for arbitrary dimensions assuming the same
generator laws. A perfect fit on the stored data alone would be
insufficient.

| Family | Derived actions B and D | Learned energy S |
|---|---|---|
| Split L | A2 and A3 | 4I + B² + D² |
| Mixed R | A2 − A0 and A3 − A1 | 4I + (B² + D²)/2 |

The controller first grows a span with these directions. For each basis
state x and orthogonal projection P onto the current span it then tests

```text
<x,Sx> − sum_j ||P A_j x||² = sum_j ||(I − P) A_j x||².
```

Every term on the right is nonnegative. Zero proves all four images
are represented. Positive energy proves a missing direction. The
controller checks individual actions until it finds one, installs it,
reuses the derived directions, and checks again. Zero on a basis
containing the source proves closure by linearity. The grader verified
the physical forward and adjoint preparations and every action image
separately. This argument needs exact measurements and valid identities.

## Where the failures taught it something

In the three diagonal R devices the derived actions cannot leave the
source. Disabling escape gave three refusals at 13 lamp readings each.
Direct search declared closure at 21 readings each and failed on 000,
1001 and 000 respectively. The full solver made 3, 4 and 5 additions
in response to deficits. All twelve squared residuals were one. On
the dense devices the derived directions spanned the space unaided.

The post-score [depth audit](energy_depth.py) checked each escape
against physical transitions. Each step added one previously absent
coordinate. Delete a parent coordinate from every primitive path and
ask whether the child can still be reached. Require a shortest path
and verified ancestry. Ten additions passed. Two had detours. Maximum
depths were 2, 2 and 3. On the six-dimensional device the chain was
0 to 4 to 2 to 1. This is necessity under coordinate deletion in
these sparse plants. It does not imply three newly invented algorithms.
The frozen controller intervention disabled all escapes as a group.

## Two ways to find the same plane

After scoring I compared the quadratic coefficient matrix C in S with
the nullspace of the long terms of the learned adjoints. In **both**
families C is a symmetric rank-two projector onto exactly that
nullspace. The separate [algebra check](energy_projector.py) verifies
this with rationals. The two calculations share the observed models
and are not independent datasets. The learner did not receive the
identity between them.

This gives a more general conditional result. Let orthonormal rows of
D span the image of C and orthonormal rows of F span its complement.
Write B = D A and G = F A for the remixed commands. If each B is
self-adjoint and S is cI plus the quadratic polynomial with coefficient
C, then the sum of G* G equals cI. Indeed an orthogonal change preserves
total energy and the B terms subtract exactly. Here c is four. For any
input x the squared lengths of the two complementary outputs sum to
four times the squared length of x, even when neither output is known.

The extra assumption matters. On scalar actions (1,1,i,0) the L energy
equation holds with both sides equal to three. Action 2 is not its own
adjoint. Energy alone cannot authorize a reverse command. Whether the
learner can infer which implications are safe is still open.

## Full accounting

One unit per sensor reading and per physical action including reversal.
Each three-device stratum charges the four inherited physical training
encounters once to library users. Training cost 43,192 for L and 43,744
for R. The two R strata use the same bank and are billed independently.

| Stratum | Live | Ordinary only | Direct | No escape | Individual norms |
|---|---:|---:|---:|---:|---:|
| Split | 48,315 | 127,363 | 20,259 | 48,315 | 53,051 |
| Mixed | 148,375 | 158,423 | 20,507 | 148,375 | 268,471 |
| Diagonal | 304,537 | 304,537 | 279 wrong | 43,903 refused | 710,309 |

The strongest correct alternative was direct on the dense devices and
ordinary only on diagonal. The threshold was 100 units saved per
stratum against that comparator and against removing derived actions.
The second intervention saved 79,048, 10,048 and zero. Conjugating all
nine devices changed no selected recipe, status or billed work. All
three strata failed the primary threshold. No cap was hit.

Across the nine original deployments the live solver used 22,435
lamp readings, 348,112 applications and 61,118 polynomial contributions.
Ordinary only used 27,321, 432,322 and 57,726 respectively. Individual
norms used 45,639, 855,512 and 111,836. Direct used 4,077 readings and
36,968 applications with three false closures. Removing escape used
8,857 readings and 101,056 applications with three refusals.
Controller arithmetic, verification, training replay and conjugate
checks are included in process measurements, outside the physical
metric. Recording took 20.66 s wall and 20.65 s CPU. Replay regenerated
all rows and paired totals in 19.94 s wall and 19.93 s CPU. Both peaked
at 420,704 KiB RSS. No tuning or further trial on these devices.
