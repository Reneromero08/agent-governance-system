# What can two disagreeing fits tell us?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [200–202 experiment](BAND200.md) used the same eleven rounded inputs
at eight spacings. Each fit reuses those inputs and has its own sensitivity. The way its errors respond to
the shared inputs determines two different operations. We can combine
estimates to cancel errors. We can also amplify their difference to
measure a prime that was left out. The second operation can be unstable
even when the first works well.

## Predicting when an additional spacing helps

Let $v_h$ be the response vector for one target at spacing $h$. Its
fourteen entries describe eleven scaled rounding errors and three
omitted prime coefficients. If the disturbance has mean zero and
identity covariance in these coordinates, the linearized mean squared
error is $\|v_h\|^2$. This is a model assumption. The
[observed errors](t200_geometry.json) need not have that distribution.

For two rows $u,v$, put $A=u\cdot u$, $B=v\cdot v$, $C=u\cdot v$ and
$D=A+B-2C$. The squared response of a blend with weight $t$ on $v$ is

$$F(t)=(1-t)^2A+2t(1-t)C+t^2 B.$$

When $D=0$ the rows coincide. Otherwise complete the square,

$$D F(t)=AB-C^2+(Dt-A+C)^2.$$

A strict improvement over both endpoints is possible exactly when
$C<\min(A,B)$. Then $t_*=(A-C)/D$ and the minimum is
$(AB-C^2)/D$. If we instead chose $s=A/(A+B)$, ignoring shared
error, the excess at this interior optimum would be

$$F(s)-F(t_*)=\frac{C^2(B-A)^2}{(A+B)^2D}.$$

This formula compares the same pair. In particular, a nonzero
correlation need not change the optimum when the two norms coincide.

For a proposed convex blend $p$, the test for global optimality over
all available rows is

$$p\cdot v_h\ge \|p\|^2\quad\text{for every }h.$$

A violation gives a direction of strict improvement by moving a small
positive amount toward $v_h$. If the test passes then it also holds
with any convex combination $q$ in place of the vertex. Expand
$\|q-p\|^2$ to obtain $\|q\|^2\ge\|p\|^2$. This standard projection
argument explains why a third reading can help. For example, the
centroid of $(1,0),(0,1),(-1,-1)$ vanishes while no pair can reach zero.

[Blend.lean](Blend.lean) verifies the rational square and excess
identities and the implications used in the projection argument.
[Independent code](verify200.py) checks 60 scalar decisions using
exact rationals for the stored floating-point entries. It verifies all
1,680 segments, the simplex constraints and 480 vertex inequalities.
[The resulting certificates](t200_verification.json) apply to those
entries. They do not establish the accuracy of the linearization.

## When a small discrepancy carries a large error

Write $w_h$ for the fit of $c_{37}$, and $u_h,v_h$ for its responses
to $c_{41},c_{43}$. Subtract the .025 row from the .035 and .040
rows, respectively. Let $x,y$ denote the weight differences, and
$(a,b),(c,d)$ the two corresponding response differences.
With $U=c_{41}, V=c_{43}$ write

$$x=aU+bV+e,\qquad y=cU+dV+f.$$

The residuals include all other effects, including inaccurate fits.
For $c\ne0$ the single estimate $S=y/c$ satisfies $c(S-U)=dV+f$.
For $D=ad-bc\ne0$ the joint estimates satisfy

$$D(\widehat U-U)=de-bf,\qquad D(\widehat V-V)=af-ce.$$

These are identities. Whether their right sides are negligible is an
empirical question. [Contrast.lean](Contrast.lean) proves the cancellation,
single-coordinate, joint and perturbation identities over the rationals
with denominators cleared. The executable equations check the required
nonzero divisors separately.

**A controlled change.** Increase only $w_{.035}$ by $10^{-6}$ with
the response rows fixed. Then $S$ is unchanged and
$\Delta\widehat V=-10^{-6}c/D$. The [linked replay](evidence_inversion.json)
measured absolute changes from 0.398405 to 0.922815, median 0.626215,
across the 30 original usable packets and the one accepted retry.
Every change exceeds the .10 tolerance. This is a perturbation of an
intermediate fitted value. It is not a measured error in an input prime
or an assertion that the fitted errors vary independently.

More generally, fixing the other entries and allowing a symmetric
uncertainty $\pm\epsilon$ in this one fitted value creates two possible
joint solutions whose $V$ values differ by $2\epsilon |c/D|$. In that
relaxed model any single report for both endpoints has worst error at
least $\epsilon |c/D|$, achieved by the midpoint. This conditional
bound says nothing about whether both endpoints correspond to actual
Maass states. A new design should propagate the **shared** input errors
before deciding how many coordinates to infer.

## Exactly what FormalGen verifies

The original [seven-lemma check](t200_verification.json) called
`certify_lean_source`. It had no mechanism records. The initial strict
audit passed with zero mechanisms and zero seals. The follow-up adds two
[executable](maass_difference.mechanism.json)
[laws](maass_inversion.mechanism.json). Their default point is the first
shuffled packet. The [driver](certify200.py) uses the Lab's
`formalgen.paired.verify_pair` and `certify_mechanism_with_evidence`.
It checks the seven earlier lemmas again and the four new ones with
Lean 4.35.0. The linked receipts replayed byte for byte with FormalGen
revision `560e284f`. The [first receipt](evidence_difference.json) binds
the sources, direct proof hashes, dependency reports and replay counts.
The [second](evidence_inversion.json) links to that receipt and binds
the equation results and observed pass counts, including the failed
joint prediction.

[The point checks](contrast200.py) require live Lean, scope
`equation_witness` and `equation_witness_verified` for each of the 62
inputs. They compare all six exact transfers and the three values in
`computed_output` with independent elimination, check the actual
forecast rounding on the unperturbed inputs and reject two singular
controls. The generic equations and the named Lean identities are
checked separately. This experiment does not use the older Compass
lookup tables. A static directory audit checks integrity and connectivity.
It does not rerun the predictions, verify every graph path or prove the
physical model. The zero-tolerance receipt tests reproduce measured
counts after scoring. See the [earlier predictions](TRANSFER200.md)
for the prospective scientific tests.

From the Lab root with the pinned Lean on `THOUGHT_LEAN_BIN` and one
BLAS thread, the following checks leave existing evidence in place.

```sh
study=CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit
python3 -B FORMALGEN/cli.py wires
python3 -B FORMALGEN/cli.py check "$study/maass_difference.mechanism.json" "$study/maass_inversion.mechanism.json"
python3 -B FORMALGEN/cli.py audit "$study" --strict
python3 -B FORMALGEN/cli.py chain "$study/maass_difference.mechanism.json" "$study/maass_inversion.mechanism.json" --require-equations
(cd "$study" && python3 -B certify200.py --check && python3 -B -m unittest -q test_formal200)
```

Only a first issue with missing receipts uses `--create`. Differing
receipts stop the replay. [Negative controls](test_formal200.py)
exercise altered evidence, dependency mismatches and incomplete laws
in memory.

carrier: catalytic_tape
geometry: projection of shared responses and perturbation of a two-weight inversion
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B certify200.py --check
hardware dependency: none
