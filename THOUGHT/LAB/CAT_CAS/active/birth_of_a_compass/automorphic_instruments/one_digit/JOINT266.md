# Test a uniform mixed term using the same active equations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Previously rejected schedules](swap265.json) /
[Price messages](BASIS265.md) / [Analytic bounds](DUAL263.md)

## Keep the unknown mean inside the complex calculation

Use the exact same model as PLAN266. The lower-bound construction
has the luxury of setting the mean to zero. An upper guarantee
must cover *all* means. On the old 101-site schedule the certificate
missed by 0.047483 millionths and charged much more than that
for the quadratic term. The 100-site miss was 0.149786.
Test a correction with no new readings.

Let v=m+d and w=m-d. Then |m_i|+|d_i|<=1 and |A d+h|<=K.
Here A is the true real tangent matrix and K the earlier relaxed
allowance with gain. Define P_v=z^2 U_v/F. The first two terms
in the complex midpoint difference are

    -[z]P_d + [z^3]P_m P_d.

The mixed term is essential. In each direction, divide by 2CE
and write their sum as (c+H m).d. Keep the old bound for orders
three and up, including the full circle remainder.

Use the linear program's chosen time and prime index subsets
to solve the price equations for the constant vector and all
columns of H. The price and its residual are then affine in m.
These prices are an existence argument valid at every m.
The reader never needs to learn m. Recenter each column to
exact zero sum and evaluate every residual with intervals.

For an affine scalar q=b+u.m take R>=sum |u_i|. For any
s in [-1,1] the two endpoint inequalities imply

    |q| <= R + |b-s R| + s u.m.

Choose s close to clip(b/R,-1,1) with rational rounding.
Apply the bound to all prices weighted by K. Apply it also
to all residuals with the following extra credit. For residual
i the multiplier |d_i| can be at most 1-|m_i|, so subtract
max(0,|b|-R)|m_i|. Sum signed slopes before taking absolute
values. Bound the resulting expression over the whole box
by adding max(0,|total slope_i|-credit_i) for each i.

## Freeze before fitting

Use the 102-site schedule from SWAP265, then its two deletion
steps 5365 and 7679. Keep 32, 128, 224, 3, 5, 2 and 4 in
units of pi / 256 for all three designs, with the same two
value rows. Save a compact schedule and equation message first.
A literal row fallback may keep its old linear bound plus the
old global quadratic charge. Verify from the transmitted
message alone. Compare all nine rows under three rules, the
old separate bounds, joint affine prices without box credit,
and joint prices with credit. Also report the rowwise triangle
bound and the control that adds extra angles alone. Take the
best of separately valid bounds per projection. Preserve
a failing or unstable basis. Predict that the coupled price
clears 101 and 100, that extra angles alone will not do so,
and that at least one direction benefits from box credit.
Compare the bills including the extra projections.

Register any additional deletions before trying them. A failed
certificate gives no necessity claim. A successful one still
requires a separately sealed delivery test. The uniform
nonlinear correction on antipodal waves is inapplicable here.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh joint266.py --check
hardware dependency: none
