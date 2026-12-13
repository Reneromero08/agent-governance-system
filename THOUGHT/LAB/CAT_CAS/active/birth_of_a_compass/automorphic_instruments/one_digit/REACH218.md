# Can one changed weight rescue a failed gas product?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh rules218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Status

This is a separate **exploratory** trial after the
[original decisions](TRANSFER218.md). It cannot replace any
part of the main test. The first direct integrations are in
progress. Their journal exists and I have inspected its length
and key names. I have seen the numbers of emissions, the
matching distances to the first three zeros and the guide's
verdicts on the original menu. I have not inspected 218–220
gas values, independent weights or fourth-zero errors. An
earlier [single-site check](INTERVAL218.md) worked on the
216–218 control. The command above checks the preceding
policy before the new code is written.

Use only the midpoint forecasts and policy inputs to commit
a table of predictions **before** reading reference values
or scoring any outcomes. Keep abstentions and failures.
This exploratory timing is weaker than the original forecast
freeze. Require a fresh panel for prospective credit.

## Trial

At each of the ten endpoints separately keep all earlier
fitted weights fixed. Let just the final weight $x$ vary
over $[-2,2]$. This is a design range, not a bound asserted
for Maass coefficients. The 163 diagnostic with original
fits retains its own domain and protocol.

Let $W_j$ be the corrected guide, $r_j$ the frozen site
radius, and $T_j$ the unknown target. Conditional on
$|T_j-W_j|\le r_j|W_j|$, define two relative tolerances
against the guide with $\tau=10^{-5}$.

$$
\tau^-_j=\tau-(1+\tau)r_j,\qquad
\tau^+_j=\tau+(1+\tau)r_j .
$$

By the triangle inequality, passing the smaller tolerance
at every site suffices. Passing the larger tolerance is
necessary. Require strictly positive smaller radii.
At an endpoint $p$, let $A(x)$ and $B_j(x)$ denote the
affine products in the numerator and denominator. Test

$$
|A(x)-W_jB_j(x)|^2-\sigma_j^2|W_jB_j(x)|^2 < 0
$$

at both tolerances. Use outward coefficient bounds for the
real quadratics and isolate the roots by integer square
roots. Require positive leading coefficients for this
method. Intersect the allowed intervals and the design
range. An inner witness passes all smaller tests. An
outer exclusion follows from a single empty interval, a
miss of the design range, or two incompatible intervals.
Leave all other cases open. Record the active sites. Use
strict passes and preserve unresolved numerical signs.

For a concrete proposal take the nearest point to the
fitted weight in the certified inner interval inset from
each end by the smaller of $10^{-6}$ and a quarter of its
width. Recheck this point against all seven smaller tests.
Prefer the least absolute change across all feasible
endpoints, breaking ties by smaller prime. **Only** propose
a rescue on a packet for which the original site test
excluded all ten unchanged products. Never credit an
intervention to the original rule or call a change a
recovered weight without independent verification.

## Scoring

After committing the choices, independently test each
endpoint against both direct meshes at $\tau$. Use all
fourteen constraints. Classify whether any point works
and separately whether an accurate point works. For
accuracy require all earlier fitted hidden weights used
by this product within .03 and intersect the design range
with the .03 intervals around **each** reference for its
last weight. Record sites and meshes witnessing failures.
Compare every original and changed product. Report the
conditional predictions, all missed premises, open calls,
contradictions, endpoint and packet totals, number of
rescues and their joint score.

I expect at least one excluded packet to admit a changed
product and at least one packet to remain impossible on
the whole menu. I predict at least one endpoint is ruled
out only by combining sites, and at least one actual
rescue fails the weight test. I expect no contradiction
of a decisive call when its radii hold. This search pays
for the same full fit. It tests expressivity and the
meaning of a gas match. It cannot establish that revised
weights belong to a modular eigenstate.

carrier: catalytic_tape
geometry: single coordinate feasibility from a common intersection of seven strict intervals
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh rules218.py --check
hardware dependency: none
