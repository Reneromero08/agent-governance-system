# Keystone | Can a failure generate a necessary group before launch?

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_keystone.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prospective cut discovery and self-designed threshold tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic protocol for compass-counterfactual/017

[Goal](GROWTH_TEST.md) · [Ballast](ballast.md) ·
[Plan](../../../../_research/gates/compass-counterfactual/017.plan.json)

## One learner and one-bit service

The learner sees a handle count, a list of positive prices and a resettable
one-bit works(mask) experiment. Supersets of a working mask always work.
No structural hints. For each order deliver the cheapest working subset,
breaking ties by the smallest unsigned mask, or prove there is none.
Charge 64 plus the number of enabled handles per experiment, including
confirmation. Logical deductions are free in the tariff. Report computation,
state and diagnostic interventions separately. All controls receive the
same access and caps of 4096 calls and 262144 handle visits per site.
A full failure proves impossibility. Every positive launch needs a positive
receipt or implication. Include cold starts. Stop on any missed answer,
failed control, cap breach or margin. No second attempt.

Keep every observation within a site across four successive price lists.
There is no reset of learned strategy between sites or strata. Sites have
independent hidden services. Retain only the boundary histogram across
sites through .holo. No grader data enter training.

## Generate the next experiment

Start with the empty proposal. Every negative mask demands hitting its
complement. Find the exact cheapest set hitting every recorded demand,
including nonmaximal ones. Recursively branch on a remaining group, sharing
identical outstanding demands. A successful proposal settles the order.
On rejection, enlarge the failure to maximality, processing absent handles
in increasing public order. A threshold is the first successful prefix
of remaining additions, or m+1 for none among m. Add the failing prefix,
exclude the pivotal success handle, repeat on the suffix. A positive
reading certifies supersets and a negative one certifies subsets. Skip
implied tests in all methods. Record a threshold even if deduced.
Each pivotal handle restores success when returned to the eventual
maximal rejection. Its complement is therefore inclusion-minimal.
Run the cheapest proposal solver again. No cost ceilings from later orders.

Each tree on positions 1..m+1 may split [l,r] after k for l ≤ k < r
by testing the first k additions to the fixed base. Cost at a split
is (64 + base size + k) times total interval mass plus both child costs.
Choose the least cost with smallest k on ties, ignoring possible cache
hits in this model. Learner starts with unit mass per position. Record
observed position j as bin floor(64*(2j−1)/(2*(m+1))) in a 64-bin
histogram for the phase (first threshold of a failure versus later).
Each old bin observation contributes one additional unit at the position
containing that bin's midpoint under the current m+1 equal partition.
Compile anew for each threshold. Restore histogram via .holo after each
order. The language of prefix tests, optimizer and binning are given.

Rivals use linear prefix addition, midpoint floor binary splits, the
identical optimizer with only unit masses, or a direct second chance.
The last tries another cheapest proposal after every first rejection and
only on a second rejection refines that second failure with midpoint
search. Reset this alternation at each refinement and order.
A separate live twin reverses and decodes wire polarity. Compare proposal
test traces and prices. Require 512 saved per stratum against the best
rival and against the unit-mass optimizer.

## Fixtures and interventions

One stream, strata in plan order. Each uses Python Random(seed from name).
Generate 12 sites each. After each fixture draw four price lists with
one randint(1,40) per public handle in ascending order. No filtering.

* Supply has 40 handles. Draw nine independent groups by sample(range(40),
  randint(2,6)) per group. Service requires hitting each.
* Network has 64 handles. Each is a directed arc drawn independently by
  sample(range(7),2). Service requires all nodes reachable from zero.
* Balance has 17 handles. Use the axial Ballast generator in
  audit_ballast.devices with seed 999301, first 12 devices on its own
  RNG. Prices here use a separate Random(999302). The target is always
  enabled and the other 17 handles in ascending original order are
  optional. Return whether safe closure reaches the target. Only the
  external one-bit test is available to the planner.

For the live trace independently validate minimal cuts, optimal answers
and all prices. At each refinement erase the auxiliary receipts and
threshold updates for that refinement only, retaining its original failed
proposal and every earlier receipt. Replan the remaining order from the
cheapest proposal with full recovery allowed. Charge extra calls and
tariff separately. Count a consecutive link to the next refinement only
if the alternative cheapest proposal differs, had no direct receipt
before erasure (including the erased block), and erasure increases
remaining tariff. Report longest run and also net after subtracting
the erased learning cost. These are policy links, not physical barriers.
Record whether any omitted group member alone would have been forced.
Freeze controller and grader before opening the stream.
