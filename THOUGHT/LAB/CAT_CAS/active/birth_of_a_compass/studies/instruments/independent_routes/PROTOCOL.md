# Can the Compass discover which instruments share a cause?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

[Checking the instrument](../checking_the_instrument/README.md) assumed
that an intervention reached the task. A shared fault defeated the check.
Remove the guarantee for every individual route and allow no working
route. Distinguish three questions.

1. Which controls operate the same physical register bank?
2. Which of those banks, if any, is connected to the ordinary task?
3. Can different routes supply the two interventions needed for one
   decision, even if neither route works across both inputs?

Here independent controls mean separate mutable banks for the stated
interventions. Two such banks can encode the same mistake. The experiment
does not infer general statistical independence or independent origins.

## Apparatus and discovery

Retain the six-handle simulator, frozen forecasts after 6,000 episodes,
two disputed handles A and B in visible order, private reversals, four
untouched starts and 128-unit budget. Use the same anonymous previews
and the same one-error-per-row contract for the previous short check.
Keep invalid fits unresolved. Give no target labels or wiring to the policy.

There are three anonymous routes. At a given handle each can toggle a
bank, possibly the same one as another route. The ordinary task uses a
fourth endpoint that can coincide with any bank or none. In each stable
world test every unlabelled partition of these four endpoints (15).
The layout is unknown to the learner. Every route sees its own bank.
Decoy banks split the task grouping by agreement role and copy the
realized orientations. Separate decoys have separate registers and
agree on the same faulty model. All unperturbed ordinary signs match.

Search binary simultaneous commands to the three routes at handle A.
Each on-bit temporarily toggles one register at cost one and each
sample costs one. Two toggles on a shared register cancel. Sample
a fixed ordinary event during each command with an unknown fixed
sign mask per receiver. Restore the registers before the next tick.
The actual task sign is accessible under the command only in specified
conditions. This joint access is an experimental assumption. Also test
when the task sign is hidden or silently redirected.

Find the cheapest fixed schedule that distinguishes all eight possible
subsets reaching one receiver despite an unknown constant sign and at
most one flipped bit. For each length through eight enumerate command
multisets in sorted order. Minimize the number of ticks plus the total
number of on-bits, then length, then lexicographic order. Report
minimality within this class, not over all adaptive protocols. Draw
one error location or no error uniformly and independently per trace.
Test every such corruption and both signs exhaustively as well.

Carry all 15 layouts consistent with the observed traces. Use the
lowest certain route when a choice is possible. Record an empty
family as invalid, no reachable route as lack of access, and conflicting
possibilities as unresolved. Do not equate lack of access with a proof
that no useful comparison exists.

## Main panel

Use all 203 task partitions four times each, indices 0 through 811
with seeds 2110000 + 100*i. Evaluate all 15 layouts within every world.
The comparisons are paired. Report layout trials and distinct world
counts separately. Keep noise and ordinary votes paired across methods.

- Read only the three local displays. Determine which routes share
  controls and count possible task attachments, with and without the
  promise that at least one works. Also score the heuristic of choosing
  the largest block, breaking ties by lowest visible index.
- Read all four displays, including the ordinary sign during intervention.
  Determine the full layout. Then use a working route if one exists.
- Read only the ordinary sign during intervention. Recover the set of
  routes reaching the task. Keep ambiguity among the other routes.
  Use the first live route without assuming its identity in advance.

For each routing policy that acts, charge its actual command and read
cost before the preceding short check and ordinary two-stage decision.
Report correct, wrong, no link, no access, invalid and budget refusals,
expected test loss with 1 for withholding, controller transfer and cost.
A no-link claim is false if the task actually has a mixed group.

## Transfer panel

Use a fresh pass over the 203 task partitions, indices 812 through 1014.
At A and B assign the routes separately. Cross all 15 layouts at A
with all 15 at B per world. Test how often the first live route at A
fails to reach B. The new policy buys the ordinary sign probe at each
handle. Record which routes work at each and whether one spans both.
Use the lowest common route if possible. Otherwise use the first live
route at each. The selected controls drive the same previous task check
via their actual registers. If either input has no route, withhold
for lack of complete access. This conservative policy need not exhaust
the information in one-sided access. Score outcomes for composed routes
separately, including the cases where no single route could do both jobs.

## Controls and predictions

- Expect no wrong layouts with all four traces, no wrong shared-control
  partitions from the three local traces and no wrong task memberships
  from the single ordinary trace under the bound. Without task access
  or a promise, expect no certified live route. Predict a schedule with
  at most 7 ticks and at most 16 units for one receiver.
- Expect fewer false no-link judgments using the ordinary sign than
  the largest-block heuristic. Expect at least 95% correct forecasts
  in reachable mixed worlds with just the ordinary probe on the stable
  panel. Require at least 85% correct on mixed cases requiring different
  routes for A and B on the transfer panel. Count all such cases,
  including refusals. Require at most 1% wrong in both populations.
- Replace the bounded errors with independent .02 bit errors in the
  routing traces. Report incorrect and invalid identifications for
  all four displays and the ordinary display alone without a threshold.
- In the all-decoy, one-bank case redirect the supposedly ordinary
  receiver to that bank during interventions. Construct the twin
  where all three routes and the task actually share the split bank.
  Verify equality of displays, unperturbed ordinary votes and subsequent
  check traces. The correct attachment differs. Report false no-link
  claims under misplaced trust and preserve both explanations when
  redirection is allowed. Expect a failure for every mixed task under
  misplaced trust.
- Prove the response separation and the ambiguous attachment boundary
  in Lean. Check the simulator, the two panels and the controls with
  deterministic replay and FormalGen.

## Next step

carrier: catalytic_tape
geometry: partitions of three route controls and an ordinary task endpoint
tape-native loop: borrow, toggle, sample, uncompute, restore, verify and compose
repro: python3 -B routes.py --check
hardware dependency: none
