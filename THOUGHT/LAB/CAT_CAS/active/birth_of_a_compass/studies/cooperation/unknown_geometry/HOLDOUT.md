# Can the Compass price recovery from separate letter counts?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B holdout.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training

This follow-up starts from the computed [census](census.json) at
`fd3d03fa`. Comparing the 2,278 panels suggested two possible
shortcuts to the shape search. Both are retrospective.

* For each instrument separately, sort its letter frequencies. Then sort
  those lists across the panel. Six pairs of shapes coincide and all
  six pairs have the same optimum on the old panel.
* GEOM-02 on Hormigua's board reports that preserving two binary
  splits at the root and then retaining the leaf and sibling-pair counts
  in each branch gave 1,596 groups, all with constant depth. Check
  this interpretation against the reported count before testing it.

## Pretest information

An exploratory generator has already counted collisions of the first
summary through height six. At 14 families the sole matching pair both
needed nine replies in a pilot. The 15 to 25 family matches have not
been priced. Neither summary is supplied to the policy engine.

## Test

Extend the abstract model by one binary level, with up to eight letters.
Keep three registered copies at every family and one extra per sibling
pair. Resolve the setting exactly despite one wrong binary reply.
This extension uses synthetic letters on the catalytic tape. The
original pulse hardware has seven letters. No pulse claim applies to
the extra level.

* Price every distinct reduced shape with at most 14 families and
  height at most six. Include all shapes sharing an individual
  frequency summary at sizes 15 through 25, height at most six.
  Generate all such matches before checking depth. Keep the original
  height-five cases as a separate control.
* Check each winning policy and independently audit the impossibility
  records. Use fresh token, family and alphabet permutations from
  seed 2996000. Require any reported counterexample to have both
  directions of optimality checked. Verify a second relabeling.
* Compare both summaries, disclose all mixed buckets, and give a
  smallest tested counterexample when one exists. A failure to find
  one does not establish a general theorem. No use of absent levels
  as distinguishable symbols.

carrier: catalytic_tape
geometry: partitions learned from paid letters and decision trees under one fault
tape-native loop: borrow, disturb, extract, restore, learn, plan, verify and replay
repro: python3 -B holdout.py --check
hardware dependency: none
