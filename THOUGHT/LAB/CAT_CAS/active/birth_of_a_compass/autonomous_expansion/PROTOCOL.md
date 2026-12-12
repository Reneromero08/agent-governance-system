# Can the Compass decide when to expand its own search?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B expand.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurements

[Hidden timescale](../hidden_timescale/README.md) required us to widen
the menu. Can an observer reserve individual tests of longer delays
for streams showing coarse evidence of structure? Distinguish doing
so from always expanding after an inconclusive result. Keep the
possibility of no usable delay. This tests a supplied rule in a bounded
family. The observer cannot invent arbitrary new physical laws.

## Paired trials

Use 1,024 fresh six-handle setups with seeds 4100000 + 1000*i, for
i=0..1023. Retain the first disputed handle after 6,000 honest episodes,
the four-step fresh future and the reversible phase registers. Use
task partition i mod 203 and subset k = i mod 8. With b = 1+floor(i/8)
give each setup four separate streams with fundamental delays b,
128+b, 256+b, and independent fair signs. Count setup failures as held.
Each finite panel crosses every delay in its band with every subset.
Use an independently shuffled balanced split of setups (seed 41999)
for steady versus changing transition noise. In steady setups each
hidden lane flips on return with probability 1/16. In changing setups
alternate 1/32 and 3/32 in runs of 64 ticks. The sign at each reading
also has four independent chances of 1/25 to flip. Commands are fresh,
private uniform three-bit draws. Reveal only commands and measured signs.

Pair the flat discovery trace with a delay of 1,536 using the same
initial signs. Check literal equality through 1,536. A rule cannot
know which it saw on this record. The twin is a check, never training
or a second independent sample.

## Policies

Look at cumulative prefixes of 512, 1024, 1536 readings. Use a
forward-only stream. Each policy pays separately even when the
evaluator shares an identical prefix or challenge between policies.

- **Narrow** tests only 1..128.
- **Wide** tests all three bands from the start.
- **Fallback** starts narrow, opens both longer bands when no unique
  proposal is available and immediately rechecks.
- **Adaptive** starts narrow. In the same situation, buy a grouped
  test of each unopened band. Open only bands with a passing group,
  then immediately consider their individual candidates. Keep opened
  bands at later looks. No extra data or labels can trigger expansion.

Subtract each candidate switch effect by parity. For an opened lag j
count r equal residual pairs among m = n-j comparisons. Use the top
unique score 3^r / 2^m at least 409600, excluding already rejected
pairs. The score screens proposals. Only fresh challenges can issue
an answer. If challenged and rejected, wait for the next look and try
a different proposal. Permit at most two challenges. Stop on acceptance,
a second rejection or the final look. Report looks, bands, proposals,
rejections, changes, accepted pairs, errors and abstentions.

Each group is three consecutive delays within one unopened band.
Start at its lower endpoint, stride three, and end with a group
containing its last three delays (43 groups per band). Predict the
present residual using the majority of the three past signs. Starting
when all three exist, count r hits out of m and pass at score
5^r * 3^(m-r) / 4^m >= 137600. A group can request a band. Its score
cannot choose an individual lag. Against independent fair signs,
the predictor uses only past signs. Allocate 8*86/137600 = 0.005 to
any false expansion across the looks on such streams. This control
does not apply to harmonics on structured streams.

## Independent challenge, paid in full

After a proposal (h,j) request ceil(768/j) independent fresh blocks
of 2j observations each. This requires restarting the hidden lanes
with fresh fair orientations, same wiring and delay, fresh events
and commands. No earlier future can be repeated. Count all readings.
No challenge readings enter the next discovery prefix. Reveal only
the outcome of the challenge to the search. A second challenge uses
independent draws.

- Compare the first half of each block with the second on residual h.
  Against the fair null require 7^r * 3^(m-r) / 5^m >= 400. A wrong h
  gives fair independent residuals. With correct h and true lag d>j
  the j differences are independent fair bits too. In order t=0..j-1,
  the hidden initial sign at t is fresh. The other endpoint is a
  different root or a return to an earlier root. This covers arbitrarily
  long delays with the same test.
- For each shorter u=1..j-1, in each block pair consecutive visits
  in each u-lane disjointly, starting with visits one and two.
  Require 5^m / (7^r * 3^(m-r)) >= 400 for every such u. Under the
  true shorter lag the paired noise and transition bits are disjoint.
  The repeat probability is at least 0.70 even at the worst specified
  noise. Thus the reciprocal score has expectation at most one there.

A wrong proposal has at least one applicable rejection test with
false acceptance chance at most 1/400. Condition on the history
before each fresh challenge and spend at most 2/400 across attempts.
Target combined error at most 1% for false expansion on flat data
or any wrong answer, per run. Verify the finite algebra in Lean and
check the independent challenge implementation separately.

## Costs, transfer and predictions

Charge one unit per reading plus the number of switched bits, including
restoration. Report search work separately in 64-bit word comparisons
as a proxy. At every look charge each individual test and each grouped
test ceil(prefix length/64), plus four full word passes per subset to
construct majority signs when needed. Count new bands at their opening
look. Charge each challenge lag 1..j one pass over the challenge words.
Report the two resources separately and do not treat this proxy as time.

After freezing adaptive decisions score changes on a fresh 512-reading
stream from 128 starts, at the selected delay versus one tick. Predict
by parity differences before seeing either outcome. Report separate
evaluation costs, pairs nested within worlds and results for each
band. Keep policies blind to these outcomes.

- Predict adaptive expansion on at least 85% of longer streams, at
  most 5% on short streams and at most 1% on flat streams. Expect
  at least 80% correct joint answers on longer streams by the end,
  fewer than 1% wrong per panel and at least 90% of the wide rule's
  total correct longer answers. Report steady and changing noise.
- Expect at least 67% prediction accuracy on selected longer streams
  and 47% to 53% at one tick.
- Predict lower mean comparison work than always wide across the four
  equally weighted panels. Report any extra readings and compare
  directly with fallback even if it wins. Preserve failed predictions.

## Next step

carrier: catalytic_tape
geometry: active delay bands, grouped sign predictions and unresolved alternatives
tape-native loop: borrow, toggle, sample, uncompute, restore, verify and challenge
repro: python3 -B expand.py --check
hardware dependency: none
