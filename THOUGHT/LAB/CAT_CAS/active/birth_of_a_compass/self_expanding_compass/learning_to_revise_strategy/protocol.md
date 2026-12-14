# Can a reader detect a bad updating strategy and replace it?

FRAME: bridge
CONSTRUCTION INPUTS: executed stopping trits, the selected exact search's bill and private fair draws
VERIFICATION INPUTS: fresh hidden sequences, unpurchased outcomes, controlled interventions and a live replay
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices

Start from [Reader 41](../learning_when_to_trust/REPORT.md). It updates
ten lag counters after every observation. The candidate editor gets a
limited language for learning a different rule, one signed delay inferred
from the way the observations change. It can leave the original alone.
The editor sees the current search bill as well as the trit. That extra
channel is shared with its fixed, immediate and veto counterparts.
No horizon, order, other action's bill, truth flag or domain label.

The implemented rule flags a trit that opposed its action on a bill
above 85. After at least 16 jobs, three such misses within 128 jobs
outside trials trigger a search. The first visible sign starts the
first gap. Inspect the median observed gap between sign changes and
up to two nearest distinct alternatives. Require at least eight usable
pairs and 75% coherence in either direction. Keep the strongest
alternative, breaking ties by support then enumeration order.
When the two policies disagree, toss a fair coin for the next job.
After buying that action add twice (bill minus 85) if the incumbent
was chosen and subtract it otherwise. At eight disagreements or
80 jobs require six observations, both arms of the comparison and a
score above 20. These thresholds are supplied heuristics. A miss
uses the selected trit as a proxy for error. Neither this proxy nor
the trial score is a measure of optimum policy value.

## What would count

* **An edit** needs an earlier recorded diagnosis and a later paid
  comparison on disagreements. Check that blocking the first installation
  leaves the actions up to and including that decision's evidence
  unchanged. Report new distances beyond ten and cases with a second
  distinct replacement. An edit on its own establishes activity only.
* **A beneficial revision** requires less combined priced work than
  Reader 41 and the same controller with installation vetoed, each
  with a strictly positive lower endpoint. Also compare the restricted
  editor and immediate installation. If the latter is cheaper, we
  have no net benefit from testing the new rule first.
* **A competitive win** requires at least 5% less combined priced work
  than the cheapest aggregate comparator, lower endpoint above zero
  and at most 10% of independent fair streams edited. This is an
  engineering threshold. None of these tests establishes open-ended
  self-improvement. Report the result even when every threshold fails.

## Data and blinding

Use the existing front-row generator at sizes 7 through 11 with the
ordinary whole-row contamination. Reflect each row according to a
hidden sequence. Each of 64 independent bags at 4220000 + 10i contains
768 rows. All six orders within one bag reuse the same original rows.
The primary pair tests a uniform run length from 11 through 21 and
two different lengths in that range with one hidden change between
jobs 298 and 470. The first boundaries at 11 and 13 were known
weaknesses. This is a targeted finite challenge. Keep four separate
stress orders, lengths 3 through 9, jitter of plus or minus three,
fresh independent orientations and constant orientation. Do not
aggregate the stress orders into the primary figure. Precompute the
potential outcomes only in the evaluator. Replay all purchased
searches from scratch and separately replay using only the purchased
records. Check rank truth and calls.

Select a static delay with inverted sign and a single delay for the
restricted editor independently from 3, 6, 9, 12, 15, 18 and 21 using
12 different development bags at 4212000 + 10i. Give every editor the
same private coin seed, bag seed plus three. Store the first development
installation as a reversible fourth neural slot and replay its stream
from scratch. This is a persistence check. No development installation
initializes the held-out reader. Freeze all strategy and evaluation code
and the development packet before the first held-out score.

## Accounting

Compare both fixed directions, join-only switching, Neon's Wave 27C Q8
starting from 17, original and guarded Reader 41, a version with 24
lags, static development delay, continuous re-estimation from the last
three observed run lengths, the fixed-delay editor, immediate adoption
and a veto on every installation. Each buys its own outcomes.
The original tariff includes the solver fee, one unit per decision
and one per arm change. Fixed directions pay the solver alone. Under
the primary tariff each lag examined costs a unit including the first.
The new editor also pays its metered diagnostic, search, race and
write costs. A scan pays per item, including copying, expiry checks
and sparse fallback. Budget two sorts and set operations at
2g(1 + bit_length(g)) for g gaps. The recent-run baseline pays one extra update per decision
and one per length examined at a turn. Give Q8 and join their original
one-unit control pricing to avoid inflating the comparison. This
is a local work model, not processor time. Report both tariffs.
Offline development, proofs and storage verification are separate.

Resample whole paired bags with replacement 2,000 times at seed 4220999,
reselecting the cheapest aggregate comparator for each comparison.
Report percent savings from total work and percentile endpoints.
Treat secondary intervals as descriptive. The randomized trial
estimates the solver fee difference at shared observation prefixes.
A single-job identity does not establish the value of a new policy on
its future path. Use the independently executed veto for that question.

As a separate diagnostic, after each accepted or rejected trial
with 64 future jobs available, hold each of the two rules fixed
for that suffix of 64 jobs. Let both start from the same past and
pay for their own observations. Compare original pricing and
lag checks including sparse fallback. These local
comparisons can overlap, exclude late trials and ignore future search
for a better rule. They supply no training signal or independent sample
count. The full-stream test takes precedence.

carrier: catalytic_tape
geometry: a bank of signed time relations versus a single induced relation
tape-native loop: recover the earlier weights, save the first learned edit, read it and restore
repro: python -B run.py check
hardware dependency: none
