# The Compass learned what to count

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_tally.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving recursive decision costs from self-generated subproblems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim

Research-Gate: diagnostic finite synthesis, exact transfer and three failed predictions

[Persistent goal](GROWTH_TEST.md) · [Frozen protocol](TALLY_TEST.md)
d7c71a484 · [Learner](tally.py) and [grader](audit_tally.py) 7d2e5395b
· [All cases](tally_stream.jsonl) · [Independent evidence and pair proof](tally_proof.py)

Run `python3 -B audit_tally.py check` with NumPy here to replay every
case byte for byte. Run `python3 -B tally_proof.py` to reconstruct the
six examples, candidate eliminations, bills and post-score bounds.
Both passed.

**A rule learned on the first 16-state machine recovered the two-reading
solution on the old 64-state problem.** It certified the minimum worst
reading count on all 18 larger transfer machines. My direct method tied
it. Three adverse devices broke the predicted costs. The proof checker
rejected all three claims even though the resulting actions were optimal.

## The point at which it changed its mind

The learner has a visible address during calibration and only a binary
lamp during deployment. It can apply a word, read, reverse and restore
before choosing the next step. One terminal program must implement the
specified transformation on every start still under consideration.
The controller stores replies externally. For this study the learner
closes the measured switches under composition, keeping a shortest word
per action, and pulls the lamp back through switches up to the specified
radius. This enumerates small finite action groups. It cannot materialize
the largest product of [Lantern](lantern.md).

On the first device, the learner proposed 74 subsets of up to eight
starts. It preferred subsets where the predicted cost conflicted with
the best one-step continuation, then disagreements between hypotheses.
On six selected subsets it paid for full decision recursion, visiting
41 distinct subgames. No cost labels came from the independent grader.

| Evidence count | Remaining point rules | Remaining with all projections |
|---:|---:|---:|
| 0 | 32 | 128 |
| 1 | 2 | 14 |
| 2 | 1 | 9 |
| 3 | 0 | 5 |
| 4 | 0 | 3 |
| 5 | 0 | 2 |
| 6 | 0 | 1 |

**The third question mattered because there was no disagreement left.**
The sole surviving point rule predicted three readings. Its own
one-step calculation disagreed. The learner investigated anyway.
The eight starts split into two sets with one lamp reading.

    {0, 3, 11, 14}      {1, 6, 10, 15}

Each set admitted one common action. One reading was sufficient and
necessary. That eliminated the last point rule. The learner reopened
its saved examples with equality of measured columns as possible
representations. It narrowed five surviving alternatives to one.
The other eleven training machines elicited no new exact labels.
There were 3,244 candidate subsets and 7,993 cached expression
evaluations across training. Six labels do not mean six measurements.

The third example triggered expansion in this order. With all later
labels held fixed, removing it still leaves the final rule unique.
Only labels five and six individually leave two alternatives when
withheld. These are retrospective deletions with the other questions
fixed. They establish neither an irreplaceable six-link chain nor
necessity under a fresh choice of questions.

## The rule it selected

For a possible start x, let L(x) be its whole string of replies to the
available probes. Given the remaining starts B, the rule is

    V(B) = min over actions a of |{ L(x) for x in B with a(x) ≠ goal(x) }|.

In words, try a common action and count how many **distinct observable
groups** it gets wrong. Keep the smallest count. The planner uses
this value to score both branches of each possible next measurement.
It can stop as soon as a single actual action works.

I supplied success, fixed-point, lamp and identity rows, polarity,
min and max, truncation, counting, the option of grouping equal
columns after failure, and the rule for choosing experiments.
I knew the exception principle from the earlier proof and designed
a language that could express it. The Compass selected its own
counterexamples, row family, polarity, aggregation, offset, grouping
and resulting control programs. It carried the learned expression across
devices and recalibrated each machine. It never received a device label or the earlier human policy.

## What the certificate proves

Every available expression is monotone in B. A row's distinct count
can fall by at most the number of projected classes removed. Taking
a minimum, maximum or a truncated offset preserves this bound. Check
that each full success row has value zero. Then every terminal subset
has value zero. If for every possible probe one of its sides contains
at most one projected class, retaining the other answer can lower the
value by at most one. When the retained answer is empty, the original
belief itself has at most one class and value at most one. Therefore
an adversary can force at least V(B) readings, by induction on decision
depth. An executed policy attaining V(B) proves exactness.

The independent grader enumerates the actions from the original
device, computes the best default covering all untestable groups and
tests its exceptions individually on these devices. It also solves
the full decision recursion for sizes through 12. All certificates
were consistent. No caps fired.

## What transferred

| Fresh larger boards | Exact certificates | Sum of worst readings | All-start readings | Probe and restore moves | Final moves |
|---|---:|---:|---:|---:|---:|
| Learned | 18 | 85 | 3,500 | 70,114 | 3,783 |
| Initial syntax choice | 0 | 495 | 15,012 | 526,570 | 3,763 |
| Keep rule, count physical points | 9 | 85 | 3,500 | 71,152 | 3,783 |
| Direct exception method | 18 | 85 | 3,500 | 70,114 | 3,802 |

Every executed policy passed on all 936 transfer starts. Direct counts
use the analytic argument. Restricting induction to physical counts or
corrupting the labels left no consistent rule. The initial syntax choice
is a cold control, an arbitrary prior. The direct method is the stronger
alternative. Removing the learned projection broke every product cost
certificate but preserved all 18 optimal worst reading counts. The
projection mattered for explaining cost. Its necessity for choosing
good movements was falsified here.

On the historical swap, the previous learner replayed at 27 readings
and up to 1,723 movements. The new rule found the two questions at
distances 59 and 60, with a worst bill of 239 movements including
reversal. Both the physical projection substitution and the direct
method matched it. This is a retrospective transfer at radius 60.

## Bills and limits

Twelve training devices cost 2,880 calibration movements, 1,248
address checks and 134 lamp samples. Fresh transfer added 59,208
movements, 8,640 address checks and 936 samples. Calibration was
shared across controls. Fresh compilation used 9,792 action and
1,188 probe products, storing 52,839 word symbols summed across
2,880 actions and 513 replies. The live planner considered 1,268
splits and used 2,515 value evaluations. Its 188 tree nodes stored
1,600 symbols, compared with 1,602 for direct. The whole run took
0.575 seconds wall, 0.563 CPU including training, controls and checks.
Collection consumed 0.064 CPU seconds, induction 0.041, live planning
0.147, reference 0.152 and verification 0.025. Peak reported memory
was 420,704 KiB during recording and 55,088 KiB on replay. The ledger
includes every calibration and execution receipt. No overall speed
claim. The largest tested action group here has 336 elements.

## Where it broke, and what a failed proof teaches

I derived the following after scoring. On cycles with two adjacent
lights, each probe can isolate a pair. The learned expression counts
each mistaken address separately. One question can remove two.

| Starts | Predicted | Minimum questions on the common reply path | Extra final split | True worst | Live used |
|---:|---:|---:|---:|---:|---:|
| 8 | 5 | 3 | 0 | 3 | 3 |
| 10 | 8 | 4 | 1 | 5 | 5 |
| 12 | 9 | 5 | 0 | 5 | 5 |

Orient each question toward its smaller side, calling those two
points an edge. Follow the opposite replies to a default action.
The edges asked along this path must cover every start where the
default is wrong. For a given error set E, the minimum number of edges
is |E| minus the largest matching inside E, assuming every point lies
on an edge. Assign each error to one covering edge. Edges assigned
two errors give a matching. Conversely, take a maximum matching and
cover unmatched errors individually. Minimize this number across
actions to obtain k. Even if the common path empties, the final
question was reachable and its edges together cover every point.

Every pair here can be distinguished in one further reading and
each singleton controlled. A deviation at step i therefore costs at
most i+1. Worst depth k is possible precisely when some minimum
cover admits a last edge whose remaining deviating starts already
share an action. Earlier deviations have time for one extra reading.
Otherwise the optimum is k+1. The proof script checks all possible
penultimate unions and last edges. The ten-point case is the witness
against equating minimum coverage with a complete policy.

The next question is whether the learner can use its failed proof
to generate a new kind of measurement cost. A probe can resolve
several errors together, yet the answer that departs from the default
still needs its own executable continuation. Preserve the three
failed predictions. No repair was fed back into the scored run.
