# The Birth of a Compass | experiment design

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 probe selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite translation game with explicit enumeration

This is a local design record written before the new sweep. World 24 and its
two-action results are known calibration data. The new experiment uses four
actions so that a pair has to compete with five other pairs.

## What can an observer know?

A is the phase reference. A reading x in the second observer's frame contains
four signs relative to A. A hidden signed permutation m translates x into the
first observer's B,C,D,E coordinates. All 384 translations start equally
likely. The six ordinary questions ask whether two of B,C,D,E agree in
the first frame. An answer is licensed only when every surviving translation
predicts the same sign product. The evaluator checks each answer against the
actual m. Guessing earns nothing.

The first frame supplies four public signed routes a. Purchasing one reveals
how that operation acts in the other frame, b = inverse(m) a m. Measure b
with four calibration inputs, each with a different single minus sign.
Read four output ports per input, using a public port swap and UVu from
[the preceding experiment](../birth_of_a_distinction/README.md) at all four
starting phases of the borrowed cell. Each purchase costs 64 sensor trials
including inversion and restoration checks. The common x costs 16. No secret
key or response enters a ranking. Simulate all arms on the same full panel
and expose only purchased entries to each decision. Computation, training and
panel generation are reported separately from the measurement budget.

Use NumPy and Python 3.11+. Draw ordered menus of four distinct signed routes
without replacement, a uniform hidden m and a uniform x with separate Python
Random streams seeded 31001 (source), 31002 (recipient), 31003 (test).
Use 256 menus per stream. Reject a menu repeated up to simultaneous signed
conjugation and action reordering, across all splits. Individual operations
can recur. Each menu supplies all six questions. Train both observers on
full panels with credits for all four actions. Retain an eight-menu recipient
snapshot. Freeze learning before test. No tuning on test.

## Tests

1. Direction. Choose one route. Score the fraction of questions certified.
2. Foresight. Commit to two distinct routes before seeing either result.
   Also report a greedy policy that chooses by question information gain,
   measures, then re-ranks by conditional information gain. Show the subset
   where no single actually certifies the answer but some pair does, and the
   stricter subset where all four singles have zero question information
   before purchase and some pair certifies it. These subsets are diagnostics
   selected by the evaluator after ranking.
3. Boundary. After exhausting the four routes, test all ten questions
   including A versus each other rotor. Keep two conflicting maps as a
   witness for each abstention. Products and inverses of the disclosed
   routes cannot separate them. On unresolved questions offer a new channel:
   prepare one shared reference vector c and sense m(c). Exclude x and -x.
   Compare the best expected certification, random reference, and replaying
   old evidence. One new calibration uses 16 trials. This access is supplied
   by the experimenter. It is not an operation the agent invented.
4. Inheritance. Independently rename and reverse coordinates on both sides
   and reorder the four operations (seed 31004). Re-measure. Send only the
   frozen source success table. Compare with independent recipient training,
   eight local menus, no training, shuffled training rewards and the source
   table scored for the wrong question. Test identical choices including ties
   after mapping back. Success means portable choices and useful resolution
   on held-out problems, not recovering the secret frame.

## Scores fixed before evaluation

Every open-loop rule gets the same one or two purchases. Split ties uniformly
after rounding scores to 12 decimal places. Use exact expectations over tied
choices. Count a certificate only if the whole remaining family agrees.

- Random. Give every admissible choice equal weight.
- Map information. Maximize response entropy.
- Question information. Maximize binary entropy reduction on this question.
- Exact planner. Maximize the prior mass of response classes that certify
  the question, using hypothetical responses only. This is a reference for
  the specified prior and fixed budget, not a trained policy.
- Cosine. Use the cosine of the 384 signed answers y with their projection
  onto the response classes, zero for a null projection.
- Eigenalignment. For each response take the conditional mean vector of the
  six products. Form their probability-weighted second moment B. Use the
  length of the question axis projected onto the entire top eigenspace,
  zero for a zero matrix. Record degeneracy and compare with cosine.
- Living Formula. Use [the shared scalar](../../../_lib/formula.py)
  R = (E / grad_S) sigma^Df. For this task E is the weighted mean of the
  absolute conditional bias on the requested relation. grad_S is its
  population standard deviation floored at 1/384. Use sigma = 0.27 and
  Df = tr(B)^2 / tr(B^2), zero for no signal. Include E / grad_S alone.
  These are explicit finite analogues of alignment, dispersion and effective
  dimension, not a fit to text embeddings or a test of every possible R.
- Learned. For each public action set compute its symmetries, the signed
  permutations commuting with every member. Use the number of purchases,
  number of symmetries and counts of distinct unsigned and signed images of
  the requested pair under those symmetries as a table key. Learn empirical
  certification probability with one success and one failure pseudocount.
  No response, orientation or test outcome enters the key. Compare with
  the same table without the pair counts and with minimizing signed image
  count directly. Shuffle training rewards within menu and horizon (31005).
  For a wrong question rotate the six pair indices by one in the source frame.

The primary comparisons are learned versus random and learned versus the
question-blind table per budget. Report paired differences and 95% percentile
intervals from 4,000 resamples of whole held-out menus (seed 31006). The
intervals describe sampling variation within this generator. No claim of
universality, computational savings or a solved Q31. A wrong certificate,
restoration failure, inconsistency of a replay or split overlap invalidates
the run. Keep negative results.

## Next step

carrier: catalytic_tape
geometry: signed permutations of four relative rotor phases
tape-native loop: calibrate a route, read, invert, verify, intersect and score
repro: python3 -B run.py --check
hardware dependency: none
