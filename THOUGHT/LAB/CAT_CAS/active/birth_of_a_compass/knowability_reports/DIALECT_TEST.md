# Can one learned recognizer design experiments for the next?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dialect.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing transfer of learned experiments across real text recognizers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software calibration on Python text parsers, no hardware claim

Research-Gate: diagnostic one-shot falsification of cross-parser experiment generation

[Goal](GROWTH_TEST.md) · [Prior failure](lineage.md)

Learn to predict whether a previously unseen string is accepted, from
membership calls alone. A failure is now a measurement with exactly as
much standing as a success. No credit based on having solved the problem.
A compiled predictor from one environment becomes an experimental critic
in another. It votes on which of the new model's equivalences to try
to break. It cannot supply an answer. Test whether the critics actually
cause subsequent capabilities. This is a new representation, objective,
mechanism and population. No tuning or promotion on this stream.

## Frozen interface and inference

Use one persistent learner. Each job offers the same ordered alphabet
`012+-.e_j/ ` and a new anonymous black box on strings up to length
ten. One bit on acceptance. No examples, parser names, language-specific
rules, correction service, task order, future outputs or grading feedback.
Allow 768 distinct paid calls per job. Cache previous calls in this job.
One unit per call plus input length, separately record restoration,
planning operations, memory, wall and CPU, grading and counterfactuals.
Borrow, write and restore a dirty ten-byte input with digest check.

Grow a set P of representative prefixes and E of suffix experiments,
both initially just the empty word. Compare prefixes by the answers
after each suffix. Give each new response vector its own representative,
closing over single-symbol transitions until every transition has a
representative. Freeze this executable predictor before challenging it.
A failed closure at length or budget returns the last complete predictor.

Every nonrepresentative extension x has a current alias y. Try to
separate them with a fresh suffix a+e for symbol a and e in E.
The answer on y+a+e has already been paid during closure. One new
answer on x+a+e can refute the merge. Add a successful suffix and
close again. A prior machine votes if it predicts a split between those
two exact words. Prefer larger vote count, then shorter purchased input,
then deterministic order. Never require a majority. Keep old models even
after a bad vote. Stop at exhaustion of challenges, cap or failed closure.
Remember the last complete machine for the next job. Count failure to
incorporate a witnessed split. No assumption that local closure establishes
the true language. If the raw labels agree with a different parser on all
accessible probes but demand different long decisions, report the limit.

## One blind stream

Shuffle the following once using random.Random(753921) before handing
out handles. Python int base ten, float, complex, fractions.Fraction,
decimal.Decimal, json.loads, int base two, str.isidentifier,
ipaddress.IPv4Address. The last two stress transfer beyond numeric
syntax. Each parser is tested on 256 distinct accepted and 256 distinct
rejected strings longer than ten from a parser-specific generator
(random.Random(754000+original index)). Use legal forms and single
edits, filtering with the actual parser. No grading data until after
all learning. Score exact decisions, report both classes. No inference
about other distributions or exact equivalence over unbounded strings.

Compare with the same learner with no votes (cheap short experiments),
a learner voting from the most recent model only, and an independent
sham stream with the alphabet rotated by one on the critics only.
Report the cost of simply querying the 512 long inputs if allowed.
A useful aggregate effect requires at least 1 percentage point over each
alternative in accuracy, at no higher total input bill than the strongest
direct learner. This is a deterministic panel, no timing qualification.

## Interventions and stop

For every possible parent A and later job B suppress A's vote alone
on B. Retain all prior machines and facts. Permit normal relearning.
Require a changed paid sequence, a new incorporated separator absent in
the alternative and at least six additional correct decisions out of 512.
For a surviving link propagate only B's altered machine into each later
C, with A and every other machine restored to live. Repeat recursively
until no link survives, or 512 intervention replays total (shorter chains
first, task order within depth). This isolates mediated influence. Count
edges, report the longest such path, truncated search and regressions.
A two-link witness is the minimum for succession. Check whether the
sham also attains it under the same rule and independent cap. A tie
or better by sham defeats the specific chain claim. A direct tie or
loss on aggregate defeats external benefit. Preserve all failures.
Seal code before scoring. No change of stage, alphabet, priors, workload,
budget or scoring midstream. Stop after this diagnostic regardless of
outcome.
