# A learner can transfer questions after its equations fail

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_skeleton.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring a language of tests without choosing a metric or coefficients
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim

Research-Gate: diagnostic identifiability theorem, capped runs and memory counterexamples

**One detector language gave 13 exact models, four refusals and zero
wrong closures on 17 covered worlds.** On a hybrid, each contributing
language alone gave a wrong model. Both already held evidence against
their own answers. This points to a separate problem of recognizing a
contradiction in memory.

[Goal](GROWTH_TEST.md) · [Plan](SKELETON_TEST.md) 8c835e7ed ·
[Learner](skeleton.py) and [audit](audit_skeleton.py) 84f2d026c ·
[Ledger](skeleton_stream.jsonl) · [Memory audit](skeleton_memory.py)

```sh
python3 -B audit_skeleton.py check
python3 -B skeleton_memory.py check
```

## Hybrid 13

Two of the four commands cycle the hidden coordinates. One runs through
all four sites, the other through three. Every action has an unfamiliar
complex gain. The learner has one observable, a complex return to the
source after executing a word. Its task is to predict that return on
all future words after the sensor goes away.

The [earlier studies](energy.md) left two sets of rules. Keep only
which words have nonzero coefficients, pooling possibilities separately
for each action. For action 0, only L supplies 000. For action 2,
only R supplies 00. The hybrid needs both in the following run.

| Preparation | Subsequent test | Predicted | Measured | Distinct reads so far |
|---|---|---:|---|---:|
| 0 | 000 | 0 | −7 + 24i | 12 |
| 2 | 00 | 0 | 11 − 2i | 46 |
| 20 | 0 | 0 | 11 − 2i | 862 |

The last two discoveries used the **same physical reading** of 200
at two different cuts. A prefix is a preparation. The remaining suffix
is a test. Changing the cut changes which distinction the reading
supports. The completed model required 4,572 distinct readings.

After scoring I replayed the incorrect controls and checked each model
against its own original cache. The L model predicted zero on 200
despite reading 11 − 2i at query 8,264. R predicted zero on 0000
despite reading −7 + 24i at query 289. R's own cache contained every
entry of this matrix, with each cell the return after the column prefix
followed by the row suffix.

| Suffix / prefix | empty | 0 | 2 | 20 |
|---|---:|---:|---:|---:|
| empty | 1 | 0 | 0 | 0 |
| 000 | 0 | −7 + 24i | 0 | 0 |
| 00 | 0 | 0 | 11 − 2i | 0 |
| 0 | 0 | 0 | 0 | 11 − 2i |

Every d-dimensional linear model factors this matrix through d coordinates.
The four nonzero diagonal entries force d at least four. R issued a
three-dimensional model. The row and column choices came retrospectively
from the combined run. The R learner did not find this proof itself.

Three of the five failed single-language closures contradicted their own
cached evidence. None of the nine wrong direct predictions did. Auditing
memory alone cannot establish that a learner has enough information.

## Why changing coordinates is safe here

Suppose a finite complex linear system has source s and a positive
inner product, possibly unknown, with unit source and measured output
h(w) = <s, A(w) s>. For each command a suppose the adjoint is a linear
combination of the words listed for a. Coefficients can differ by
device. We require one common metric for all actions. No bound on
dimension is supplied.

Maintain preparations P and tests Q with an invertible return matrix.
For a proposed preparation p, solve for coordinates c agreeing on Q.
Its hidden residual is r = p − sum c_j P_j, using state notation.
For p and each contributing P_j, compose the permitted adjoint words
in reverse action order. If all those continuations annihilate r at
the lamp, then <p,r> and each contributing <P_j,r> vanish. Consequently
<r,r> = 0 and positivity forces r = 0. Otherwise a nonzero observed
error is a nonzero pivot, so adding that preparation and test preserves
invertibility and increases rank. Once all action images are represented,
induction covers every finite continuation. A resource cutoff leaves
the proof open.

Arbitrary nonzero complex rescaling changes coefficients while preserving
the available word positions. For a similarity T that fixes the source
and its output row, the measured words are unchanged. The transported
metric has matrix (T inverse)* (T inverse). The adjoint identities
hold in this metric. The grader found all four Euclidean adjoints in
the combined spans on all 17 originals and on none of the 17 sheared
presentations. On every pair the learner produced the same answer,
tests, costs and observation digest. The Euclidean property is
unidentifiable from these readings.

The two earlier symbolic checks justify the support promise for L and R.
In the hybrids the inverse of the four-cycle uses three forward moves
and the inverse of the three-cycle uses two. The other commands are
scaled identities. That proves the cover directly without choosing
an earlier family. The hidden checker also verified each original by
matrix rank. No physical identities or grading answers entered search.

## Limits and costs

| Arm | Exact | Wrong | Unresolved | Lamp readings | Applications incl. rollback |
|---|---:|---:|---:|---:|---:|
| Combined | 13 | 0 | 4 | 178,686 | 3,289,436 |
| L only | 14 | 3 | 0 | 73,834 | 1,670,796 |
| R only | 15 | 2 | 0 | 57,203 | 1,041,388 |
| Direct extension | 8 | 9 | 0 | 2,010 | 13,974 |
| Numerical L | 0 | 0 | 17 | 176 | 1,014 |
| Numerical R | 0 | 0 | 17 | 153 | 672 |

The numerical compilers each encountered 16 invalid lengths and one
asymmetry. The four combined refusals were cases 8, 9, 12 and 15,
each exhausting 25,000 lamp reads. On 12 and 15 a single language
did finish correctly. Pooling preserved more possible experiments
at real cost. On the isolated action 0 cycle the R language missed
0000. On the isolated action 2 cycle L missed 222. A missing support
can defeat certification even when some unrelated test cases work.

The table covers the originals. Mirror controls repeated the same costs.
The combined search generated 198,465 candidate continuations including
duplicates. The two inherited banks cost 168 lamp, 4,384 paired and
38,640 action applications for L, and 168, 4,448 and 39,128 for R.
The combined word lists occupy 282 compact JSON bytes. Deployment
uses no numerical coefficients from those banks. Fifteen parent
deletion replays used 106,233 readings and 1,942,900 applications.
Twelve ended open, three hit the cap. The recording took 26.84 s wall
and 26.83 s CPU including generation and checking. Replay took
26.39 s wall and 26.38 s CPU at 420,704 KiB peak RSS for both runs.
No cost qualification. The prior tuning stop remains in effect.

Of 48 additions, 42 passed the ancestry check. The verifier checked
blindness on all former tests, a nonzero error and independence from
the entire shorter preparation span. For each non-root parent it
blocked the parent's complex line as an installed preparation and
required the child to fall outside the alternative installed span.
Every ancestor had to pass. Maximum depth **two on completed devices**,
three on partial searches. These are dependencies in the installed
representation, not independent scientific methods.

Outside the contract the all-forward seven-cycle and extinction gave
the same 52 answers. Both were declared closed at rank one. The cycle
returned one on 0000000 where the model predicted zero. A finite
successful transcript cannot justify the support promise on its own.

I supplied the pooling operation, coefficient erasure, reverse
composition, projection test and search order. The learner selected
the actual experiments and grew the representation. It reused one
unchanged language across encounters. It did not yet revise that
language from a contradiction. The next question is whether the
learner can find the necessary cuts itself before buying another reading.
