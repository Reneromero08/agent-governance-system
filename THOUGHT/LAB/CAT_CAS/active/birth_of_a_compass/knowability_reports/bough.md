# A perfect route finder can have no alarm for a broken rule

FRAME: readout
OFF-FRAME: adaptive diagnosis on anonymous directory services
CARRIER: catalytic_tape
REPRO: python3 -B audit_bough.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring which earlier answers have to generate new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim

Research-Gate: diagnostic exact feedback, hidden failure and certificate cost

[Persistent goal](GROWTH_TEST.md) · [Frozen test](BOUGH_TEST.md) e9b006c47
· [Learner](bough.py) and [grader](audit_bough.py) 7c8ed3f21
· [Ledger](bough_stream.jsonl) · [Restored packet](bough.holo)
· [Independent checks](bough_limits.py) · [Lean](Bough.lean) · [FormalGen](bough_proof.py)

The Compass learned four little route machines. It answered all **16,640**
orders within their contract. One extra service contributed **4,160 errors
in 4,160 orders**. Its calibration was byte-identical in the reference
trace to the simplest working service. It broke the promised state bound.

The important distinction for the moonshot is between **feedback depth**
and **discovery depth**. At 96 binary questions, perfect performance on
all possible depth-96 targets requires 96 rounds, hence 95 feedback
boundaries. A single fixed branching procedure and at most four learned
states suffice. The experiment establishes no chain of 95 new capabilities.
It also explains why a learner can become very good at acting while
remaining unable to detect a false premise.

## What the controller actually learned

The target is a printed route. The sole question is whether a literal
string occurs as an initial segment ending on a complete boundary. In
each state two prefix-free labels of one or two letters are possible.
The controller gets the alphabet abc, these promises, a cap of four states
and shuffled depth-seven references. I supplied the search for continuation
classes, the state bound, a two-way descent procedure and the fixtures.
The code infers the labels, which histories to separate, the separating
continuations and the transitions. It stores one machine per service
handle in a growing packet. Transfer means new routes and depths within
that service. It never had to infer a different service from its neighbor.

On service 3, the histories empty, b and bb give the same next choices,
ac and b. A further b is possible from empty but the three-letter test
bbb fails from b. The one-step view gives two classes. Looking two steps
ahead gives three. Three steps expose the fourth. A lookup restricted
to recent endings fails because an arbitrarily long run of the same
local loop can follow different histories.

For each reference subset, try extensions shortest first. A longer label
that starts with an already discovered label is excluded. Without this,
a two-step success could be mistaken for a single segment. Each positive
row is removed from the remaining alternatives. Compare the labeled
subtrees at depth h. Starting with one class at h = 0, each strict
refinement adds a class. Agreement for two consecutive partitions persists
because the next partition depends only on menus and successor classes.
Therefore depth three suffices under the cap. Four distinct views also
certify closure early. Every reachable state has a shortest path of at
most three segments. Its successor and three more segments fit in seven.
The grader separately traversed the product of the learned and real
machines and checked every separating witness. This proves behavior at
all depths for the four actual fixtures, beyond the sampled long orders.

## Frozen outcomes

Each row uses all 4,096 orders at depth 12, then 64 independent depth-96
orders. The suffix comparator uses the same bought menus and predicts
by the most frequent menu at the longest matching segment suffix.
Fixed repeats the first menu. Direct knows the true machine.

| Service | Reference calls | Model bytes | Live 12 | Suffix 12 | Fixed 12 | Live 96 | Suffix 96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| One state | 3072 | 20 | 4096 | 4096 | 4096 | 64 | 64 |
| Four menus | 2244 | 78 | 4096 | 0 | 2 | 64 | 0 |
| Two menus | 3190 | 77 | 4096 | 668 | 33 | 64 | 0 |
| Delayed distinction | 3226 | 77 | 4096 | 2070 | 879 | 64 | 0 |
| Beyond cap | 3072 | 20 | 0 | 0 | 0 | 0 | 0 |

The first four required 11,732 calibration questions with 55,729 input
bytes, plus the supplied reference rack. For the fifth add 3,072 and
15,744 bytes. The learner and informed descent produced identical target
traces in contract. Three four-state services use the same underlying
stay-or-advance cycle with different menus. This is limited diversity.

| In-contract target totals | Correct | Calls | Rounds | Input bytes | Output bytes |
|---|---:|---:|---:|---:|---:|
| Live or informed descent | 16640 | 221184 | 221184 | 3822325 | 337171 |
| Suffix | 6898 | 221184 | 221184 | 3814129 | 338184 |
| Fixed | 5074 | 221184 | 221184 | 3248090 | 277769 |
| Informed, one less round | 12478 | 221184 | 204544 | 3768928 | 329305 |
| Informed, one extra probe | 16640 | 237824 | 204544 | 3895121 | 337171 |

The two informed batching controls use the true machine even on the
fifth device. The 75% ceiling below is for uniform orders, not a hard
limit on each sample of 64. The complete depth-12 runs gave exactly
3,072 per service with one fewer round. Model sizes are serialized
bytes. Suffix memories used 2,108, 779, 1,704, 3,876 and 2,108 bytes.
The final packet including history and restoration used 3,009 bytes.
The ledger also gives the uncompressed menu bytes and cache entry counts.
Clean working storage includes the support sets, views, replies, history
and reference generation. No peak RAM or generation-cost advantage
is claimed. Full recording took 2.79 process seconds here, including
0.021 learning, 0.0066 packet transfer, 0.00012 graph verification,
0.37 live target evaluation, 0.82 suffix, 0.38 fixed, 0.38 direct,
0.39 short and 0.41 extra. Evaluation includes generating routes and
checking the two-byte borrowed tape after every answer. These are
observations, not timing qualifications.

## A lower bound against any competing controller

Two positive sets are disjoint or nested. Intersecting them with the
surviving targets preserves this property. For k simultaneous questions,
the smallest positive set determines the entire answer pattern. Include
one case for no hit. There are therefore at most k+1 patterns even with
the complete grammar and arbitrary computation. Coordinate probes would
break this argument. All d coordinates can identify a binary string in
one batch if that interface is offered.

At d questions, any batch of k at least two loses at least a quarter
of the possible transcripts since 4(k+1) is at most 3 times 2^k.
More explicitly, the capacity bound for q questions and r rounds is
the maximum of (k+1) times the bound at (q-k,r-1), starting at one
when either resource is zero. This allows each adaptive child to use
the full remaining budget. With d questions and d-1 rounds, any
maximizing product either leaves a question unused or includes a
multi-question batch. Thus at most three quarters can be correct
under uniform targets, also after averaging over random seeds.
Query two of four grandchildren, descend in a third on double miss,
and attain this bound. Query three to recover full coverage with d+1
questions. The recurrence also rules out saving two rounds for that
price through d = 96.

## Why it can fail silently

A deterministic perfect policy on 2^d targets with at most d binary
answers must fill every transcript. Pad short paths if necessary.
Any alarm on one possible transcript would fire on a valid case too.
This is a single-order statement with no external channel.

The post-score audit reconstructed the depth-12 traces independently.
The broken fixture produced 384 distinct traces. I first expected 128.
The string bac can mean b then ac, or ba then c. A success can recur
even after the first misinterpretation. Under uniform sampling this
frequency change is detectable across orders.

A stronger counterexample defeats even a distribution monitor. On the
one-state service replace the **last** unqueried b with c while keeping
the queried ac. For every target the replies and the submitted guess
are identical to the good run. Exactly 2,048 of 4,096 answers are wrong.
Even the digest of the full trace matches. Both examples relax the
state bound. Neither changes the scored controller.

## The price of checking the result without trusting the model

I derived this after scoring. The Compass has yet to invent the test.
Keep only the literal boundary semantics, nonempty segments over abc
of length at most two and a finite route. A proposed word w is the
terminal route exactly when it is accepted and all twelve possible
one-segment extensions fail. Any proper prefix has an actual next segment.
This gives an independent audit in **one batch of 13**, regardless of
the number of states. A single successful check of w can still mean
an intermediate stop.

Thirteen is sharp in the worst case for an audit **after this descent**
at d at least 20. Consider the all-miss run that inferred b at every
step and correctly printed w = b^d. For each j from 8 through d-1,
merge segments j and j+1 into bb and append any legal segment s to keep
depth d. The only changed answers are the missing b^j and the added
w+s. The first seven layers and every original miss agree. Each altered
path can be completed with prefix-free siblings using an unconstrained
finite number of states. To exclude every pair (j,s) on the correct
path, an adaptive verifier must test every merge position or every
extension. Otherwise the two omitted endpoints name a surviving alternative.
This costs at least twelve. Replacing the last b with c also preserves
all previous misses and is invisible on both sets of probes. That costs
at least one more. No general lower bound for a redesigned joint search
and audit is implied.

## Replay and next criterion

Run beside this report with assertions enabled and the Lab Python dependencies.

```sh
python3 -B -W error audit_bough.py check
python3 -B -W error bough_limits.py
python3 -B bough_proof.py
```

FormalGen locked the statements and rejected an altered constant. Lean
checked the minimal positive representative, the batch inequality and
the no-alarm lemma under full transcript occupancy. The tree model,
state refinement argument, ceiling recurrence and 13-probe proof are
separate mathematical and executable checks.

The next meaningful test is whether the learner can construct a rival
explanation that agrees with its own successes and use the disagreement
to invent an external check **before** a failure is labeled. Providing
the 13 probes directly would skip the discovery. Longer routes alone
would only repeat the same decision.
