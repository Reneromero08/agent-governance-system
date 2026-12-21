# Briar | When the best experiment leaves the natural trajectory

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_briar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic theorem and adversarial tests, no optimization claim

[Frozen question](BRIAR_TEST.md) · [Cedar](cedar.md) · [Method](briar.holo) · [Record](briar_stream.json)

**A method synthesized on at most three handles made 199 correct
forecasts on 19 unfamiliar processes through 128 handles.** Given the
prior log, every request used the minimum possible number of new
readings for an exact answer. That last claim is a post-run theorem.
One random request required leaving the ordinary trajectory to meet
this minimum.

The method tied a direct implementation on every query and cost more
CPU. The stress test forced 65 successive readings on a tight budget.
A single reusable procedure generated the sequence. No additional
irreplaceable autonomous inventions are established.

## The strongest transfer witness

At site 5, job 5, the process has 32 switches. Start with mask
46,170,129. Recording the unattended trajectory from scratch takes
eight readings, including a final confirmation. Starting with the
same evidence as the learner, an oracle that can pick **any subset**
of the actual trajectory with hindsight needs four. The learner
used three.

1. After two readings the ordinary next state is 1,274,393,683.
   Two earlier observations from job 1 guarantee that bits 9 and
   19 will also turn on eventually. Bit numbering starts at zero.
2. The learner turns both on immediately and tries 1,274,918,483.
   No natural trajectory in this site's request stream visits that
   setting. The response includes bit 11 one step earlier.
3. Job 4 now supplies a sequence of further consequences, and job 2
   already confirmed the final state 4,227,858,431 is stable.
   No further experiment is needed.

The [post-run audit](briar_minimum.py) replays all 16 subsets of
earlier jobs. Costs below are additional readings for job 5. The
last column rebuilds preceding jobs with the same learner policy,
allowing their measurements to change.

| Retained jobs | Keep original readings | Rebuild earlier work |
|---|---:|---:|
| None | 8 | 8 |
| 1 | 8 | 8 |
| 2 | 6 | 6 |
| 4 | 5 | 4 |
| 1 and 4 | 4 | 3 |
| 2 and 4 | 4 | 4 |
| 1, 2 and 4 | 3 | 3 |
| All four | 3 | 3 |

Job 1 alone changed the experiment but saved nothing. Its advantage
appeared with job 4. Deleting job 2 makes its old contribution look
indispensable if we freeze later logs. Replanning job 4 buys one
more reading and replaces that contribution. The cheaper fifth job
does not repay the full cost of earlier work by itself. Rebuilding
jobs 1, 4 and 5 costs 5 + 7 + 3 readings. The earlier jobs had their
own external requests. This is a selected witness, not an estimate
of how often such savings occur.

## What the Compass figured out

A query starts a process at any set X and reports one step F(X).
It preserves inclusion and never removes an active handle. The user
needs the terminal set from a given seed. Each request arrives only
after the previous forecast. No exposure to the hidden rules, pairs,
choice order, future requests or scores. The same controller is
reloaded after every request. Only the policy survives a site change.

We supplied this contract, the universe of small processes, a grammar
of set operations, an objective of tight lower and upper forecasts,
the option to iterate and a strict descent requirement. We supplied
neither a query sequence nor the rule for selecting the next state.
The [school](briar_school.py) labeled synthetic histories by retaining
every compatible process. It inferred two guarded truth tables, two
combiners, how long to run them, a probe and a progress measure.
The [deployed program](briar.py) has no access to that census.

| Handles | Processes | Distinct surviving families | Empty-start minimax |
|---:|---:|---:|---:|
| 1 | 2 | 3 | 1 |
| 2 | 9 | 24 | 2 |
| 3 | 216 | 1,392 | 3 |

For a receipt A giving B, the recovered single-step lower prediction
is X with B added if A is contained in X. Combine by union. The
upper prediction is B if X is contained in A, otherwise everything.
Combine by intersection. Both predictions must run to stability.
For example, observing empty to 1 fixes the next state, yet tables
[1,1,3,3] and [1,3,3,3] settle at 1 and 3 respectively.

Of 16 probe programs times 81 progress measures, **one pair** survived
3,040 unsettled cases and 7,942 outgoing replies. Query the settled
lower prediction. Count the bits on which the two forecasts differ.
Erasing the method and resynthesizing it returned the same program.

## Why this is an exact description of ignorance

For a consistent log, write L and U for the synthesized one-step
maps. Both preserve inclusion, grow and reproduce all receipts.
Every compatible F lies between them, since each comparable receipt
bounds F directly. Iterating from the seed s therefore gives attainable
extremes l and h for the terminal answer. There is no assumption that
every intermediate answer occurs. If l differs from h, the learner
can exhibit two legal processes with different outcomes.

Query l. If the reply is l, every remaining process must settle there.
Otherwise all remaining terminal sets contain the strictly larger
reply. The upper estimate cannot grow as new evidence comes in.
Hence at most n paid probes on n switches. This proof covers any
consistent initial transcript. A broken promise defeats it. On
the extensive but nonmonotone table [1,1,2,3], after settling seed
0, the learner predicts 3 from seed 2 with no new readings. Truth is 2.

## Why no planner can use fewer new readings for this request

This deduction followed the frozen run. Fix the real F, the same
starting receipts and the true terminal set Z. For each actual query T
strictly below Z, make an alternative process. On inputs X inside T,
intersect F(X) with T. Elsewhere leave F alone. This alternative grows,
preserves inclusion and respects the initial receipts because T is a
fixed point of the current lower map. It traps s inside T. Any exact
certificate must therefore include at least one query from this set

    E(T) = { X contained in T with F(X) not contained in T }.

For an earlier T and later V, F(T) lies inside V. Every X inside T
has F(X) inside V. So E(T) and E(V) are disjoint. No adaptive
substitution can cover two of these obligations at once.

If the learner also queries Z to confirm stability, then the current
upper one-step map at Z exceeds Z. Otherwise its terminal prediction
from s could not exceed Z. Choose an extra bit there. Add it to every
response on inputs containing Z. This legal alternative preserves
prior evidence and cannot stop at Z. Only a query containing Z can
distinguish it. None of the earlier escape groups contain such a
query. The learner pays exactly once per obligation. This is an
instance minimum even against a planner allowed to select an exact
certificate with hindsight.

The independent [cost check](briar_minimum.py) tested every ordering
via dynamic programming for 97,256 process, history and seed triples
through three handles, and checked the disjoint groups for all fresh
requests. On the 12 random sites there were 646 escape tests and 74
stop confirmations. Removing one reading from a complete site log,
future included, left an ambiguous job in 615 of 720 cases. Later
answers can replace earlier ones. Two of six off-trajectory readings
survived that deletion test. Only one of six beat the best possible
on-trajectory certificate, by one reading.

**The lifetime problem remains open.** On two handles with F constantly
full, requesting seed 1 then seed 0 costs the learned method two
readings. Asking 0 first would settle both with one. But on identity,
testing 0 first would waste a reading for seed 1. Testing 1 is necessary
there because its reply alone can change from 1 to 3. Local optimality
leaves a choice about investing in future evidence.

## Stress test and the price of faster feedback

In each of d ordered pairs there is one secret choice. Starting from
empty, add the next missing choice. An opposite bit at or before that
position triggers all bits. The complete clean path stays put.
Monotonicity holds because a superset preserves any triggered conflict,
and otherwise contains or receives the previous next choice.

Every exact solver for the broad contract must read every clean
prefix, including the last. A proper prefix can be changed to stop
there alone. Every strict subset already replies within it. The
terminal prefix can instead be changed to full, since every strict
superset triggers a conflict. The [checker](briar_check.py) verifies
these twins literally through four pairs. The learner spent d+1
readings on each stress case.

The frozen stream records a coarse batch lower bound from counting
missing patterns. The sharper [post-run analysis](briar_rounds.py)
below grants the planner public pair groupings in order, without
orientations, and requires certificates against all extensive monotone
maps. Cost is worst case on the stress family only. A planner may
need a fallback on other processes. Giving away the grouping makes
the lower bound apply also without that information. The matching
upper bound uses the grouping.

| Pairs | Reading budget | Minimum batches | Readings sufficient | Minimum cost one batch faster |
|---:|---:|---:|---:|---:|
| 64 | 65 | 65 | 65 | 66 |
| 64 | 130 | 22 | 129 | 137 |
| 64 | 16,384 | 6 | 6,193 | 24,623 |

Represent a speculative batch as nodes in a binary tree of prefixes.
Any other query is equivalent on this family to at most one node.
Read its initial sequence of singly occupied pairs. At a first double
the reply is always full. At a first empty pair a prefix query reveals
either conflict or exactly the next bit, enough to simulate the
original response. Off-tree probes cannot pay for a required prefix.

Count waste above the h required prefixes still ahead. At each fork in
a batch keep the child with fewer queried nodes below it, until none
remain. If this consumes k levels, at least one queried node survived
to level k−1. Working backward doubles the population at each fork.
At least 2^(k−1)−1 queries were in discarded siblings and are wasted.
Earlier batches leave no queried descendants in the retained subtree.
In the last batch all possible remaining prefixes must be covered,
wasting 2^h−1−h. Ending early still owes all skipped ancestors.

These bounds match. In a nonfinal batch ask all 2^(k−1) guesses at
depth k−1. Exactly one avoids conflict. Its reply gives the next
prefix. Record omitted ancestors for confirmation in the last batch
alongside the whole remaining subtree. Confirm the trajectory before
accepting. For h positive and r batches available the minimum extra
cost obeys

    W(0,r) = 0
    W(h,1) = 2^h − 1 − h
    W(h,r) = min over 1 ≤ k ≤ h of 2^(k−1) − 1 + W(h−k,r−1).

This is a worst-case guarantee. Guesses may be lucky on one path.
All first batches were enumerated independently for two-round problems
through three pairs, including 32,768 batches at three. The construction
was checked for every orientation and round count through eight pairs
and all reported budgets on the saved stresses. The frozen simpler
parallel control takes 33, 22 or 17 batches at 97, 150 or 241 readings
respectively on 64 pairs.

## Full costs and replay

| Arm | Random calls | Stress calls | Total wire bits | Cache hits | CPU s |
|---|---:|---:|---:|---:|---:|
| Learned | 720 | 134 | 126,080 | 0 | 1.133 |
| Direct bounds | 720 | 134 | 126,080 | 0 | 0.044 |
| Literal simulation | 877 | 134 | 145,136 | 111 | 0.016 |
| Forget each job | 988 | 134 | 155,232 | 0 | 0.600 |

All four succeeded on 192 random requests and seven stresses. Each
call transmits two n-bit sets. Each paid reading disturbed and
restored a borrowed buffer, with a high bit for nonzero disturbance.
Sixteen random requests needed no new live call. The nominal savings
are in observations, with substantial interpreter overhead. Controller
synthesis cost 0.400 CPU s plus 0.386 for cold replay. A 1,610-byte
policy and subsequent state transfers totaled 7,226,974 bytes across
219 .holo serializations and reloads. Archival took 0.422 CPU s,
in-run checks 0.445. The full record pass took 3.46 CPU s after imports.
Reported process peak RSS was 420,704 KiB on record and 43,052 KiB
on replay. These are process high-water marks, not incremental learner
memory. The deterministic record excludes timings.

Run beside this report with assertions enabled.

    python3 -B audit_briar.py check
    python3 -B briar_minimum.py
    python3 -B briar_rounds.py
    "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B briar_proof.py

[Protocol](BRIAR_TEST.md) f67df5d98 · [Code](audit_briar.py) 968e12acf.
[Lean](Briar.lean) and [FormalGen](briar_proof.py) verify ten supporting
lemmas including attainable bounds, the probe dichotomy, clipping,
disjointness, terminal extension and counting. The full synthesis,
finite stabilization, batch game, application of these lemmas and
Python execution are not kernel proofs. No hardware dependency.

Next investigate how a persistent learner generates its own
experiments for future use when several equally good current proofs
would teach different things. Hold the present job's minimum cost
fixed and allow a direct alternative to replan all later work.
