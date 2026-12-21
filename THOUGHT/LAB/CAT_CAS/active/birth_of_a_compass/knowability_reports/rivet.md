# Rivet | What evidence makes a learned rule safe to reuse?

FRAME: readout
OFF-FRAME: complete prediction from anonymous machine checkpoints
CARRIER: catalytic_tape
REPRO: python3 -B audit_rivet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving the cost of certifying a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software services with a supplied checkpoint comparator

Research-Gate: diagnostic exact certificate theorem and single-pass falsifiers

[Goal](GROWTH_TEST.md) · [Glyph](glyph.md) · [Plan](RIVET_TEST.md) at 19c8f4226

**The price of ruling out every unseen state has a simple form.** If a
machine starts at one position, has A actions and N reachable raw states,
an exact certificate requires at least **1 + (A − 1)N successful state
comparisons**. Any finite number of ordinary readings and unsuccessful
comparisons leaves that minimum unchanged. All six cases attained the
corresponding bound. All three controls attained it too.

We changed the interface. Glyph received only acceptance bits. Here the
learner can also ask whether two experiments end in exactly the same
checkpoint. It never sees a checkpoint, its name or the number of states.
That extra sensor is supplied by the experimenter. Prediction means the
bit on every future finite expression, even after sensor access expires.

## A rule for deciding what evidence is missing

Assume deterministic total operations of known arities, at least one
constant and one positive arity, an arbitrary binary output on states
and an unknown finite number of states without an upper bound. Only these
promises apply. Consider every finite system consistent with the readings.

Draw one node for each distinct subexpression in the record. Write a row
for the operation and its input nodes giving the resulting node. Identify
nodes explicitly observed equal. Whenever two rows now have identical
operation and input classes, identify their outputs too. Repeat to
stability. Different recorded bits in one class, or a negative comparison
inside a class, invalidate the record under the assumptions.

* If a request follows known rows to a labeled class, its bit is forced.
  A forecast to the contrary can be repaired without another reading.
* If it ends in an unlabeled class, color that class either way. If a row
  is missing, direct every undefined row to a new absorbing state. Give
  that state either bit. Every existing receipt survives in both machines
  and the requested answer differs. A direct read suffices for that job.
* To certify **all** requests, every class must be labeled and every
  possible row present. Each class has a ground expression reaching it.
  A missing row therefore always supplies a concrete undecided question.

The checker implements this last test and produces rival completions on
deletion. The live learner uses the constructive direction. It generates
a row from known representatives and checks whether the result belongs
to an old class. Existing tests can rule out several candidates at once.
An equality permits substitution into later operations. If all candidates
are excluded, the result becomes a new representative and generates new
experiments. No one specifies a sequence of states to discover.

## Why the bound holds

Write F(n) for the number of operation rows on n classes. An operation of
arity d contributes n^d, including one for each constant. Let E and V be
the current numbers of rows and classes. Initially E − V is zero. Adding
a new syntactic node adds one of each. A positive comparison can raise
E − V by at most one. Each forced merge consumes a duplicate row. Erasing
a duplicate whose outputs already agree can only decrease the difference.
No other observation can increase it.

In any sufficient record E = F(V). Mapping the classes to the real
states is well defined by determinism. It reaches every real state by
induction on expressions, so V ≥ N. The function F(n) − n is
nondecreasing for positive n because one positive-arity operation alone
grows by at least one per step. This proves

    successful comparisons ≥ F(V) − V ≥ F(N) − N.

With one constant, one unary and one binary operation this is 1 + N².
A complete catalogue realizes the bound by keeping one representative
for each new result. Exactly N rows introduce states and every remaining
row takes one positive comparison. Finding the right comparisons may
also require many failed ones. At least N ordinary bit readings are
separately necessary since each class needs its own label.

**Deletion with full replanning.** From a record at the minimum remove
any k positive receipts. Every successful replacement certificate for
that same world needs at least k new positives, regardless of which
other measurements it buys. Reinstating the missing receipts suffices.
This is exact in hindsight. It gives neither their identities nor a
cheap online search. It also does not order them into a causal chain.

The premise matters. If a trusted external state bound is one, reading
the initial bit suffices for every word. Likewise, if one is told that
the terminal output is constant, unseen positions cannot change that
output. The last service really was silent, but the learner received
neither promise.

## What happened in the live run

|Service|Raw states|Distinct future behaviors|Positive minimum and actual|Failed comparisons|Output reads|All calls|
|---|---:|---:|---:|---:|---:|---:|
|UTF-16BE|50|5|251|2100|618|2969|
|UTF-8 with signature|8|4|41|27|62|130|
|Four days|15|15|226|679|410|1315|
|Five days|31|31|962|4802|2018|7782|
|Shifted five days|32|32|1025|2522|2942|6489|
|Silent four days|15|1|226|2580|241|3047|

The Python services expose six one-byte actions and the equality of
incremental decoder snapshots, with one absorbing failure state. The
terminal bit tests a final flush. The other services combine schedules
and shift them cyclically. Their common interface exposes arities only.
Every restored table was checked on every state and operation tuple,
including every reachable combination of arguments. The checker verified
that every state has a real recipe. Together these checks extend to
arbitrarily deep new expressions by induction. Each case starts with
fresh state names and only the context programs can transfer.

A test wraps a sample inside a known operation with the other slots
filled by learned preparations. The learner works backwards from
different outputs through rows it has already discovered. With at least
two exclusions guaranteed on either answer it uses a constructed test,
else it compares directly. We supplied that threshold, the representation,
the backward search and the order for processing new rows. The learner
selected the actual instruments, partners, tests and state inventory.

A five-day test needed depth four for a pair available at the time,
even granting all reachable partners to every shallower rival. The
shifted service used depth five but certified at most three by the
same check. These are measurement depths. No independent chain of
autonomous discoveries follows from them.

## Controls and costs

|Policy|Calls|Tree nodes executed|Learner CPU seconds|
|---|---:|---:|---:|
|Persistent|21732|468305|12.37|
|Cold on each handle|21732|468305|12.44|
|At most one layer|23788|530546|4.62|
|Bit then direct equality|31948|750083|0.29|

The persistent learner selected inherited programs 910 times on five
days and 1,675 times on shifted five days. **Erasing the bank reproduced
every actual sensor request and answer, in order.** No transfer benefit.
Direct comparison used only 119 calls on UTF-8 with signature against
130 for the learner and tied on the silent service. The direct routine
spent much less CPU overall. These observations are from one finite
diagnostic, with no combined price or speed claim.

The live tally includes 2,731 positive comparisons, 12,710 failed ones
and 6,291 terminal calls. The cache avoided 54 repeated terminal calls.
Inputs include every executed tree node even on repeated subtrees.
Each read restored its borrowed byte. Packet sizes spanned 2,217 to
17,470 bytes for the live arm. Serialization and reload took 0.071
process seconds across arms, checking 0.386, census 0.505 and archive
0.050. Peak RSS was 420,704 KiB on record and 79,448 KiB on replay.
Interpreter startup, Lean and hooks are separate. An initial run stopped
because I used the service index for the sole step of each fresh packet.
I changed only that index to zero before the checked recording. The
first service reproduced its counts and packet digest.

## Checks and limits

The census tried 79,158 sets of up to three positive comparisons on
13 terms through height two. Of these, 2,354 closed the operation table.
The inequality held throughout. A long equality of a source and its
17th successor also forced equality of their successors while costing
only one positive. Appending a redundant comparison never broke closure.
Deleting each of 226 positive receipts individually on the four-day
calendar gave 226 distinct disputed expressions. The checker evaluated
both completions on every retained receipt and the disputed answer.

[FormalGen](rivet_proof.py) rejected a weakened bound. Five [Lean
lemmas](Rivet.lean) verify counting for the abstract merge rules,
monotonicity, the resulting price, two possible colors of an escape and
propagation of a separating observation. Translating real receipts into
those rules and verifying the Python implementation remain separate.

[Learner](rivet.py) · [Checker](rivet_check.py) · [Driver](audit_rivet.py)
at ccd641dc4 · [Full record](rivet_stream.json) · [Final packet](rivet.holo)

```sh
python3 -B -W error audit_rivet.py check
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B rivet_proof.py
```

**Decision.** Close this diagnostic. The measured advantage of stored
programs vanished under replanning. The theorem identifies a harder
question. Can the learner discover a valid restriction on future behavior
that makes a cheaper certificate possible, and recognize when its evidence
does not justify that restriction? A finite history alone cannot certify
a universal law outside the observations it forces.
