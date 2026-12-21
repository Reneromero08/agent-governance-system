# Glyph | When a prediction error creates a new test

FRAME: readout
OFF-FRAME: prediction on an opaque strict text decoding service
CARRIER: catalytic_tape
REPRO: python3 -B audit_glyph.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating reusable tests from paid corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model, no hardware claim

Research-Gate: diagnostic loss in compass-counterfactual/021 and post-run information bound

[Goal](GROWTH_TEST.md) · [Protocol](GLYPH_TEST.md) at 18009146d ·
[Plan](../../../../_research/gates/compass-counterfactual/021.plan.json) ·
[Result](../../../../_research/gates/compass-counterfactual/021.result.json) ·
[Cost ledger](glyph_pairs.json)

**Stop local tuning.** The recursive learner lost by 64 units to direct
localization. It also built a three-link sequence of tests on its own.
Only one link at a time met the stronger necessity test. A separate
failure survived every alternative, even after pooling their evidence.

## One learner, no staged assignments

A fixed interface routes by the first letter to one of CPython's ASCII,
UTF-8, UTF-16LE and Shift JIS decoders. The agent sees a single alphabet
of 16 bytes and acceptance outcomes. No route, decoder identity, internal
state, position of failure or state bound. Traffic is synthetic. The
software being predicted is real. This is a restricted alphabet and
interface, with no claim for arbitrary text.

I supplied the learning rule, the cache, the tree of binary tests, default
choices for unpaid transitions and a unit price. The learner generated
experiments, witnesses, splits, their timing and its final recognizer.
A wrong forecast triggers an audit of the predicted path. If a prefix
and its representative still agree, but appending byte x sends them to
different leaves, some existing test e separates their successors.
Install x followed by e as a new test of the original histories.
Each certified split exposes a different future behavior, so the number
of representatives cannot exceed the number of distinct true behaviors.

In zero-based live requests 7, 34, 1731 and 48306 the resulting tests were
the empty suffix, A0, 90 A0 and 90 90 A0 in hex. No one gave the learner
those strings. It installed 14 splits using 12 distinct suffixes.
Twelve splits used a shortest distinguishing continuation. Only five
edges met the stronger condition that every shortest first step forces
the same unique remaining test. No two such edges formed a consecutive
chain. The first edge can have a trivially unique empty remainder.
These are structural observations. **No new sequence of independently
necessary autonomous capabilities is established.**

## The price of correction

Each arm pays for 65,536 live outcomes, extra probes and all forecast
mistakes, including 8,192 longer offline requests. The offline labels
never reach the learner. Seeded arms pay for the empty word. Passive
uses no further purchases. Literal memory has no seed. Every physical
bit here goes through a nonzero restored software loan. The independent
polarity twin matched the entire recursive record.

|Policy|Extra calls|Live mistakes|Offline mistakes|Total units|Input bytes|States|
|---|---:|---:|---:|---:|---:|---:|
|Recursive on demand|968|163|1|66,668|332,097|15|
|Direct bisection|909|159|0|66,604|331,810|15|
|Eager closure|1,259|12|0|66,807|333,938|15|
|Passive|1|21,267|3,630|90,434|327,519|3|
|Literal memory|0|5,315|231|71,082|327,519|1|

The direct solver bisected a failed word where substituting a predicted
representative changed the answer and installed the literal remaining
tail. It bought 59 fewer probes and made five fewer total mistakes than
recursive synthesis. Repricing either positively cannot reverse that
comparison. Passive repaired only when every required reading was already
available. It could be worse than remembering exact repeats.

The recursive machine used 1,419,294 discrimination lookups and retained
47,675 known words with 296,836 key bytes before serialization. Its
[2,170-byte packet](glyph.holo) contains the compiled machine and alphabet.
Replaying the experiment took about 0.38 process CPU seconds for the
recursive live loop, 0.004 for serialization and restoration, 0.007 for
deployment and 0.076 for its checks. Setup took 0.11, archive 0.012 and
the other five live loops together about 1.55 seconds. Peak RSS including
the Python runtime was 53,404 KiB on replay and 420,704 KiB on initial
record. The difference was not investigated. Offline analysis and Lean are
separate. No runtime or memory advantage is inferred.

## Two different failures

The checker traversed 330 reachable incremental decoder snapshots,
including start and failure, and reduced them to 16 distinct future
behaviors. It checked every reachable pair of reference and learner
states on every letter, with termination at each pair. The state
interface is assumed faithful. One-shot decoding independently agreed
on every purchased and traffic word.

1. The frozen recursive machine contradicted 25 different training
   strings whose labels it already possessed. Direct contradicted 13
   and one of its bought readings. Caching hid errors in model
   consolidation. Both have a shortest counterexample 41 F0 90 A0 80.
2. The eager machine fit every complete word in the pooled record,
   **57,346 distinct inputs**, including all arms' extra probes and
   the longer deployment. Its shortest error is 41 F4 80 80 80. It
   rejects a word the actual service accepts. The other two active
   learners also lacked precisely the corresponding representative.

The initial 41 selects UTF-8. The live stream reached the eager
machine's mistaken F4 edge 1,142 times. On 59 occasions the next byte
was 80. None of those requests ended in a way that revealed the missing
state. Perfect replay and exposure to the decisive prefix both failed
as tests of completeness.

## How much evidence could rule out a hidden exit?

This is an analyst's post-run falsifier, outside the learner. Align each
eager representative with its actual behavior. All outputs and all but
one transition match. There is a rejecting sink. Redirect state 5's F4
edge from that sink to a new rejecting state. Only 80 leaves the new
state for a live old state, number 14. Every other letter sends it to
the sink. The resulting machine agrees with the real service on the
entire restricted language by product traversal.

Now consider any live-to-sink edge and a following letter. Change that
one edge in the same way, with any old nonsink destination on the
chosen letter. An input can refute such an alternative only at its
**first** entry to the original sink, followed immediately by that
letter. Thus every word challenges at most one edge and letter pair,
even if it would later visit the new state repeatedly.

There are 109 edges times 16 letters, giving 1,744 pairs. The pool
touched 1,658. On 1,694 pairs some alternative still agrees with all
evidence, totaling 11,390 surviving parameter choices. For each survivor
the checker constructs a distinguishing word by reaching the edge,
taking the designated letter and using an accepting continuation from
the chosen destination. A shortest old accepting continuation never
passes through the old sink. Multiple parameter choices might denote
the same language within one pair.

**At least 1,694 additional words** are required in the worst case to
certify the eager machine against these alternatives after that pooled
history. Follow the policy on the base machine. If a pair is missing,
a survivor would have produced every answer on that same adaptive
path. Even fixing the destination to state 14 leaves 1,326 possibilities
on distinct pairs. This bound concerns black-box certification on the
base path. It does not price finding the actual error given privileged
knowledge of UTF-8, and it does not require that many words to refute
the base on a lucky path.

## A way to generate the next question

If an external promise bounds the true state count to at most one more
than the number of proven distinct representatives, a finite test exists.
Every reachable state is represented or is one step from a representative.
Indeed the first step escaping the set reaches the only possible outsider.
For every representative and one-step extension check its output, classify
it by the learned tests and compare the class of each successor with the
predicted transition. If these agree throughout and the start agrees,
induction gives correct predictions for every word. A disagreement
supplies material for another split. An unknown state bound leaves that
certificate unavailable.

[FormalGen](glyph_proof.py) rejected a weakened conclusion and the kernel
checked [five Lean lemmas](Glyph.lean) on prefixing a test, coverage,
classification under the transition check, missing evidence and counting.
The decoder interface, exclusivity argument for sink entry, adaptive path
argument and numerical census are separate from those lemmas.

**Next question.** Can the learner extract an enforceable bound or find
a different observable from the system itself when further accept/reject
tests are too expensive? Preserve the distinction between a contradiction
already in memory and a real ambiguity. No more tuning on this stream.

## Replay

[Learner](glyph.py) · [Driver](audit_glyph.py) · [Reference and checker](glyph_check.py)
at a2258b50d · [Stream](glyph_stream.json) · [Exit audit](glyph_exit.py) ·
[Survivors](glyph_exit.json)

```sh
python3 -B -W error audit_glyph.py check
python3 -B -W error glyph_exit.py check
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B glyph_proof.py
```
