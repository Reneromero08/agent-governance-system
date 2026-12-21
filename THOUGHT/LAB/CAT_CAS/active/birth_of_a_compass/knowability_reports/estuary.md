# Estuary | What five handoffs preserved

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B audit_estuary.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim

Research-Gate: diagnostic exact memory and information bounds, adversarial reconstruction

[Protocol](ESTUARY_TEST.md) 69c64a15e · [Run](audit_estuary.py) 70b861732 ·
[Ledger](estuary_stream.jsonl) · [Totals](estuary_summary.json) · [Archive](estuary.holo)

**Five consecutive handoffs in a fresh world each retained information
that no future experiment could recover from individual signal ranges.**
None changed the next choice in the paired test. A separate, post-run
counterexample shows when the same learner does need a relation to
choose its next experiment. A simpler analytic description also recovers
every boundary state. We have evidence of necessary information. The
experiment establishes zero irreplaceable inventions.

## What survived

A junction from [Atoll](atoll.md) has three mutually meeting sources.
Every pair shares exactly one station. The triple shares either zero
or one. A bank contains w independent junctions. The new instrument
selects a nonempty subset from each of two adjacent banks and reports
the sum of their triple signals. The older bank then vanishes forever.
The next menu is unavailable during selection. Only at the end does
the reference reveal every final signal. The external job is to certify
as many nonempty subset totals of the **initial** bank as possible,
returning the exact possibilities for every unresolved total.

The [observer](estuary.py) reconstructs possible (initial, current)
words from stored predicates. For every offered pool it asks how many
answers would become certain if the reference arrived immediately,
weighting each compatible triple of words equally. After the reply it
eliminates the old word. It tries projections from low arity upward,
retaining a predicate only when it excludes a spurious possibility.
It stops when the predicates together reproduce the exact relation.
The controller receives the decoded relation and the new menu. It
never receives prior logs or packet metadata as predictive features.
Reusable predicate definitions persist across episodes.

I supplied exact joins, elimination, the coordinate language, test order,
one-step score, tie rule and sensor menus. The learner generated the
predicates, their bindings and the actions. The controller can compute
the full relation in working memory. Its archive contains a growing
dictionary, which can itself reflect history. The tests below concern
the information in the decoded relation. They do not bound every
possible use of archive bytes.

## Frozen results

| Stream | Joint answers / possible | Fixed broad choice | Individual domains | Longest necessary run |
|---|---:|---:|---:|---:|
| All 256 width-two worlds | 512 / 768 | 312 | 192 | 1 |
| 24 fresh width-three | 53 / 168 | 21 | 13 | 5 |
| 24 fresh width-four | 15 / 360 | 2 | 0 | 3 |
| Forced balanced path | 1 / 15 | 1 | 0 | 64 |

All certify only unique answers. A flat relation and fresh compilation
reproduced every choice, with 581 answers out of 1,311. The fixed broad
policy had exact memory. The individual controller could freely replan
with its retained per-coordinate domains. It loses the initial versus
current identity already at the first handoff. These controls separate
memory and scheduling but cannot establish a benefit for this particular
encoding. The independent optimal planner used 1,049 states and matched
512 answers in aggregate over the exhaustive stream.

The forced path has only one action per step. Its 64 cuts are a control
against counting rounds as inventions. On all streams, **zero** certified
sibling cuts on solved goals changed the next choice. This concerns
siblings with the same individual ranges and same surviving bank. Other
responses did lead to different schedules.

### A concrete causal witness

In zero-based episode 260 the banks, encoded as bit masks, were
[4,1,7,2,3,2,2,4,3]. The first bank has one active junction. For the
first five cuts the [audit](estuary_limits.py) reconstructs these
alternative prefixes through the first surviving bank.

| Cut | Rival prefix | Rival initial total |
|---|---|---:|
| 1 | 0,1 | 0 |
| 2 | 3,4,7 | 2 |
| 3 | 0,7,3,2 | 0 |
| 4 | 0,7,3,7,3 | 0 |
| 5 | 0,7,3,7,1,2 | 0 |

Each row is a separate intervention. The prior replies agree up to
the indicated cut. That reply changes. The resulting individual domains
are identical. The surviving bank and every future bank are literally
identical. Any strategy starting from that coarsened state therefore
receives identical future data, even if allowed to inspect every future
bit for free. It cannot guarantee the initial total. This argument
conditions on the purchased prefix. It allows a different encoding of
the same information to succeed. [Replayed witnesses](estuary_limits.json)
cover 483 solved goal/cut pairs across the census, including the forced
control. These are not independent samples.

## When joint memory actually changes a decision

[Separate falsifier](estuary_switch.py), constructed after the main
null result. The policy stayed frozen. Use three banks of width four.
First pool positions 1 and 2 in both banks. Next offer exactly two
pools of five junctions, followed by the reference.

* Narrow reads the first middle position and all final positions.
* Wide reads all middle positions and the first final position.

Conditional totals over every one of the 4,096 three-bank histories
are below. Scores count answered questions, up to 15 per history.

| First count | Narrow | Wide | Chosen |
|---:|---:|---:|---|
| 0 | 768 | 768 | Wide |
| 1 | 768 | 512 | Narrow |
| 2 | 0 | 384 | Wide |
| 3 | 768 | 512 | Narrow |
| 4 | 768 | 768 | Wide |

Counts 1, 2 and 3 leave every bit individually free. A controller
seeing just these domains at the choice must use the same distribution
over pools on all three rows. Even restoring the first count afterward
gives at most 3,072 answers, versus 3,456 with joint memory. For example,
with initial mask 0 and middle mask 1, Narrow sees that the one active
member in the first count was in the middle. Wide cannot localize it.

Changing the initial mask to 1 gives the same middle bank and domains,
yet the choice reverses. One bit indicating count two suffices for this
choice alone. Relational information matters. The full predicate
library is unnecessary. Exhausting pool overlap sizes rules out such a
strict preference reversal at widths below four in this two-step game.
The first masks matter through their sizes, the next old mask through
its overlap and exclusive size. The terminal reference cancels the
last mask's contribution. This constructed test is no fresh effect estimate.

## The invariant behind the archive

Let S count the selected positions in the initial bank and T the last
selected positions in the current bank. All reachable relations after
the first reading are exactly representable by two masks, six integer
bounds and a sign.

    L ≤ S ≤ U       l ≤ T ≤ u       a ≤ S + eT ≤ b      e in {+1,−1}

The first reading gives an equality with e positive. For the next old
mask let V be its total. If the old masks share c positions, with
p and q positions exclusive to the previous and next mask, respectively,
then given their sizes the exact constraint is −q ≤ T−V ≤ p. The common
active count can be any integer from max(0,T−p,V−q) to min(c,T,V).
With new total Z and reply y, substitute V = y−Z. Thus T+Z lies between
y−q and y+p. For fixed S,Z the eliminated T must belong to three integer
intervals. Their pairwise overlap is sufficient for a common integer.
Comparing endpoints gives new individual bounds and a bound on S−eZ.
The sign flips on every handoff. Permutations inside each selected
group leave all compatible counts realizable.

[Six Lean lemmas](Estuary.lean) check the overlap, both elimination
directions, matched-mask substitutions and a projection obstruction.
[FormalGen](estuary_proof.py) rejects a changed sign. The reduction from
sets to counts, optimality argument and Python are outside the kernel.
The independent interval replay matched every one of 1,216 decoded
relations, including the final template dictionary applied to all old
bindings.

On a balanced full pool, sum w on 2w bits has every projection through
arity w full. Order w+1 suffices to forbid too many ones or zeros.
Adjacent sums w and w−1 already agree on every projection below w.
Even so, an explicit sum is short. On matched masks the previous total
follows by subtraction, so one running offset and sign suffice. The
fixed scalar check applied on 98 trajectories. This explains why a
large predicate arity alone says little about necessary storage.

### Why the small-game optimum generalizes

With unrestricted mixed menus, give the observer even the entire
second bank immediately after its first query. That tells it one count
on k initial positions. If the count is extreme, all 2^k−1 nonempty
subsets there are known. Otherwise only the whole selected total is
certain. Unselected initial bits are free forever. For independent
uniform banks the upper bound in expectation is 3 − 2^(2−k), maximized
at k=w. Using all initial positions then matching the incoming mask
at every step attains it by subtraction.

The frozen greedy score can tie this bound. At any step the previous
mask total T contains everything in the current bank relevant to initial
questions. Matching that mask preserves every answer obtainable with
an immediate reference. Another mask cannot add any and can tie in
the positive-weight score only by preserving each such answer.
Induction gives the bound for complete menus. The sampled menus need
not offer a matching mask.

## Cost and handoff

The 1,216 pools used 4,195 junctions, 33,560 tuples, 100,680 launches,
201,360 hops and 67,120 comparisons. Wire costs were 6,272 request,
2,853 response and 684 final reference bits, excluding menu delivery.
Both weaker controls used 109,800 launches. Flat and cold controls
replayed the same choices. Across 8,027 bindings the learner defined
79 templates, versus 1,276 when starting cold per episode. Both tested
36,502 projections. Cumulative .holo payload 2,261,511 bytes, peak
3,000 bytes. Flat logical masks totaled 90,112 bits before serialization.
The archive has substantial overhead.

Record CPU 2.86 seconds including live 0.274, archive 0.423, cold 0.200,
flat 0.405, controls 0.319, audit 1.199 and oracle 0.016. Peak process
420,704 KiB. Replay timings are descriptive. Counters crossed restored
nonzero byte loans. No speed or storage advantage claimed.

Stop this panel. A fresh test should ask whether the Compass can induce
the compact update from its own transitions, expose a case where that
update fails and choose a different experiment as a result. Separate
automatic changes of strategy from many uses of the same subtraction.

```sh
python3 -B -W error audit_estuary.py check
python3 -B -W error estuary_limits.py check
python3 -B -W error estuary_switch.py
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B estuary_proof.py
```
