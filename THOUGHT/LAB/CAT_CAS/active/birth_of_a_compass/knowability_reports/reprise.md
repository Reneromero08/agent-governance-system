# When can feedback save an experiment?

FRAME: readout
OFF-FRAME: identifying an original state from destructive experiments
CARRIER: catalytic_tape
REPRO: python3 -B audit_reprise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning observational partitions into new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim

Research-Gate: diagnostic registered stop with an exact counterfamily after scoring

[Moonshot](GROWTH_TEST.md) · [Protocol](REPRISE_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/010.plan.json)
ee02601bc · [Learner](reprise.py) and [grader](audit_reprise.py) 73e3b0842
· [Ledger](reprise_stream.jsonl) · [Packet](reprise.holo) · [Pairs](reprise_pairs.json)
· [Result](../../../../_research/gates/compass-counterfactual/010.result.json)

**Stop this proposal.** The Compass correctly identified 624 of 624
possible original states across 72 previously unseen machines. It built
tests that distinguished more than the obvious pairwise tests. Yet on
every machine an optimal fixed plan matched its worst-case consumption
of fresh copies. Remembering earlier test strings also increased
calibration from 10,912 to 27,151 calls.

There was a trap in the interpretation. On eleven first experiments
the second experiment really did need to depend on the result.
Every one of those machines also had a different first experiment
that avoided the need. A strategy can create its own need for feedback.

## What changed inside the learner

Each device has buttons, a binary lamp and a public upper bound on the
number of states. A home preparation takes an action word. One question
asks if a literal occurs anywhere in the resulting lamp log, including
the initial lamp. No state label, machine table or simulator is given.

At home the learner used the [Afterword](afterword.md) check on a
one-bit record. Once a prefix trace is known, appending a single bit
to that trace gives a conjecture as long as the new log. A positive
confirms every bit. A negative determines the last bit because the
prefix is certain. This latter shortcut was supplied by the coordinator.
The initial one-bit question alone would also have sufficed at home.

The learner proposes that two paths reach the same state when they
agree on its present tests. It tries to break those identifications.
A failed merger generates a new distinguishing continuation. This
changes the state partition and the set of paths available to test.
A prior list of at most 16 strings can suggest challenges. No earlier
response is accepted on another machine. Of 370 new continuations, 301
were found via prior suggestions. Their frequency was misleading.
Carrying them increased calls on 68 machines, tied on one and reduced
calls on three. The high expense of confirming long prefixes was real.

The evidence checker reconstructs every observed terminal bit, distinct
representative and outgoing transition from paid questions. At the state
bound, each signature has exactly one possible physical state. A second
check verified the bijection and transition table directly. The constant
negative control withheld certification after 512 calls.

Deployment has a different cost. Each experiment consumes a fresh copy
of the **same unknown original**. The learner commits the button word
before seeing the log. It can then query the sealed log by substring
membership. It chooses questions splitting the remaining predicted logs.
The complete trace is always a legal literal, so all different traces
can be separated. The requested answer is a word from home reaching the
original state. All orders start again with no prior order's answers.

## A generator with a finite stopping proof

Let P(w) group original states with identical lamp histories under w.
Prepending button a gives

    P(aw) = initial lamp partition intersected with the pullback of P(w) by a.

In plain language the initial lamps must agree and the two successors
must still be tied under w. If one test refines another, prepending the
same button preserves that relation. Keep a realizing word per surviving
partition and remove those refined by a stronger one. Once every
one-button prepend is covered, induction covers arbitrary finite words.
This preserves the copy optimum. It can discard a shorter word.

The learner formed 1,115 distinct partitions during pruned construction
and retained 212. A separate enumeration using canonical class labels
found 1,801 attainable partitions before pruning and exactly the same
maximal sets. For a set of surviving originals, try each splitting
experiment, keep the largest continuation cost over its blocks, add
one and take the smallest result. Singletons cost zero. The fixed
alternative covers all pairs with the fewest partitions. The second
alternative plans adaptively with just the first shortest separator for
each pair. All use the same learned machines.

I supplied calibration, the pullback algebra, pruning, planning recursion
and resource objective. The Compass constructed the concrete state
distinctions, experiments, policies, literal questions and answers.
No midstream stage changes, weight edits or EIGEN_BUDDY revisions.

## Registered costs

| Group of 24 | Live | Best fixed | Adaptive pair tests | Warm calibration | Cold calibration |
|---|---:|---:|---:|---:|---:|
| Eight states, one lit | 48 | 48 | 65 | 8154 | 3378 |
| Nine states, four lit | 42 | 42 | 49 | 4587 | 1797 |
| Nine states, three actions | 41 | 41 | 69 | 14410 | 5737 |
| **Total** | **131** | **131** | **183** | **27151** | **10912** |

The first three numerical columns sum worst-case copies per machine.
Thirteen machines needed one copy, 59 needed two. Pair tests cost more
on 43. The precommitted plan matched every optimum. The registered
minimum of two copies per group was missed in all groups. Complementing
the lamp never changed the optimum. No cap failure.

| All 624 orders | Copies consumed | Commands | Literal reads | Literal characters | Answer characters |
|---|---:|---:|---:|---:|---:|
| Live | 856 | 3751 | 2025 | 4766 | 1287 |
| Fixed | 821 | 3821 | 2009 | 4945 | 1287 |
| Pair | 1289 | 2527 | 2143 | 3131 | 1287 |

The fixed list can end early when the answer is unique. Live ties
were resolved by script length and lexical order, without optimizing
the mean. Calibration used 181,382 commands and 208,563 literal
characters with memory, versus 59,476 and 70,418 without it.
The borrowed two bytes were checked after execution and every read.
The final packet used 22,432 bytes including history. The raw ledger
used 952,330 bytes. Clean workspace also includes the model, prefixes,
partitions, subset plans and verification data. Peak heap was not
measured. The recording took 0.76 process seconds, including 0.113 for
fixtures and learning, 0.030 verification, 0.009 compilation, 0.021
alternatives, 0.131 all deployments, 0.174 closure and cuts, and
0.204 controls. The rest includes serialization and packet handling.

## Which dependencies survived?

There were 364 nonempty suffix removals on a longest deployed derivation
per machine, with full replanning. Removing just the induced partition
raised the minimum on 18 cuts. The longest consecutive run of such
losses was **one**. Banning all derivations passing through that partition
raised the price on 62 cuts, longest run five. This stronger restriction
can disable the construction language itself. It overstates independent
discovery. The longest deployed script had nine buttons. Neither length
nine nor construction loss five establishes that many necessary learned
capabilities. A value of 100 in the removal ledger denotes impossibility.

## Why the opening matters

For each possible first answer list all second experiments that separate
every remaining pair. If each list is nonempty, feedback can finish on
a second copy. If the lists share an element, one fixed second experiment
works. This is a difference between choosing a test **for each** branch
and choosing **one** test for all branches.

Across the 212 retained openings, 180 admitted a common continuation
(including already solved cases), 21 had an unresolved branch and
11 needed different continuations. The latter occurred on nine machines.
On 992108 opening 01111 left possible pairs (0,5) and (1,3) in learned
coordinates. The former can use 001 and the latter 1011. No experiment
of any length can settle both pairs. Opening instead with 1111 and then
using 001111 resolves all starts. Selecting only the awkward opening
would have manufactured an apparent advantage.

## A sharp phase example outside the scored population

Here is a family where the choice of opening cannot erase the gain.
It was derived **after scoring**. Use n = 2h dark positions around a
ring and a single light state. Button 0 rotates one place and leaves
the light fixed. Button 1 maps the first half of the ring to the light
and the rest to position zero. It maps the light to zero. Home is zero.

The initial lamp identifies the light state. Until the first 1 every
dark position looks the same. That button irreversibly collapses the
possibilities into just two states. Therefore, on the dark starts, every
informative word is equivalent to asking membership in a rotated half
circle. Further commands on that copy cannot restore lost distinctions.

* Each fixed half-circle question separates only two adjacent boundaries.
  All n boundaries must be separated. At least h fixed copies are
  necessary. Shifts 0 through h−1 give distinct signatures, attaining h.
* Each copy gives at most one bit among dark starts. With feedback,
  halve the remaining interval by rotating its midpoint onto the cut.
  After the first split the interval fits inside a half circle.
  The optimum is exactly ceil(log2 n).

At 1,024 dark positions this means **512 fixed copies versus 10 with
feedback**. These numbers count preparations. The buttons needed to
rotate can still be expensive. The post-score checker directly verified
both constructions through 1,024, and the full partition generator and
both optimizers on the listed sizes through 16. The large example was
not an unseen calibration trial or a gate win.

The next question is whether the learner can infer an economical
**representation of the experiment family** directly from behavior,
such as a cyclic order on anonymous states, before enumerating the
entire space. Carrying old button strings was a poor substitute here.

## Replay

```sh
python3 -B -W error audit_reprise.py check
python3 -B -W error reprise_limits.py
python3 -B -W error reprise_proof.py
```

[Checks](reprise_limits.py) recover the opening counts and replay
each answer. [FormalGen](reprise_proof.py) rejected an altered statement.
[Lean](Reprise.lean) checked four lemmas about refinement, universal
closure, replacement and the common second test. The reductions to
machine behavior, minima and ring formulas are separate arguments.
