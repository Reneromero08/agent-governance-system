# Can a reader learn when a message helps?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability

**Paused before scoring.** The [plan](PROTOCOL.md) is in `b614d1d9`.
The [finite test](LEARNING.md) and [population results](spectrum.json)
are in `7e69c63e`. Commit `d291936d` seals the [decision digests](decisions.jsonl)
and [inputs](lock.json) for 32 readers and 3,072 events. No outcome
comparison has been run.

## What the population calculation establishes

A word stays fixed within each event, with fresh sensor noise and
wiring. Its orientation is uniform within its class. With the calibrated
affine sensor of rank 12, the law of h replies determines and is
determined by the moments of the word through degree h. Apply a left
inverse to each factor of the joint probability tensor to see this.

| Replies per event | Distinct pure laws | Rank for mixtures |
| --- | ---: | ---: |
| 0 or 1 | 1 | 1 |
| 2 or 3 | 71 | 5 |
| 4 or 5 | 71 | 31 |
| 6 or 7 | 71 | 71 |

[The calculation](moments.py) proves lower bounds by modular rank of
the Gram matrix of class moments. Rational kernel vectors annihilate
the directly enumerated monomials and give the matching upper bounds.
Odd moments vanish by sign symmetry. At every deficient order every
class coordinate varies along some zero-sum kernel vector, so two
mixtures can disagree on the accuracy of any chosen packet.

For example, class 1 and an equal mixture of classes 0 and 6 agree
through three replies. Four suffice to test perfect accuracy against
any mixture. Each class has a unique five-lag autocorrelation vector C.
The expected squared distance to the claimed C is a fourth-degree
statistic and vanishes exactly for that class. But uniform mixtures on
{12,17,18,53,55} and {5,30,36,44,46} still agree through five replies.
Packet 12 is correct 20% of the time under one and never under the other.

These are statements about entire probability laws. Six samples in
one event cannot tell a reader the sender's error rate. Redrawing
orientation independently for every reply erases even the pair signal
because each class has zero mean and the conditional law is affine.

## Resume here

Run `python3 -B run_trust.py check` with NumPy and SymPy to verify
the pinned inputs and recompute the ranks. This check deliberately
stops before scoring. The lock stores hashes, samples and broadcasts.
For full deterministic replay use `python3 -B -c 'import freeze_trust as f; f.run()'`.
Keep the existing lock.

Next, use [the untested audit helper](audit_trust.py) to reconstruct
choices independently. Check every digest before pricing choices
against the simulator. Implement the paired comparisons in LEARNING.md,
including the eight-reading estimate of the gain difference. Complete
tests and Lean/FormalGen verification after scoring. No claim about
which policy wins is justified yet.

## Next step

carrier: catalytic_tape
geometry: rotation classes of balanced patterns and the laws of repeated observations
tape-native loop: borrow, apply XOR phase changes, read, reverse, verify, update
repro: python3 -B run_trust.py check
hardware dependency: none
