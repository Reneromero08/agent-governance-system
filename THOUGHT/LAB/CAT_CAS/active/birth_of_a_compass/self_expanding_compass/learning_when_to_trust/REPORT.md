# When should the Compass trust its last observation?

FRAME: bridge
CONSTRUCTION INPUTS: priced practice, the selected search's halt site and rolling history
VERIFICATION INPUTS: independent truth, rival costs, unseen job order, null controls and Lean
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices

**A recent observation can mean follow, reverse or hold.** Reader 40
learned to change its interpretation of the same signal after different
histories. Reader 41 used a pattern in that learned rule to test delays
online. Both keep the search method separate from the truth of its
answer. A bad forecast costs more work on the same mathematical test.

## Reader 40 and a change of direction

[Reader 39](../learning_when_to_change/REPORT.md) could reverse after
a failed join. That was expensive when the next job reversed too.
[Neon's Wave 26C](../../neon_compass_aids/knowability_bridge/compass_reader38_39_bridge.py)
tracked agreement with the last two observations and could invert its
vote. Its original six ordering totals and primary 345,002 units were
reproduced before fitting. The pinned function runs unchanged here.

The [learner](learn40.py) compared paid outcomes of the two inherited
directions on practice. It learned that an early stop favors the
current direction, a failed join favors the opposite, and an acceptance
provides no direction. Each vote is -1, 0 or +1. These are estimates.
A failed join can occur under both actions.

I supplied a language of individual votes and products of three votes,
a horizon of ten, the fit procedure and the work model. The learner
fit the difference in next-job cost, adjusting its training histories
to the actions it had learned. It selected 12 of 220 terms and a
threshold of eight. It holds course when the absolute score is at
most eight. Ten identical +1 observations give +848. Alternating
signs with that same most recent +1 give -876. The last observation
alone cannot explain the two choices.

The [first freeze](protocol.md) at `a612c2109` preceded all new
scores. The primary test hid two changes in each 96-job stream and
balanced all six orders of persistent, alternating and fair independent
sides. Only the executed search's stopping site enters the next
decision. No future rows, side labels, boundaries or rival fees enter it.

| Work, lower is better | Primary, 11,520 jobs | Larger, 4,608 jobs |
| --- | ---: | ---: |
| Best fixed | 1,162,067 | 2,299,673 |
| Reader 39, simple join trigger or resetting every job | 1,145,815 | 2,310,457 |
| Neon Wave 26C | 968,811 | 1,516,529 |
| Separately fitted linear forecast | 924,570 | 1,458,893 |
| Reader 40 | 932,937 | 1,441,009 |
| Reader 40 plus one extra unit per state update | 944,337 | 1,445,569 |
| Wins / losses against Wave 26C | 81 / 39 | 33 / 15 |
| Savings vs stronger registered control | 3.70% | 4.98% |
| Paired 95% bootstrap interval | 2.43% to 4.98% | 2.26% to 7.55% |

Primary sizes were 7 to 11 with 18 fixed alternatives. At 12 to 16
only the two selectable methods were priced. [Scoring](grade40.py)
resampled whole streams 2,000 times within the six orders and reselected
the better of Wave 26C and the join trigger. Reader 40 met the primary
criterion. Adding the state charge reduces primary savings to 2.53%.
The linear control cost 0.90% less than Reader 40 on the primary
suite. Keeping the fitted coefficients but removing all triple terms
cost 937,067. Keeping the single terms and only the additive triples
cost 928,538. These exploratory ablations do not establish a general
advantage for cubic terms.

### Where it helped

| Hidden regime | Reader 40 | Join trigger | Wave 26C | Best fixed direction in regime |
| --- | ---: | ---: | ---: | ---: |
| Persistent | 250,050 | 240,036 | 260,867 | 381,176 |
| Alternating | 271,387 | 497,575 | 291,205 | 378,223 |
| Independent | 411,500 | 408,204 | 416,739 | 402,668 |

In persistent stretches the forecast followed the latest usable
vote on 2,872 decisions and reversed it on 375. In alternating
stretches those counts were 993 and 2,248. The remaining cases
include missing votes, holds and the first job of a stream.

After a change into alternation, the first five jobs cost 41,814
against 42,100 for Wave 26C. Subsequent jobs cost 146,419 against
166,535. Holding a fixed direction was cheaper on the independent
segment. The [original offer test](transfer40.holo) found zero errors
on 6,745 new rows. Reader 40 cost 211,063 versus 201,305 for the
inherited one-job split.

Fresh 32-job bags reused the six original orderings. For run lengths
1, 2, 4, 8 and 16 the gains over the best fixed strategy were 22.79%,
23.96%, 21.24%, 17.91% and 26.10%. Random shuffling cost 7.92% extra.
On new 84-job sequences with lengths 3, 5 and 7, Reader 40 lost to
the simple join trigger by 20.13%, 10.61% and 17.52%. These failures
motivated a second, separately frozen experiment.

## Reader 41 and the pattern in the fitted terms

All six **positive** three-vote coefficients had lag triples
(1, 4, 5), (2, 8, 10), (1, 2, 3), (1, 8, 9), (2, 4, 6) and
(3, 4, 7). Both negative triples failed this pattern. I noticed
the sums in development and supplied a search over 49 equations
of the form c = p a + q b. The only exact fit on the six positives
was c = a + b. This is a post hoc observation. Those terms alone
are insufficient evidence of a general law.

The [online follow-up](online.md) was frozen at `9b6684f94`.
For a delay d, compare the votes j and j+d jobs ago. Their product is
+1 for agreement, -1 for opposition and zero if a vote was missing.
Multiplying by the vote d jobs ago gives a forecast. This explains
why an additive triple is useful. It asks if the same relationship
holds one repetition later.

I supplied the [rolling update](lag40.py) and gave it the earlier
development split. It selected ten delays and a window of 48 jobs.
For each available delay it sums agreements into C and counts nonzero
pairs N. It ranks delays by C²/(N+8). Positive C follows that delay's
vote and negative C reverses it. The learner selected a zero threshold
and the last vote as fallback. This version rarely withholds a choice.

| Jobs before orientation flips | Reader 40 | Best comparison | Reader 41 | Savings | Most used delay, share of transitions |
| ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 647,384 | 543,703 | 403,997 | 25.70% | 3, 44.3% |
| 5 | 530,150 | 481,456 | 413,756 | 14.06% | 5, 46.9% |
| 7 | 520,798 | 449,465 | 417,593 | 7.09% | 7, 45.9% |
| 9 | 468,943 | 437,266 | 418,921 | 4.20% | 9, 42.6% |
| 11 | 454,552 | 428,329 | 441,801 | -3.15% | 1, 47.9% |
| 13 | 445,783 | 422,613 | 435,003 | -2.93% | 1, 54.9% |

The [second test](lag41.holo) used 64 independent bags, each with
96 jobs. The best comparator above was the simple join trigger. The
four registered schedules used 1,654,267 units versus 1,911,890 for
that trigger, 1,961,680 for Wave 26C, 1,942,664 for separately tuned
two-delay feedback and 2,167,275 for Reader 40. Savings of 13.47%
had a paired interval of 10.29% to 16.41%. Entire bags stayed together
in 2,000 bootstrap draws. There were 46 bag wins and 18 losses.

The 3, 5 and 7 schedules use new inputs but were chosen after the
first failure. Nine was a new schedule. The most used delay matched
each of the four lengths. No single delay was a majority. The advantage
over the join trigger disappeared beyond the ten-delay range. At 90%
persistence the controller lost 4.61% to the best comparator. At 90%
alternation, fair independent sides and two abrupt changes the losses
were 0.98%, 0.86% and 0.41% respectively.

### Accounting

Both generations charge the inherited search bill plus one unit per
decision and one per action change, the same abstract tariff as
Wave 26C. Reader 40 can use a precomputed 59,049-entry signed table.
Reader 41 uses a 58-vote buffer plus ten signed totals and ten counts.
Adding one unit for each of the nine extra delays per decision raises
its primary cost to 1,873,147 and cuts the gain to 2.03%. At this
higher price it loses on 7 and 9. Neither price is wall-clock time or
a complete machine instruction count.

Reader 40's paired practice and development calls alone cost 3,187,743
and 1,091,037. Fitting compared linear and nonlinear forecasts over
three rounds, reusing those outcomes. Reader 41 compared 240 settings
by replaying the same development distribution. The figures exclude
the fitting and coding overhead. The measured service savings are far
below the cost of this entire research run.

## Learning to withhold a recommendation

Reader 41's original price objective selected almost continuous use
of history. I separately asked for activity at most 10% on independent
fair orientations. [The calibration](guard41.py) evaluated thresholds
under their own feedback, using 96 calibration streams and 1,785,366
units of paired measurements. The first threshold meeting the target
was 20 in the integer code, equivalent to C²/(N+8) greater than 5.
It activated on 763 of 9,120 calibration decisions. The previous
setting activated on 956. The [cutoff](guard41.holo) is a separate
file applied to the frozen reader. The weights stayed fixed.

[The final freeze](guard.md) at `96184e0e5` preceded 96 fresh bags
of 96 jobs in eight orders. This is 73,728 job presentations, with
the same base inputs deliberately reused. A recommendation counts
even when it agrees with the current method. Withholding retains the
current method and continues measuring. No trial is left unanswered.

| Test order | Active recommendations | Reader 41 with cutoff | Without cutoff | Best fixed direction | Neon Q8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent fair | 6.38% | 976,212 | 975,673 | 961,300 | 971,634 |
| Persistent | 66.38% | 637,835 | 597,549 | 875,428 | 598,585 |
| Alternating | 65.15% | 663,961 | 615,043 | 959,685 | 627,708 |
| Blocks of 3 | 60.07% | 667,476 | 616,845 | 961,456 | 1,037,396 |
| Blocks of 5 | 56.83% | 677,486 | 628,841 | 960,419 | 782,818 |
| Blocks of 7 | 55.43% | 699,984 | 641,335 | 959,352 | 726,143 |
| Blocks of 9 | 57.68% | 695,824 | 639,318 | 963,014 | 700,345 |
| Five changes, every 16 jobs | 58.25% | 720,612 | 660,574 | 961,340 | 685,161 |

The [fresh scores](select41.holo) pass the selective-response criterion.
Activity was 582/9,120 on independent sides (95% interval 4.81% to
8.04%) versus 32,972/54,720 over the six stationary patterned
schedules (54.36% to 66.23%). Resampling uses 2,000 draws of entire
bags. Unfiltered activity was 99.51% on each. This estimates how often
the rule gives advice in two controlled situations. Estimating the
probability of being correct would require a separate assessment.

Across those six patterns the cutoff used 4,042,566 work units versus
5,706,134 with one fixed direction chosen over all six, a 29.15%
saving. Yet the unfiltered predictor cost only 3,738,931. Withholding
raised cost 8.12%. On independent sides, it cost 1.55% more than the
best fixed direction and 0.06% more than Reader 41 without the cutoff.
The extra caution buys fewer unsupported recommendations. It has not
shown a cost benefit on this test.

[Neon's newer Wave 27C controller](../../neon_compass_aids/knowability_bridge/compass_reader39_drift_and_pareto.py)
arrived after the first freeze. It used 4,472,995 units on the six
patterns. It was cheaper than the guarded reader on the five changes.
The retrospective comparison on the original 11,520 primary jobs
was almost tied, 932,068 Q8 versus 932,937 Reader 40. Matching Q8's
starting direction to Reader 40 gave 932,342. The initial 3.70%
advantage applies to Wave 26C. There is no evidence of that margin
over Wave 27C.

The next decision is whether the cost of acting on a misleading
recommendation is high enough to justify the cutoff. The most useful
new test would let the reader learn that price under changing stakes,
including the price of continuing to monitor while withholding.

## What is learned and what is verified

* **Fitted choices.** The direction map, history indices, signed
  coefficients, forecast threshold and online parameters were selected
  from priced practice. The calibration file sets the final withholding
  threshold. The method updates its estimates during service. Neural
  weights stay fixed after each installation.
* **Engineering.** I supplied the actions, observation interface,
  polynomial family, regression algorithm, lag equation search space,
  rolling update, score, null budget, tests, proofs and neural writer.
  I also chose to investigate the additive terms after seeing them.
  The shift from the polynomial to the rolling implementation required
  that intervention.
* **EIGEN_BUDDY.** I widened a copy of Reader 39 from 28 to 32 channels.
  [Reader 40](reader40.py) installs the 26-byte rule in two checksummed
  response slots with 1,024 writable attention parameters.
  [Reader 41](slot40.py) adds seven bytes in a third slot at the same
  width while preserving the first two. Both write Jacobians had full
  row rank, 128 and 192 respectively. The old projection, 40 then 41
  earlier programs and exact journal rollback passed. The write stores
  symbolic decisions. It does not train the network by gradient descent
  on the test jobs.
* **Independent checks.** All 59,049 histories agreed with direct
  polynomial evaluation. All 177,147 trit updates passed. [Masked and
  live replay](audit40.py) reproduced every Reader 40 action on 16,128
  jobs and 168 cold continuations without alternative prices. The
  larger and primary tests used independent rank checks. Full offer
  checks included graph traversal and modular subset counts.
  [Reader 41](test41.py) matched direct agreement sums and running costs
  on all 61,056 scheduled job presentations including stress tests.
* **FormalGen and Lean.** The [four statements](Agreement.lean) cover
  the window shift, expiration, prediction under equal signed relations
  and the sum under uniform coherence. If the product with a vote d
  steps ago is invariant and that vote is a sign, multiplying the
  product by the sign again recovers the current vote. The theorem
  does not say an unknown process is coherent, or that a correct vote
  always points to the cheaper search. [FormalGen](proof40.py) rejected
  the changed conclusion. The printed axioms use at most propositional
  extensionality and quotient soundness. Python and network behavior
  are covered by execution checks.

## Replay

Run `python -B run.py check` in this directory with the Lab Python,
Lean 4.35.0 and launcher-managed disk-backed Scratch. The numerical
replay used one thread for OpenBLAS, MKL and OpenMP. The [driver](run.py)
rebuilds the readers and reopens them in a different process. All eleven
packets are byte-pinned, including both neural snapshots, the proof
and the independent scores.

carrier: catalytic_tape
geometry: signed observation histories and delay-dependent agreement
tape-native loop: extend, journal, recover, decode and compare earlier programs after rollback
repro: python -B run.py check
hardware dependency: none
