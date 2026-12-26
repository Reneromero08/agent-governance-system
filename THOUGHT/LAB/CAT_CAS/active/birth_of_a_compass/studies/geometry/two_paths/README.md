# Every smaller group can work while the full group stalls

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting

**There is no fixed number of targets you can check at a time to
exclude a collective obstruction in this model.** Two observers
suffice. Each ordinary target needs only two possible letters at
either observer. Every pair can be distinguished somewhere. The
smallest group that defeats both observers can still be arbitrarily
large.

## See it with eight targets

A dash means two neighbors can give the same letter. A question
whose answer must survive a change of wiring has to give those
neighbors the same bit while both are possible.

```text
First observer      1 - 2 - 3 - 4 - 5 - 6 - 7 - 8
Second observer     2 - 4 - 6 - 8 - 1 - 3 - 5 - 7
```

Both rows are connected. Either observer has to answer identically
for all eight. Yet take any two targets and at least one row sees
them apart.

**Screen 8 separately.** Once 8 is ruled out, the second row splits
at the gap between 6 and 1. It can ask whether the target is even.
Within either parity the first row has no remaining neighbors, so it
can identify the target. We keep the original signals when a target
leaves. Reconnecting 6 to 1 would change the experiment.

This works for every even size starting at four. A group connected
in the first row contains every number between its ends. With at
least two members it contains both parities. If also connected in
the second row, it has to cross the junction from the last even
number to 1. That puts both extremes in the group. The first row
then forces the whole panel. Every proper subset can therefore be
split recursively. This uses the familiar
[simple permutation construction](https://arxiv.org/pdf/0801.0963#page=7).
The Compass question is how many extra measurements that structure
forces us to install.

## Same observer shapes, different prices

Keep the first row. Give the second observer two smaller alternating
blocks in succession, still forming one continuous path.

```text
Second observer     2 - 4 - 1 - 3 - 6 - 8 - 5 - 7
```

Now 1 through 4 and 5 through 8 each form their own obstruction.
Screening one member of each group is unavoidable. Both panels have
the same path lengths and no pair shares a letter in both rows.

| Ordinary targets | Allowed faults | One alternating block | Repeated blocks of four |
| ---: | ---: | ---: | ---: |
| 8 | 1 | 33 | 34 |
| 8 | 2 | 53 | 54 |
| 16 | 1 | 57 | 60 |
| 64 | 2 | 333 | 348 |

Prices include both observers, which are themselves possible targets,
and recovery of a private bit. The basic price at 64 is 66 families
times five copies. Both observers need an extra copy. Screening one
ordinary target brings the total to 333. Sixteen disjoint groups
raise it to 348. [The controller](cover.py) receives renamed
supports without the original order or the block boundaries.

## Where the rule gets interesting

A group connected in both paths occupies a continuous interval in
each. Select the earliest ending such interval of size at least two
and screen its rightmost member. Repeat on the unhit intervals.
The selected intervals are disjoint, so this achieves the minimum
number of screenings. **The identity of the screened targets still
matters.** At twelve targets and one fault, ten choices fit the
remaining questions. Targets 2 and 11 fail in this schedule.
Trying another minimum choice recovered the answer at 45 copies.

The [audit](AUDIT.md) proves the cost rule when the remaining questions
fit and explains the retry. A failed fit alone gives no impossibility
claim for a different schedule. The experiment assumes accurate sets
of possible letters, distinct private markers and identical transcripts
across wirings at fixed target and faults.

## Follow-up

[Faulty observations](../../cooperation/blind_supports/README.md) removes the
supplied support table and checks when a controller can certify a
minimum purchase before it knows every signal.

## Reproduce

* [Registration](PROTOCOL.md) at `d8686b66` and [earlier equivalence](../../cooperation/ambiguous_peers/README.md).
* [Results](results.json) cover 46,224 second orders and 10,971,120
  subset checks. Deployment is separate. The main run tested 34 full
  panels and 350 restrictions, plus the twelve-target retry.
* [Coverage](coverage.json) is a follow-up check for every full-panel
  benchmark with at most two faults. It counts all installed serial
  assignments by the faults the controller actually encounters.
* [FormalGen](proof.json) checks the [Lean argument](TwoPaths.lean)
  for interval minimality, forced payments and the trace rule. See the
  [verification boundary](AUDIT.md#verification-boundary).

```sh
python3 -B experiment.py --check
python3 -B coverage.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: shared intervals in two orders and minimum private stock
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
