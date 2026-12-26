# A six-bit message buys the right placement

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price a truthful message before a shared Compass purchase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication on a finite calibration family
OFF-FRAME: resolves the addressed private setting

A collaborator knows where a calibration report may be wrong.
The buyer knows how all the addresses fit together. How much do
they need to communicate before the buyer purchases the sensors?

In the [62-target example](../placement_gap/README.md), the buyer
faces 3,781 possible support tables. Identifying the whole table
would take 12 fixed-width bits. **Six bits are necessary and
sufficient to reach the informed price of 707 copies.** The helper
can name one of 60 interior locations. In the clean world, send the
same message as for the first location. A working controller can
leave the second letter there completely unknown.

## What one bit tells the buyer

Two encoders split the 60 locations equally. Either first message
still leaves 30 locations and 1,891 possible tables, including
the clean table. Their costs differ because of which target pairs
the remaining worlds can make indistinguishable.

* Group neighboring locations. The first message leaves positions
  2 through 31. Upgrade 2, 4, ..., 32 to cover every threatened
  neighbor pair. The buyer needs 16 ordinary upgrades.
* Alternate locations. The first message leaves positions 2, 4,
  ..., 60. Each has a distinct left edge. At least 30 ordinary
  upgrades are necessary and 30 suffice.

Both prices include 704 private copies and two observer upgrades.
The comparison is worst case over the possible messages.
No prior over worlds is assumed.

| Bits | Messages used | Best copies | Alternating groups |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 737 | 737 |
| 1 | 2 | 722 | 736 |
| 2 | 4 | 714 | 721 |
| 3 | 8 | 711 | 714 |
| 4 | 16 | 709 | 710 |
| 5 | 32 | 708 | 708 |
| 6 | 60 | 707 | 707 |

The first bit can remove half of the 30-copy uncertainty cost.
Messages must be truthful and the path must be public. The helper
supplies knowledge the buyer lacks. The result says how much of that
knowledge has to cross the channel. Learning it from raw observations
remains a separate experiment.

## Evidence

* [Protocol](PROTOCOL.md) registered at `41b5c560` after the initial
  placement run. [Derivation and limits](AUDIT.md).
* [Codebook census](results.json) across all menu sizes in eight
  panels. The [implementation](experiment.py) includes a separate
  optimization over arbitrary groupings through 12 targets.
* [Lean](Advice.lean) and [FormalGen](proof.json) prove a necessary
  message capacity from the conflict witnesses even when a fresh
  decoder is allowed after purchase. The upper construction is
  given in the audit and tested on the exact support unions.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: a public order and the price of compressing placement instructions
tape-native loop: borrow, disturb, extract, restore, transmit, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
