# Choosing a code after hearing another observer

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting

**The missing squares decide whether four answers are enough.** Both
panels have twenty possible locations (`X`), five gaps (`.`), the same
two observers and the same fault budget. An observer can report only
one coordinate. A copy can answer one binary question.

```text
     diagonal gaps           clustered gaps
        .XXXX                    .XXXX
        X.XXX                    X..XX
        XX.XX                    X..XX
        XXX.X                    XXXXX
        XXXX.                    XXXXX

      68 copies                69 copies
```

Every family, including the two observers, can itself be the target.
It comes with a private bit. We must identify both the family and
the bit with up to one false reply. When one observer is the target,
the other may see any of its five letters. The transcript must be
identical across those possible wirings for a fixed target and fault
schedule. Costs count copies installed before deployment.

Each location needs at least three private copies. That accounts for
60. In the left panel, four copies at each observer suffice.

1. Ask the row observer twice whether it is the target. Two negative
   answers rule it out. A positive answer has its own fault-aware
   continuation.
2. Use the column observer's four bits. Reserve 0000 and 1111 for its
   own two settings. Assign the columns distinct words with two ones.
3. On the ordinary path, wait for the column before choosing the last
   two row questions. Each column has only four occupied rows. The
   available two-bit words fit them exactly.

Every pair of row letters occurs together in some column. A single
fixed two-bit row code would collapse two locations somewhere. Waiting
makes the missing square useful. If the column reading was corrupted,
the controller counts disagreements with the questions it actually
asked. A wrongly chosen code cannot give that rival a clean history.

On the right, **a full row and a full column** block both starting
choices. The [lower bound](AUDIT.md#the-two-square-prices) allows
arbitrary interleaving and moves of stock between targets. The
[registered prediction](PROTOCOL.md) held for both purchases.

| Allowed inversions | Side | Locations | Diagonal | Clustered |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 20 | 68 | 69 |
| 2 | 9 | 72 | 372 | 373 |
| 3 | 17 | 272 | 1,920 | 1,921 |

For side five, 6,130 of the 53,130 ways to remove five cells cost 68.
The other 47,000 cost 69. We enumerated every placement, then solved
and exhaustively replayed one representative of each of 34 classes
under row and column renaming. The larger grids have symbolic code
checks for every location and sampled fault replays.

## When no letter is shared

The new [search](project.py) removes the common-reference assumption
from the [previous study](../partial_overlap/README.md). It follows
both private settings of each informative observer through the fault
budget. Each ordinary target at minimum stock needs a place on just
one path, the one where its coordinate replies are honest. Its private
questions can wait. Children of a binary question can add the numbers
of such targets they accommodate because their honest paths separate.

At **zero or one fault** this gives the exact purchase under the
[stated assumptions](AUDIT.md#the-projected-game), including mixed
targets, repeated locations and disjoint incoming supports. A search
can still take exponential time.

With two ordinary targets at 000 and 111, the three observers can
use the remaining six vertices for their three pairs of private
settings. Each observer initially sees two different fixed letters
from the others. Widen both signals at each changed receiver to
allow either letter, keeping the ordinary targets fixed.

| Changed receivers | No faults | One fault |
| ---: | ---: | ---: |
| 0 | 5 | 15 |
| 1 | 7 | 17 |
| 2 | 8 | 18 |
| 3 | 8 | 18 |

The target geometry stayed fixed. Changing what the observers could
reliably say about one another changed the minimum purchase.

## What happens after a false reply?

With two faults, a tree can pass the honest-path check and still leave
a private decision that needs six copies when only five remain.
An [exploratory follow-up](margin.py) repaired this policy at the
same 16-copy purchase. The repair changes only what ordinary targets
report after a false positive.

The exact [private decision rule](AUDIT.md#the-private-margin) for
any fault budget is simple. Suppose one informative setting remains
with up to **delta** additional errors. Only untouched ordinary
receivers may still be used, each with its minimum stock. For every
surviving ordinary rival, let **d** be how many errors its readings
already require. These questions suffice exactly when

    delta < 2*d   for every rival.

This is a local completion criterion. The [next study](../recovery_vote/README.md)
uses early private checks to realize the projected minimum for every
finite fault budget under these same assumptions.

## Verification

[Results](results.json) include 574 searched plans and 12 independent
raw game comparisons. The [follow-up](margin.json) records 156,600
complete replays and 431,870 private decisions. [FormalGen](proof.json)
verified 126 Lean declarations including [13 new ones](Projection.lean).
The formal parts cover the projection necessity, both square lower
bounds under their geometric hypotheses, the three-label decision and
marker arithmetic. The constructive algorithms and finite sweeps have
[separate checks](AUDIT.md#evidence-and-limits).

```sh
python3 -B experiment.py --check
python3 -B margin.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: missing cells, coordinate fibers and adaptive transcripts
tape-native loop: borrow, disturb, extract, restore, plan, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
