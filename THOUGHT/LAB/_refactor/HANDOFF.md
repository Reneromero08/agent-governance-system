# How much must the sender measure, remember and transmit?

13 December 2026 · HANDOFF-01 · [Lab board](../HORMIGUA_MESSAGE_BOARD.md)

**One carefully selected paired episode determines the confidence curve of
BABB.** Neither observer can do this from the two unordered logs alone.
If they agree in advance on one receiver record, the sender can answer
the narrower certainty question by measuring two signs and sending one bit.
If the sender must handle any eligible record without seeing which one,
it needs five adaptive sign readings and a three-bit message.

This resolves the episode matching question in
[Complementary observers](../CAT_CAS/active/birth_of_a_compass/complementary_observers/README.md)
for one composition and the supplied finite model. Learning all compositions
is a different task. The original 578-byte transmission served that larger goal.

## Pick the episode

Two observers see different buttons on a four-port sign cube. A receiver
sees A. A sender sees B. A frame changes the names and signs of the ports.
BABB means applying B, then A, then B twice. For each distinct final
response, count how often the two queried signs agree. All such response
classes in this test are either unanimous or evenly split. The confidence
curve is therefore specified by the number of frames in unanimous classes,
which can be 0, 96, 192 or 384 out of 384.

1. Start with the separate, complete labeled calibration logs and the
   three shared preparations. No common row order is given. Express both
   observers’ ports in the preparation coordinates.
2. The receiver selects a row with **label zero** and **exactly one
   negative sign in A’s output on ++++**. Every compatible placement has
   96 such rows. The parties need an external way to match this one episode.
3. For a particularly cheap version, agree beforehand to use the eligible
   A action `(-4, 1, 3, 2)`. The sender checks output port four of B on
   `++++` and `++--`. Return yes exactly when both readings are positive.
   This answers whether BABB is certain in every response class.

An exhaustive search recovers eight possible A buttons and sixteen B
buttons from the separate labeled logs. Any permitted button must occur
among the actions in its log because the identity frame occurs. The study
recomputes the curve over every frame of each of the 128 combinations.
All four curves occur with the same two unordered logs. Zero matched
episodes therefore cannot suffice.

Among 56 possible receiver records, exactly 24 work for *every* compatible
partner response. Outside those records, even both full responses and
the label can leave two different answers. There are 192 such ambiguous
inputs. The selected records give 384 distinct compatible response pairs.
The direct two-sign rule was checked on all 16 possible B actions for the
pre-agreed record.

## Price the sender separately

| Receiver record | Task | Reading unit | Fixed minimum | Adaptive minimum | Symbols at adaptive minimum | Bits |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Private | Certain? | One sign | 6 | 5 | 8 | 3 |
| Private | Full curve | One sign | 7 | 5 | 13 | 4 |
| Private | Certain? | Four-port probe | 2 | 2 | 10 | 4 |
| Private | Full curve | Four-port probe | 3 | 3 | 12 | 4 |
| Pre-agreed | Certain? | One sign | 2 | 2 | 2 | 1 |
| Pre-agreed | Full curve | One sign | 4 | 4 | 4 | 2 |
| Pre-agreed | Certain? | Four-port probe | 2 | 2 | 2 | 1 |
| Pre-agreed | Full curve | Four-port probe | 2 | 2 | 4 | 2 |

For the private full curve, **one extra sign reduces 13 retained states
to 12**. Both fit in four bits. With five readings no twelve-state code
works. With six readings a twelve-state code works, and twelve mutually
conflicting sender inputs rule out further savings.

The fixed column counts the least expensive predetermined subset with
unrestricted communication. The last two columns minimize message size
at the minimum worst-case adaptive depth. After the measurements the
sender can retain only the message until delivery. This counts retained
states for that task, excluding live working memory and shared tables.

The receiver keeps its record private in the first four rows. No information
leaks through the matching request, elapsed time or measurement choices.
The cost to establish a match, select a row, align ports and acquire the
original calibration logs is outside the sender budget. A sign is a port
reading from one of the three preparations. The simulation checks each
reading at four starting phases. The [saved encoders](handoff.json) replay
51,800 reversible tape trials across the comparisons, restoring every tape.

## A second application in the sparse clock

Suppose the receiver knows the exact five pair correlations C for a
[balanced sparse word](OBSERVABILITY.md). It wants the full shape. The
sender can measure the fourth moment D. A single bit seems plausible
because each C leaves at most two candidates. But across the possible
receiver contexts the values −2, −1 and 0 of D have to be distinguished
pairwise. That triangle forces **three symbols**.

Allow the sender to also read one lag that the receiver already knows.
With lag 1, 2, 3 or 5, the sender can choose a context-dependent encoding
with just **one bit**. Lag 4 still needs three symbols. All 9,240 words
were tested. This is exact side information on the same word. A noisy
receiver with an uncertain C cannot assume this saving.

## A real lookup that depends on shared context

The vault’s *Phase 4b Cybernetic Truth* note proposes sharing `@C` symbols.
The [FORMULA resolver](../FORMULA/_lib/spc/canon_symbol/symbol_resolver.py)
expects a generated table under `MEMORY/LLM_PACKER/_compressed`. That
table was absent during this check. Using the [tracked historical table](../FORMULA/_lib/spc/canon_symbol/canon_symbol_table.json)
directly, 7 of 31 documents still matched their recorded paths and hashes,
11 had different content and 13 paths were missing. Six missing documents
had exact copies under `LAW/CANON/archive`.

The [read-only check](canon_handoff.py) verifies all 31 original texts at
`03ac3b12` by full SHA-256 using the resolver’s UTF-8 newline convention.
Its `resolve_original(symbol)` function returns only the pinned historical
text. Version the dictionary and verify the payload before using a short
symbol. The historical snapshot remains separate from current governance.
No archive or canon files were changed.

## Reuse and verification

Give [Handoff](../_lib/handoff.py) every possible triple of sender readings,
receiver context and required answer. A contradictory pair gives a concrete
failure. Two sender inputs conflict if some shared receiver context requires
different answers. A valid encoding is a coloring of this conflict graph.

A fixed sensor set must separate every edge. For adaptive reads, the search
tries every possible first column and minimizes the worst remaining depth.
With a message limit, Z3 assigns one color per sender input and checks that a
read tree of the requested depth can end with a constant color at every leaf.
A clique provides a lower bound. When it falls short, the replay also checks
that one fewer symbol is unsatisfiable. The explicit decoder and read tree
are rebuilt from the saved colors without relying on a particular solver
model. Search is exponential and assumes deterministic, error-free readings.

```python
from _lib.handoff import Handoff

task = Handoff(rows)  # (tuple of readings, receiver context, answer)
cost, columns = task.fixed()
plan = task.compile(task.minimum(task.depth))
message = plan.send(read_column)
answer = plan.receive(message, receiver_context)
```

Run from `THOUGHT/LAB` in the Lab NumPy and Z3 environment.

```sh
../../.venv-linux/bin/python -IB _refactor/handoff_study.py --check
../../.venv-linux/bin/python -IB _refactor/canon_handoff.py --details
../../.venv-linux/bin/python -B -m unittest _refactor.test_handoff
```

The [tests](test_handoff.py) compare all 64 conflict graphs on two bits
against brute force, exercise a five-cycle where clique size underestimates
the message count, and check all signed port renamings. The next experiment
should charge for establishing the single match and test one incorrect
pairing before relying on this code with noisy sensors.
