# Building a measuring instrument from reversible buttons

**The Compass assembled a measurement that none of the six buttons
could make alone.** It separated all 16 corners of a four-dimensional
cube in 96 of 96 simulated devices. Sealing the hidden input to memory
left the same eight old classes. The search abstained in all 32 controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What the buttons do

In [blind geometry](../../geometry/blind_geometry/README.md), the old sensor reports
whether each pair of signs agrees. Reversing every sign preserves those
answers. A ready-made button supplied the missing distinction. Here that
button and its partial versions are absent.

Write a negative sign as 1 and a positive sign as 0. The old sensor
returns an anonymous token for the six pairwise XORs. In the simplest
device, two of the six buttons have these hidden effects.

- A toggles an unknown borrowed bit r by a source bit s.
- B toggles a different data bit t by r.

The other buttons flip individual data bits unconditionally. Each
primitive leaves opposite data observationally identical for common r.
The distinction is that A can leave a trace of the source in memory.
The observer can never inspect that memory.

Here is one of the two shortest successful programs. A row shows what
an evaluator would see internally. Only the final sensor token is read
during this program.

| Step | Borrowed bit | Target bit | What changed |
|---|---|---|---|
| Start | r | t | Both unknown |
| B | r | t XOR r | Target now depends on the loan |
| A | r XOR s | t XOR r | Memory records the source |
| B | r XOR s | t XOR s | Both copies of r cancel |
| A | r | t XOR s | Memory is back to its initial value |

The pair of target and source now reads (t XOR s) XOR s = t.
Knowing t and the original pair relations determines all four signs.
For example, 0000 and 1111 start with the same token. With the target
listed first their final data are 0000 and 0111. The first pair
distinguishes them for either starting value of r. The program runs in
reverse after sampling to restore the data too.

**Three presses suffice if the loan can remain changed until after
sampling.** The fourth is essential under the registered return rule.
Among 936 programs through length four without adjacent repeats, B A B
was the first stable separation with an outstanding loan. A B A B and
B A B A were the only two qualifying programs. The census agreed across
all 32 starting devices.

## What traveled between devices

The [search](search.py) kept just the equality pattern 0 1 0 1. On one
device the winning buttons were 0 3 0 3. Their local names disappeared
from the message. Each recipient got six freshly shuffled buttons, a new
token codebook and ten independently sampled distinct preparations.
There was no alignment of rows between devices.

A test gives the set of possible after tokens per row across all initial
memory values and one aggregate flag for loan return. The recipient
keeps a program if it returns the loan and its reading varies on repeated
preparations. It substitutes that whole program for one symbol and each
new button for the other. The variation shows where memory can affect
the sensor. Repeating this procedure can connect the sensor to a more
distant cell. The search accepts a stable joint reading distinguishing
all ten preparations. [Scoring](score.py) checks all 16 corners and all
memory values after selection.

| Device | Tests per device | Presses to sample | Correct | Random combinations |
|---|---:|---:|---:|---:|
| One cell, initial search | 936 | 4 | 32/32 | No recipient |
| Two cells | 18 | 10 | 32/32 | 5/32 |
| Three cells | 24 | 22 | 32/32 | 4/32 |
| Three cells, sealed | 24 | No selection | 32/32 abstentions | 32/32 abstentions |

The random policy received the same pattern, program lengths and budget.
It sampled distinct button tuples without replacement in each layer.
An [additional exact count](posthoc.py) found 4 winning triples among
120 and 8 winning quadruples among 360. Sampling six in the final
layer gives 18.77% and 12.70% success respectively. Earlier layers
had no winners. The comparison measures the value of using feedback
to select combinations. Both policies received the message, so the
effect of being taught the pattern itself remains open.

The learning rule, the choice to follow variation, the XOR circuits and
exhaustive repeats were supplied. Once two distinct symbols and four
presses without adjacent repeats are fixed, alternation is forced.
The learner found which buttons to combine. The different seeds vary
labels, data positions, samples and walks within one circuit family.

## The limit and the geometry

On sealed devices A toggles the loan by the XOR of two source bits.
Now flipping every data bit and leaving memory fixed commutes with every
button. Opposite starts therefore have identical observations after any
length of adaptive experimentation. A learner cannot manufacture an
absent distinction. Open devices contain a physical interaction in the
model that violates this symmetry, even though no one-step reading
reveals it. The search found a way to use that interaction.

On every open device, the two [previous graph decoders](../../geometry/blind_geometry/blind.py)
both recovered the true four cuts up to order and complements from
2,048 new steps. Both also rejected every matched graph with one switched
connection. All 96 pairs had identical old transcripts and complete
graphs. This establishes the transition geometry for these devices.
It leaves the geometry of other possible systems open.

## How short can the program be?

[Exact breadth first search](score.py) found minima of **4, 8 and 12**
presses across 8, 64 and 1,024 linear actions at depths one through
three. Constant flips only change an affine offset. Dropping them
preserves differences between inputs. A valid action has identity
borrower rows and a target independent of the loan. Only the source
can enter that target, and it must enter to split opposites. Dropping
the offset therefore preserves validity. A second search in the
[tests](test_instrument.py) retained the flips and checked whole truth
tables on an example at each depth, including a sealed control.

After the registered run I added a [shortening rule](posthoc.py). Read
the distinct buttons in reverse order of first appearance. Traverse
that sequence, retrace the interior buttons in reverse, and repeat
the pass. For three cells with buttons A B C D in source-to-target
order this is A B C D C B twice. The two passes cancel every initial
loan contribution. The rule uses no new measurements and matched the
original permutation on every input of all 96 devices. This optimization
was supplied after the search. Minimality was checked only through
three cells.

## Audit and reproduction

The [protocol](PROTOCOL.md) was committed locally at 1398d7dc before
the first run. [Results](results.json) include hashes of all inputs,
a full example from each arm and records ordered by seed, chosen word,
validity, control word, control validity and geometry result. Null
denotes an absent word or an unrun comparison. Wires are ordered
(control mask, destination), with zero mask denoting a constant flip.

- Each initial search used 18,730 logical readings and 140,640 presses
  including inverse work. The two-cell and three-cell searches used
  730 and 1,930 readings and 7,200 and 35,520 presses respectively.
  Controls paid the same recipient costs. Validation and walks are extra.
- The [simulator](device.py) verified restoration byte for byte and by
  SHA-256 on 1,299,456 program trials and 8,160 cached sensor phase
  trials. Repeats still count toward logical costs.
- [Lean](Instrument.lean) checks the adaptive obstruction, individual
  button behavior, the cancellation and its inverse for any finite
  relay, the one-bit decoder and the shorter two-pass identity.
  The measured search results and finite minima are numerical checks.
- [FormalGen](verify.py) checks theorem dependencies, two receipts, their
  typed connection and the exact replay. Separate tests permute the six
  button names in all 720 ways on one example of each recipient type.

Run in this directory with Python 3.11+, the Lab Lean 4.35.0 pin and
managed disk scratch. Only explicit --write options replace records.

```sh
python3 -B -m unittest -v test_instrument
python3 -B run.py --check
python3 -B posthoc.py
lean Instrument.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Compare recipients with and without a teacher on several circuit
families with different winning patterns. Hold the observation budget
fixed and charge the teacher separately. That would isolate what the
message contributes beyond a shared search strategy.

carrier: catalytic_tape
geometry: hidden global reversal and a recovered four-dimensional cube
tape-native loop: borrow, disturb, sense, uncompute, restore, verify and choose
repro: python3 -B verify.py
hardware dependency: none
