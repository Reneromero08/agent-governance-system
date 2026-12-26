# When do two observers learn the same measurement?

**With 4,096 transitions each, a binary circuit and a continuous filter
independently learned the same bit in every paired world with a shared
unique slow coordinate that both could express.** When four coordinates
were equally slow, the two observers
agreed in only 5 of 32 runs. We gave them the same objective and separate
observations of a designed process. This experiment isolates two
conditions that matter here, the available operations and the dynamics.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What counts as agreement

Four data bits give 16 states. The [old sensor](../../geometry/blind_geometry/README.md)
reports relative signs and confuses each state with its opposite.
A new instrument succeeds if its output is stable across all 16 starting
values of borrowed memory and, with the old reading, distinguishes all
16 states. At deployment it sees just one fresh sensor vector.

There are 128 ways to split all eight opposite pairs, up to reversing
the two output labels. Agreement requires two successful instruments
to separate **exactly the same states** across all inputs. Only the
evaluator knows which states correspond. It normalizes the bit at state
zero before comparing. No further alignment is fitted.

Here are the frozen readings on the first cubic world, seed 910000.
Read each row from state 0 through state 15.

```text
A with two-way products    0110100101101001
B with a real projection   0110100011101001
different only here               ^^
```

States 7 and 8 are opposites. Both instruments completely disambiguate
the old sensor, yet they answer different questions. In all 25 cubic
runs where both succeeded, they differed on just one opposite pair.
That is the smallest possible disagreement between two valid partitions.

## Registered results

The [protocol](PROTOCOL.md) was committed locally as 4ad1c9eb before
measurement. Each row below uses 32 independent seeds, paired across
conditions. A and B receive 4,096 separate transitions each. Counts
in the last three columns compare B with A using two-way products.

| World | Parity alone agrees | A valid | B valid | Both valid | Exact agreement |
|---|---:|---:|---:|---:|---:|
| Linear | 32 | 32 | 32 | 32 | 32 |
| Quadratic | 0 | 32 | 32 | 32 | 32 |
| Cubic | 0 | 25 | 32 | 25 | 0 |
| Exchange B's two slowest coordinates | 0 | 32 | 32 | 32 | 0 |
| Permute B's transition endpoints | 0 | 32 | 0 | 0 | 0 |
| Four equally persistent coordinates | 5 | 32 | 23 | 23 | 5 |
| Fold opposites before sensing | 0 | 0 | 0 | 0 | 0 |

At 64 transitions the two-way circuit agreed with B in 20 linear,
22 quadratic and zero cubic cases. At 512 those counts were 32, 32 and
zero. Every fitted reading was stable across the initial loans at
4,096 transitions. Stability alone does not guarantee a useful split.

**Fresh-seed extension.** Commit b1afb359 froze the [first results](results.json)
and [follow-up prediction](FOLLOWUP.md) before the next 32 cubic worlds.
On each new world both binary fits saw exactly the same data. Adding
[three-way products](third.py) took agreement from 0/32 to 32/32.
Both the new circuit and the continuous filter recovered the planted
bit in all 32. See [extension results](extension.json).
This extension was prompted by the first run.

## How different were the observers?

- [A](switches.py) receives an anonymous byte. Every tap depends on the
  data and on the borrowed bits, mixed by an invertible binary affine
  transform. From repeated readings A learns a basis of parity checks
  unchanged by the loan. It enumerates balanced functions of that basis,
  minimizing the number of transitions on which the reading changes.
  The first two classes admit 15 and 435 balanced cuts respectively,
  of which 8 and 64 can complete the old sensor. Three-way products
  expand the search to all 6,435 balanced cuts and all 128 valid ones.
  Training considers 15, 1,023 or 16,383 nonzero coefficient choices
  before balance filtering on the four-dimensional basis.
- [B](waves.py) receives 20 real values. The simulator densely mixes
  one indicator per state with four signs from the loan. B finds the
  space perpendicular to the differences between repeated readings.
  It centers and whitens the resulting signal, then fits the direction
  of least squared temporal change at unit variance and thresholds it at
  its training mean. The indicator encoding gives B enough capacity to
  represent arbitrary scores on these 16 states. B never receives the
  indicator labels, A's circuits or the hidden coordinate changes.

The two programs exchange no data, candidate lists, tokens, fitted
parameters or search instructions. Both receive two readings of each
endpoint with different loans, and both know which endpoints constitute
a transition. Both are designed to favor persistence. Equal example
counts leave different bandwidth and computational costs.

The [world generator](worlds.py) draws an invertible change of coordinates
that preserves opposites. It can then reverse every coordinate according
to a quadratic or cubic condition that is itself unchanged by reversal.
Each transformation is reversible. In latent coordinates the four bits
flip independently with probabilities 4%, 15%, 27% and 40%. Each
observer draws independent starting states, transitions and loan values.

Designers supplied this process and both sets of learning assumptions.
Training can visit every data state. Five loan settings per observer
are available in training. The other eleven combinations are withheld.
The experiment tests single-reading deployment and agreement across
representations on a finite population. It does not test generalization
to unseen concepts, spontaneous agreement on a goal or universality.

## What the controls tell us

**How much choice was there?** The [exact evaluator](evaluate_cuts.py)
enumerates the 6,435 balanced partitions up to complement and weights
all 256 directed state pairs using integer transition probabilities.
There is exactly one best balanced cut at 4% disagreement in each open
world, and four best cuts at 16% in the tied case. The binary circuit
has to be able to express that optimum. On the cubic world its best
two-way population loss is 17.8% and its best valid loss is 18.081%.
The population optimum within that restricted class fails to split all
opposites. The 25/32 valid fits are a finite-sample result.

**What does the spectrum miss?** The exchange control relabels B's
actual transition endpoints by swapping two latent coordinates. The
symmetric transition counts are identical up to a simultaneous row and
column permutation, with exactly the same eigenvalues. Both observers
recover their own slow bit in 32/32 worlds, disagreeing on eight of
sixteen states each time. The [follow-up](followup.py) restores 32/32
agreements by giving the evaluator the correct inverse permutation.
This distinguishes agreement in a fixed frame from equivalence after
a known relabeling. Eigenvalues alone cannot supply that alignment.

**What is the baseline?** Two independent uniform valid partitions
match with probability 1/128. That distribution is much wider than the
actual target generator. Exact enumeration of its 1,344 coordinate
matrices gives independent target coincidence probabilities of 1/8,
1/56 and 1/56 for linear, quadratic and cubic worlds. Those calculations
are reference distributions. The paired observers face the same target
in the main runs, so these probabilities are not p-values.

## Lab connections and verification

The [Lab dependency query](../../../../../../_refactor/GRAPH.md) traced the
[earlier atlas](../../geometry/geometry_of_knowability/atlas.py) to the shared
[formula](../../../../../../_lib/formula.py). Neither new learner imports it.
The earlier [Q34 report](../../../../../../FORMULA/baselines/v2_2/q34_platonic/VERDICT.md)
compares spectra and correspondence on common anchors. The swap
control asks directly which partitions the same spectrum can support.
[Complementary observers](../../geometry/complementary_observers/README.md) used
matched rows to make joint predictions. Here correspondence is withheld
until evaluation. These are methodological connections, with no claim
of revalidating the earlier embedding results.

[Lean](Independent.lean) checks the exact opposite-pair criterion,
global sign alignment, a pair of valid but different cuts, reversible
coordinate changes, and expressivity obstructions on restricted inputs.
On a plane the quadratic target reduces to the product of two bits.
On a three-dimensional slice the cubic target is the product of three.
Linear changes of input preserve the respective upper degree bounds.
The numerical fits and the population enumeration are outside Lean.
[FormalGen](verify.py) checks ten theorem dependencies, two linked
receipts and replays both stages.

Primary calibration verified 8,192 cached state and loan rows plus
2,048 original sensor phase trials. The extension repeats the same
counts on fresh devices. Each extraction disturbs four phase cells,
reads out the two simulated sensor arrays, uncomputes the meters and
checks byte equality and SHA-256 restoration. The learning algorithms
run in ordinary software. This is a simulated measurement test.

The primary compact rows are seed, target A, target B, parity, products
and real cut. Extension rows are seed, target, products, three-way and
real cut. Null denotes an invalid reading. State i occupies bit i.
In the shuffle control the original target is retained as a reference.
In the tied control it is just one of the four optima.

Use a managed disk scratch environment with Python 3.14, NumPy 2.3.5,
single-threaded BLAS and the Lab Lean 4.35.0 pin. Only explicit --write
options update reports or receipts.

```sh
python3 -B -m unittest -v test_independent
python3 -B run.py --check
python3 -B followup.py --check
lean Independent.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Remove the common preference for persistence. Give one learner a
prediction task and the other a control task, then test whether either
bit transfers to the other's task on new states.

carrier: catalytic_tape
geometry: binary partitions, continuous projections and transition spectra
tape-native loop: borrow, disturb, sense, uncompute, restore, verify and fit
repro: python3 -B verify.py
hardware dependency: none
