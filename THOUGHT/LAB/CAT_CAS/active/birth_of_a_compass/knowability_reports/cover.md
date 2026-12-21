# A detector can be certain while its explanation stays ambiguous

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, derive a path evaluator and test aggregation from stock collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one finite primitive, unknown reversible slot, stock lamps

Research-Gate: diagnostic constructive theorem, falsification and finite transfer

**Six two-input devices and 99 stock readings sufficed to identify a
rule in the supplied language.** With that rule the learner verified
all 56 fresh tables, including 24 four-input worlds. It built 124 new
detectors. In two deliberately constructed paths it acquired seven
successive dependent distinctions in opposite orientations. The learner
had to build the detectors for those worlds from the primitive operations.

The learner received an opaque callable primitive through a terminal
sensor, its arity, the two stock labels and a stable device identifier.
The hidden devices are stationary in the sense specified below. The
evaluator alone received the product table, size and guaranteed input.

[Moonshot](GROWTH_TEST.md) · [First protocol](COVER_TEST.md) 5be5da774 ·
[Interpreter](cover.py) initially d204a3933 · [First ledger](cover_stream.jsonl) ·
[Induction protocol](INDUCTION_TEST.md) 06098b770 ·
[Induction](induction.py) 4ad509980 · [Transfer ledger](induction_results.json)

Run here with assertions enabled.

```sh
python3 -B audit_cover.py check
python3 -B audit_induction.py check
python3 -B check_induction.py
```

## The failure that explains the rule

In case 442 of the first ledger the two samples F(a,a) and F(a,b)
both returned a under the question F(a,?). Trusting that one positive
made the learner merge states 2 and 4. A second question F(?,b)
recognized state 2 alone. In fact F(F(a,a),b) returns a and
F(F(a,b),b) does not. The decision changes a prediction that can
be checked at the lamp.

Which question should we trust before we know which input transmits
distinctions? A test that works under each possible wiring is enough.
Different tests can supply the evidence in different wirings.
The learner can keep both explanations and still act.

## The mathematical contract

One operation F of arity d acts on a finite reachable set. For at
least one fixed slot j, varying that input with all partners fixed is
a permutation, for every setting of the partners. Each public device
keeps at least one such slot across episodes. Different devices need
not agree. The other slots can lose information. Stock lamps test exact
equality to a or b. All recipes can be prepared from those stocks.

When two stock tuples differing only at slot j both activate the same
lamp, j is impossible. Keep the remaining possibilities. A successful
recipe containing a sample q yields candidate tests by replacing one
occurrence of q with a hole. The path to that hole is a word of input
indices. For a possible slot j, a path using j throughout is a
composition of permutations if j is the true slot. Matching its final
stock then determines the input uniquely. A bundle is safe if for
**every** surviving j **some** test in the bundle has this property.
For any actual wiring, the corresponding test distinguishes q from
every different state. Requiring all observed lamp matches is sound
even if other tests accept several states. This is a sufficient
criterion. Particular devices can support additional safe tests.

### Why a bundle exists for every reachable sample

Fix one actual permuting slot h. Follow h down the sample's recipe to
a stock. This gives a sequence of permutations from the stock to the
sample with grounded partners. Each inverse is a finite positive power
of the same permutation. Inverting the sequence gives a test entirely
along h that reaches the stock. For any other possible j, insert q
at j and vary h until the output is a. Such a partner exists by
surjectivity on the finite reachable set. It too has a ground recipe.
This supplies a one-step test for the hypothetical j, even if the real
operation is lossy there. The proof requires neither the table nor
the partner to be known by the learner.

The interpreter first uses successful experiments and extensions of old
tests. Its fallback enumerates ground partners and hole contexts by
size. With unbounded resources the preceding argument guarantees it
can name any unrecognized sample. Each new name adds a distinct state.
Closing the representatives under F therefore terminates and determines
every finite recipe. The implementation is capped. This theorem gives
no useful worst-case time bound.

## How the rule itself was learned

The first census supplied the path predicate and the coverage condition.
For the second, the learner measured the six binary operations on two
states having at least one permuting input. It tried all seven hole
paths of length zero through two with fixed partner a. Each profile
records which words send both stocks to the same observed stock.
The largest collision sets by inclusion left two distinct profiles.
Each spared exactly one single-letter word, identifying a possible
distinguished input. Removing all occurrences of those two maximal
profiles left the induction procedure unable to assign the roles,
and it withheld the rule.

Search over 66 labeled machines with one or two states and start
state zero found a unique smallest evaluator for the uncollapsed words.
It starts accepting. Taking the distinguished input preserves that
state. One mismatch enters a rejecting state and neither symbol can
leave it. This gives the path predicate by induction on arbitrary
length. The search alphabet was already reduced to whether an input
matches a candidate index. That supplied symmetry permits extrapolation
to new arities.

For each of 127 nonempty groups of observed words the learner asked
whether any training device collapsed the entire group. Of nine
combinations of Boolean reductions only **any test within each
profile, then all profiles** fit the unrefuted groups. Why can such
tiny examples decide this? The corpus includes both projections. For
a projection onto j, a context preserves the distinction between a
and b exactly when its hole path always follows j. Every other path
loses it. No device permuting j can lose more paths. This explains
the maximal collision profiles and supplies a structural proof beyond
the training bound. The three- and four-input claim follows from the
permutation argument above, independently of the empirical fit.

The learned evaluator and reductions control the second run. We still
supplied the permutation promise, calibration tasks, choice of maximal
profiles, machine and reduction languages, syntax for substitution,
greedy collection of new contributions, collision filter and closure
loop. The learner did not invent that search language. Device memory
persists within each stream. The induction program persists across the
56 transfer cases. Changing the guaranteed slot behind an existing device ID can
invalidate the stored exclusions.

## What was verified

The grader forms every reachable pair of predicted and actual states
and requires a bijection consistent with every product. It checks each
installed detector separately, even if all final predictions agree.
Raw executions restore the preparation tape after every reading.
The independent checker evaluates the saved rules with a stack,
reconstructs calibration collisions and checks all paths through length
eight at arities two through four against the fitted machine.

| First census | Cases | Live certified | Broken first-positive detectors, by episode | Wrong first-positive tables | One-step refusals |
|---|---:|---:|---:|---:|---:|
| Cold binary and transposed | 432 | 432 | 76 | 0 | 0 |
| Interleaved binary and ternary | 70 | 70 | 43 | 19 | 39 |
| Constructed paths | 6 | 6 | 0 | 0 | 6 |

The cold census counts orientations separately even when the resulting
table is identical. Seventy-six cold episodes illustrate why a correct
final table alone is a weak check. In the live stream, 25 episodes
finished with multiple possible slots. All five devices ended with
the correct unique slot. On the constructed paths the certified depths
were 2, 5 and 9 in either orientation. Each parent deletion blocks that
meaning up to complement and permits other cells to be explored.
The learned rule on the two fresh size-ten paths attained depth 7,
matching the structural ceiling in each orientation. These are designed
examples. There is no new general depth record.

| First census bill | Live | Memory erased | Slot given | One step | First positive |
|---|---:|---:|---:|---:|---:|
| Cold | 255424 | 255424 | 252192 | 255424 | 252192 |
| Stream | 281954 | 348336 | 264841 | 214476 | 240968 |
| Paths | 69142 | 69142 | 69142 | 3792 | 69142 |

One-step bills include refusals and first-positive bills include errors.
Memory was unnecessary for correctness in this census. Each bill counts
one unit per reading or primitive operation including restoration and
512 per extra stock lamp per episode. The comparisons are descriptive.
The previous optimization stop remains in force.

| Second census | Cases | Reads | Operations | Bill |
|---|---:|---:|---:|---:|
| Calibration | 6 | 99 | 270 | 3441 |
| Fresh tables | 54 | 21395 | 143894 | 192937 |
| Fresh paths | 2 | 1028 | 24628 | 26680 |

The 124 learned detectors used 76 single, 30 double, 10 triple and
8 four-test bundles. The two transfer groups used 344,807 query bytes
and considered 1,361 proposals. Search arithmetic, storage and independent
verification are outside the physical tariff. Replay of the first study
took 2.39 seconds elapsed, 2.30 CPU seconds, 22,040 KiB peak process RSS.
Replay of the second took 0.37 seconds elapsed, 0.28 CPU seconds, 19,060
KiB peak. No inference of runtime advantage.

The board was checked. OpenCode Go could not obtain managed Scratch.
All code, analysis and verification were local.
