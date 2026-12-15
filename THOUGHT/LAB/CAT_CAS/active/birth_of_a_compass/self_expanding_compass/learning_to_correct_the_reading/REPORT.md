# A Compass that can correct its own reference

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution

**Nine contacts suffice on all 16 fresh four-port decks. Eight cannot
guarantee recovery.** The reader identified the map, the pulse polarity,
the location of a faulty contact and its quarter-turn displacement in
all 286,974 distinct cases. The reference itself could be wrong.
[Reader 64](../learning_to_question_the_instrument/REPORT.md) could
decline a faulty reading with a reliable reference. Here the contract
requires an answer. No more than one contact may be faulty.

The strongest lesson about learning came from a loss. A programmer
can use the same price formula and prioritize the worst branch.
That rule solved all 16 decks with **814 fewer clean contacts**.
One failed transfer needs different measurements. Another needs
a different search strategy. We can now exhibit both kinds of failure.

## What phase buys

Each measurement sums three bits with gains 112 or 212. An unknown
rotation and reflection act on the whole run. Multiply the later
complex sample by the conjugate of the first. The rotation cancels.
Fold the angle to remove the reflection. A one-tick reference pulse
moves the four possible residues off the reflection axis. The ticks
1, 3, 7 and 5 now encode the four replies 0, 1, 2 and 3. The sign
of the pulse remains a hidden variable to infer along with the map.

Write h for that sign. In quarter turns the decoded reply is

    y = h (current count - reference count + current fault - reference fault) mod 4.

A wrong later contact changes one reply. A wrong reference changes
**every** reply by the same amount. Instead of trusting an origin,
keep three displaced origins per candidate as explanations that have
spent their fault. Also keep a clean candidate until its first mismatch,
then charge that mismatch. Require a single surviving message. A
decoder can reconstruct the fault from the observed path and that
message. No residual means no fault, one nonzero residual locates a
later fault, and a constant nonzero residual over at least two data
replies locates a faulty reference. Undo h and the reference sign to
recover the physical displacement. The locator gets no injected label.

A constant choice of gain fails for a reason. Complementing the word
and reversing h changes the predictions by zero on 112 and by a fixed
nonzero residue on 212. All base questions leave a clean collision.
One edited second contact can be erased by one substitution. Editing
every later contact can be mimicked by a faulty reference. Alternation
breaks those particular collisions and worked on all 16 four-port decks.

## What the reader learned

[Reader 22](../learning_what_to_remember/) supplied the three-state
discrepancy machine. A separate interpreter ran it on 422 suffixes
counted with their starting states, 1,132 transitions in all. Across
alphabets of 2, 3 and 5 symbols and lengths zero to three the learner
fit the difference in live string counts. Of 162 candidate programs,
two survived. Both gave the same price, **(q − 1)t**, for the extra
future histories of a clean candidate over a spent one. Four symbols
and the longer horizons were held out.

The two programs used different rankings. Both finished 27 of the
96 synthetic games. The sum of squares left 1,620 ambiguous terminal
histories against 1,657 for peak load, so it won the training tie.
It also spent 415,389 label inspections against 414,871. The ranking
choice did not transfer as well as the price. A hard-coded copy of
the price and score reproduces the policy.

The weight writer changed the last instruction from 29 to 77. Unmount
and install changed 176 values each. Inversion and reinstall changed
176 each in reverse. Reading the instructions cost 58, 48 and 58
observations before, during and after. The prior 56 bits, all 1,016
protected readings and the projected image survived. Rollback restored
the entire previous image byte for byte. The gains are still read from
the separate Reader 64 parent. The new byte alone cannot run the system.

Engineers supplied the fault classes, the two gains inherited from
Reader 64, the scoring grammar, the search engine, reference selection,
bounds, addressable world family, measurement simulator and locator.
The reader fit the price and selected the score. Its policy generated
the question trees from public possibilities with no hidden target
revealed. This is a reversible software experiment using the Lab's
.holo carrier. It does not demonstrate autonomous acquisition of the
fault model, general self-improvement or neural weight training.

## Frozen results

The [protocol](protocol.md) and executable programs were fixed at
`8ed29a16c` before generating the fresh decks. The reused finite families
are public. Only the menus and presentation are new. Trials cover all messages, every fault time and three nonzero
shifts. Verification checks both reflections with 0 and ±0.45 ticks
of alternating jitter on all 960 local physical combinations, 5,760
checks, then exhausts the adaptive paths through that alphabet.
The minimum remaining margin was 0.1 tick. Shared rotation cancels
algebraically. The data are simulated.

| Family | Total limit | Complete decks | Clean | Bad first | Bad later | Correct and located |
|---|---:|---:|---:|---:|---:|---:|
| Four ports | 9 | 16/16 | 12,288 | 36,864 | 237,822 | 286,974 |
| Five ports | 11 | 3/3 | 23,040 | 69,120 | 574,716 | 666,876 |
| Six handles with a link | 11 | 5/6 | 2,020 | 6,060 | 38,406 | 46,486 |
| Sparse networks | 7 | 10/24 | 546 | 1,638 | 7,536 | 9,720 |

Only complete decks contribute to event counts. A failed search has
zero deployments. On four ports, 344,064 padded histories reduce to
286,974 actual events because a fault after stopping cannot happen.
The repeated decks use the same 384 maps with two polarities. Enumerated cases within a deck are dependent.
The trusted-reference control solved all 16 under its own assumption.
Corrupting that reference produced 33,472 wrong answers, 3,392 refusals
and **zero correct**. This comparison isolates an assumption that can
silently invalidate a successful test.

No complete plan at eight contacts for four ports, ten for five
ports or ten for the linked family. No solution on the 24 deliberately
blinded sparse decks or the six panels with the all-zero word. On the
zero word the pulse sign cannot be recovered. The search failures
at ten on five ports leave feasibility open.

| Rule | Four ports | Clean contacts | Five ports | Linked | Sparse |
|---|---:|---:|---:|---:|---:|
| Learned sum of squares | 16 | 91,562 | 3 | 5 | 10 |
| Peak volume | 16 | 90,748 | 3 | 5 | 10 |
| Fixed six-to-one | 16 | 92,304 | 3 | 5 | 11 |
| Equal row weights | 16 | 98,304 | 3 | 5 | 8 |
| Worst fraction of both bounds | 16 | 91,966 | 3 | 5 | 9 |
| Alternating gains | 16 | 92,944 | 3 | 5 | 8 |
| Learned greedy | 16 | 91,562 | 0 | 2 | 3 |

Clean contact totals in this table refer only to the four-port decks.
Peak won all 16 paired comparisons against the learned score and all
three on five ports. The learned score beat fixed six and equal weights
on all 16. With one choice per node the four-port coverage counts were
16 learned, 16 peak, 14 fixed six and 5 equal. With up to three choices,
the learned and peak rules needed no backtracking on four ports.
Removing the additional clean-row cap retained coverage. Reordering
the decks and reversing the word lists kept all 16 solved with 91,084
clean contacts. Base only, all later edits and one early edit each
solved zero.

## Why nine and eleven

For k data replies after the reference and k at least two, each message
can generate 1+3k clean or single-substitution histories and three
constant-shift histories. This holds adaptively. At the first differing
reply the prescribed question is still the same. Extend an early stop
with ignored readings to count fixed-length histories. Distinct messages
must have disjoint histories. One can fix the nuisance rotation to align
references and choose the reflection so that its product with h is fixed.
Even full complex samples must work on this subfamily with zero jitter.

At seven data replies, 768 × 22 = 16,896 exceeds 4⁷ = 16,384 even
with a reliable reference. With reference faults that grows to 19,200.
Eight replies permit 65,536 and require 21,504. The actual trees prove
attainability on these decks. If a reference fault and a later fault
could occur together, 768 × 4 × 25 = 76,800 would exceed that budget.

A state with a clean and b spent rows demands a(1+3t)+b suffixes with
t readings left. If x clean and z spent predict one particular reply,
that child retains x clean and a−x+z spent. With r=t−1 steps left,
its demand is **a+3rx+z**. Sum over the four children and the original
demand returns. The search uses this engineered feasibility test even
in controls. At least one child keeps ceil(a/4) clean rows. The free
splitter's clean upper bounds for t from zero through eight are
1, 1, 1, 4, 16, 64, 214, 744, 2620. Explicit splits agree through t=4.

For six handles, every single edge among 15 is a possible word in
both polarities. Follow the all-zero reply path for nine contacts,
including the reference. A singleton touched once can hide that
reading with its one fault. If untouched, it still has a fault
available. With u untouched, v touched once and w touched at least
twice, u+v+w=15 and v+2w≤27. The last question needs at least
8u+2v≥6 distinguishable continuations, but only four exist. Earlier
termination cannot help. Eleven contacts are necessary and sufficient
on each of the five solved linked decks.

[FormalGen](formal65.py) and [Lean](Pressure.lean) verified six
locked arithmetic statements. All six statement mutations were
rejected. The kernel certificate is
`b98c35779f7cafc2c69ee8c82c10a722e91259f7403e3d27d3bce2d7c63fd26d`.
The correspondence between physical faults and histories is argued
above and tested independently. The proofs do not certify the solver.

## Two failures with opposite remedies

The following [pair audit](witness65.py) is exploratory. It was
added after the frozen run and had no role in induction or selection.
For two messages compare the raw signed counts modulo four, allowing a
constant offset for the unknown origin. Count a triple if *either*
available gain can break that offset. With at most two such triples,
assign the first exceptional triple to one rival's fault and the second
to the other's. An adversary can make all readings coincide. Each
triple can be asked only once. The common history survives adaptive
question choice and a fault on the reference itself.

**Menu 53 has no solution at any depth with these questions.** The
word 512 has only site 9 active. Its two polarities agree on all but
triples 42 and 54, indexed from zero. The other four triples touching
site 9 give it weight two under both gains. A half turn is unchanged
by polarity reversal. The learned search spent all 41,208 allowed
visits on this deck. More search cannot repair the missing distinction.
The audit found analogous witnesses in all 24 blind controls.

**Menu 94 has a solution inside the existing budget.** The learned
ranking missed it, while peak and fixed six solved it. Of the other
13 sparse misses, menu 88 needs 272 × 22 = 5,984 histories in a
4,096-history space. Twelve remain open. No conclusion of sufficiency
follows merely because a pair has three distinguishing triples.

## Costs and reproduction

The four-port plans inspected 155,230,976 response labels and scored
14,920,000 eligible questions across 131,255 internal nodes. The compact
five-integer records alone take 2,625,100 bytes. The planner evaluated
1,572,864 raw entries before anchoring and transformed the same number.
Replaying the actual events consumed 2,390,326 contacts or 7,170,978
individual site readings including 685,552 edited contacts. Localization
used 2,103,352 comparisons with the selected messages. These are verifier
and deployment costs separately from the up-front tree construction.

| Panel | Labels inspected | Questions scored | Backtracks | Actual contacts | Locator comparisons |
|---|---:|---:|---:|---:|---:|
| Five ports | 681,612,800 | 53,030,812 | 1,230 | 6,735,476 | 6,068,600 |
| Linked | 31,399,560 | 4,587,714 | 13,131 | 373,532 | 327,046 |
| Sparse | 17,099,560 | 2,224,424 | 2,522 | 61,732 | 52,012 |

Costs include failed planning attempts. Each sparse family also has
eleven supplied openings. Four-port alternation scored 7,756,386
questions but still built both histograms. The peak rule inspected
155,550,208 labels. The exploratory audit compared 92,925,650 raw
gain entries across pairs. No claim of a net computation speedup.
The full 104-panel, 566-arm run took 99.66 seconds here. A separate
cold replay including training took 126.95 seconds, 64.65 user and
5.58 system seconds, peak RSS 512,052 KiB. Timing is machine dependent.

Use the Lab Python with the launcher's managed disk Scratch variable
`AGS_LAB_SCRATCH` and the Lean toolchain on PATH. From this directory run

```sh
python -B run65.py check
python -B witness65.py check
python -B formal65.py
```

[Training](school65.holo), [reader](reader65.holo), [trial](results65.holo)
and [audit](witness65.holo) are sealed with adjacent SHA-256 files.
The first command rebuilt every plan, including all 304 completed
arm runs, and reproduced the entire result packet byte for byte. The
audit also reproduced its exact packet. OpenCode Go DeepSeek Flash
provided four exploration and four implementation proposals. The
coordinator implemented and tested the integration, kept actual
reply words distinct when states coincided, handled early stops and
used the physical odd-tick pulse in the replay.

## The next experiment

Can the Compass learn whether to change its questions or its search
from the shape of its own failures? Give it anonymous menus, a choice
of possible edits, a charge for making each one and no failure labels.
Withhold both known remedies. Score on fresh instances with proven
collisions, known solutions and unknown status. A successful reader
would generate a witness or a repair, test its effect before trusting
it, and leave the inherited reader intact when the change fails.

carrier: catalytic_tape
geometry: separate all explanations for the same observed history with one faulty contact
tape-native loop: reload the reader, change its instruction, run paired experiments, reverse the change and compare bytes
repro: python -B run65.py check
hardware dependency: none
