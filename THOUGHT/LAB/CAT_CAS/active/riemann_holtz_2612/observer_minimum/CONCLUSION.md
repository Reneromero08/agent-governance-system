# Predicting the future and recovering the past have different costs

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B recovery.py
Research-Gate: diagnostic synthesis of closed comparisons and exact recovery bounds

[Persistent objective](GOAL.md) · [Finite observer compiler and clock codec](recovery.py)

**Decision.** We can derive the smallest discrete predictive state from the
question and allowed actions. Minimizing it did not deliver a repeatable
end-to-end advantage across the registered workloads. The speed tests closed
under their original rules. A smaller representation helped on some dense
existence queries. It lost on every tested guest counting job. There is no
general impossibility claim about other algorithms.

## The constructive rule

Supply a finite set of possible initial states, a reading at each state and
a common list of deterministic total actions mapping the set into itself.
First group states by current reading. Repeatedly split each group by
the list of groups reached under each action. After j refinements two
states are together precisely when every word of length at most j gives
equal readings. This follows by stripping the first action off each
nonempty word. Each strict refinement increases the group count. With
S states the process stabilizes within S passes, and further observations
cannot split a stable group.

Number the final groups. A group label and an action give one well-defined
next group. Any exact online observer with no reread must assign distinct
states to different groups, since a distinguishing word would otherwise
force the same answer. This proves both achievability and minimality.
The geometry here is a labeled transition graph. It need not be a smooth
space or have a Euclidean metric. If valid controls depend on history,
include the relevant controller state and specify how legality is observed
before applying this rule.

`Machine(readings, actions)` implements this construction. Its `encode[x][0]`
initializes the observer. The `trace` generator reads the initial output
and one output per action. `distinguish` independently searches the raw
pair graph for a shortest separating word. For three states, two actions
and a Boolean reading, every one of 5,832 machines and 17,496 unordered
pair tests agreed. The empty word is a valid separator. No separator
means no permitted experiment could tell the pair apart.

With A actions and C classes, the predictive label needs ceil(log₂ C)
bits. The compiled table also costs AC destination labels, C outputs
and an initial encoder for S states. Construction here takes at most
S passes over S signatures of length A+1 using dictionary grouping.
The Python verifier retains additional source and recovery tables. Pair
search can explore S² pairs and copies witness paths. Those costs prevent
treating a finite truth table as free advice for larger systems. No speed
claim is based on this compiler.

## What has to survive for restoration?

Let F be the largest number of initial states in one predictive class.
If the original must be recovered exactly, with no accessible copy or
other channel, a separate fixed-width residual alongside the exact class
label needs **ceil(log₂ F)** bits. Assign each member its ordinal inside
its class. This attains the bound, as `Machine.encode` and `decode` do.

To see why arbitrary dirty bits cannot lower that bound, fix the largest
class. A machine borrowing b unknown bits must distinguish F·2^b initial
pairs if it must recover both the source and those exact borrowed bits.
With the predictive label fixed, r residual bits and b tape bits have
only 2^(r+b) possibilities. The b cancels. This argument counts every
surviving side channel, including control state, as residual. It applies
at the split, before any further actions. Initializing a known blank
register would be an additional resource.

If the source remains readable, retain it and charge its storage and any
reread instead. If only the borrowed tape must be restored and inputs may
be discarded, the residual bound for source recovery does not apply.
If field boundaries are free to change, a joint rank of the source can
use ceil(log₂ S) bits in total. Adding the two separately rounded widths
would then overstate the minimum. Permutation actions induce permutations
on the quotient by finite surjectivity. One can undo the command sequence
before using the saved residual. This requires the inverse commands or
access to the sequence. Noninvertible actions can require further history.

## Exact clock implementation

For the half-window clock with N hands on 2m slots, let d be its signed
opposite-bin differences. Every pair has counts

    (max(dᵢ,0)+zᵢ, max(−dᵢ,0)+zᵢ),    zᵢ ≥ 0.

The hidden population in pairs is t=(N−Σ|dᵢ|)/2. The number of histograms
behind d is binom(t+m−1,m−1), by placing m−1 separators among t units.
It is largest at t=floor(N/2), attained even for odd N by a single unit
difference. The source here is an anonymous histogram. A labeled list of
hands would require preserving more information.

| Slots and hands | Predict all counts | Separate residual | Both fields | Joint histogram |
|---|---:|---:|---:|---:|
| 64 and 128 | 138 bits | 84 bits | 222 bits | 171 bits |
| 1024 and 2048 | 2,272 bits | 1,404 bits | 3,676 bits | 2,814 bits |

`Clock.split` ranks d and the hidden composition. `move` acts on the
prediction code alone. `recover` reconstructs every bin after inverse
motion. To rank the signed vector, let D(m,N) count vectors whose unused
population is nonnegative and even. Start with D(0,N)=1 for even N and
zero otherwise. Adding one coordinate multiplies the generating series
by (1+z)/(1−z), giving

    D(m,N) = D(m−1,N) + D(m,N−1) + D(m−1,N−1)

with negative indices zero. Reverse this recurrence one row at a time
and enumerate each coordinate in order 0,+1,−1,+2,−2,… . Each choice
has exactly the remaining suffix count as its block size. Subtracting
block sizes inverts the ranking. The composition code ranks separator
positions in increasing order by summing binom(positionᵢ,i), starting
positions at zero and i at one. Grouping by the largest separator proves
this formula and gives the greedy inverse.

The reference uses O(mN) integer operations per conversion and O(N+m)
integer slots, including rows of counts as wide as the code. Index
arithmetic and reconstruction use exact integers. No calibration or dirty
bits enter. This is a bit-exact feasibility check, with expensive temporary
workspace. A direct histogram keeps an O(1) cursor update. Timing a fresh
rank and unrank at every step has no operation-count case against that
baseline. The earlier guest measured the practical array representation.
It never measured a 138-bit packed kernel.

The codec recovered 12,173 small histograms and checked both directions.
At each registered scale it also recovered random, balanced, concentrated
opposite and single-slot histograms, reversed a move, and checked boundary
and random predictive ranks. Python keeps the reference input for the
assertions. Recovery itself only receives the two codes and public sizes.

## Evidence and stopping decisions

| Question | Evidence | What survived |
|---|---|---|
| How many hands are in the moving half? | [QEMU, six boots and four rows](README.md) | Direct rolling or prepared counts won all 24 comparisons. Zero borrowed bits. |
| Which nonlinear phase histories can one bit distinguish? | [Proof and reversible replay](SHEAR.md) | The direct moment method can use identical transitions. All 75 inverse tests restored the source. |
| Is any hand in a fixed-width window at an arbitrary start? | [Host CPU, seven seeds and nine rows](OCCUPANCY.md) | Four rows cleared the margin, including all three dense rows. Five missed. The direct endpoint method has the same asymptotic cost. |

The two [clock](../../../../_research/gates/observer-minimum/001.result.json)
and [occupancy](../../../../_research/gates/observer-minimum/002.result.json)
receipts bind their respective sources, raw observations and scores through
hashes. Their reports include setup, readout, control, precision, calibration,
storage, output checks and the boundary between timing and harness work.
The host result does not establish a guest advantage. Neither study borrowed
dirty memory. The result does not demonstrate a catalytic speedup.

Replay from this directory with Python and NumPy. The commands check the
committed measurements without launching new trials.

```sh
python3 -B recovery.py
python3 -B windows.py
python3 -B run.py --verify
python3 -B shear.py
python3 -B occupancy_states.py
python3 -B occupancy_audit.py
python3 -B occupancy.py --verify
```
