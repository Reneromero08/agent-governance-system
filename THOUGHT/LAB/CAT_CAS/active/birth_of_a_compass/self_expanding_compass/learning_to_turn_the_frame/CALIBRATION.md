# One bit after the sample

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations

**When the question can depend on the sample, one calibration
bit settled all 2,304 cases. The best preselected bit settled
1,536.** This comparison holds for the six possible wirings in
this synthetic experiment. The learner had a public catalogue
of possible actions. Each trial included several sample readings
before the optional reference reading.

## The unknown wiring

The [one-port result](REPORT.md) assumes known actions. For the
same three-cycle probe A we allowed six fixed unknown wirings H.
These are the signed permutations commuting with A, identifying
H with −H. The commanded move g applies H g H⁻¹. The same wiring
governs both the sample and the reference.

A series of nominal moves W on the sample M yields the observation
associated with W Z for Z = H⁻¹ M. This follows from H⁻¹ A H = A.
The reader fit no new parameters. It used its third instruction
on the public union of six models and 384 frames. Equal-output
groups refined from 7 to 102, 168 and finally 192. The [record](wiring.holo)
matches these classes to Z up to global sign. Each final class
still contains twelve possibilities. Of these 192 classes,
48 already settle sign agreement.

The [initial test](WIRING.md) was fixed at c3c85dd2. The learned
procedure priced questions within an experimenter-supplied order
of operations. Resolve the sample class, then condition any
calibration request on whether its members agree. The access
models, reference types and stopping rule were supplied.

| Reference | Decided | Refused | Paid reference readings |
| --- | ---: | ---: | ---: |
| Absent | 576 | 1,728 | 0 |
| Attached to H | 576 | 1,728 | 0 |
| Independently fixed | 2,304 | 0 | 1,728 |

A reference that moves with the wiring yields H⁻¹ H = I in every
model. The reader computed a single achievable class for it.
Even with four available purchases the policy spent nothing on
it. An independently fixed identity reference reveals aspects
of H⁻¹. One reading after swapping ports three and four sufficed
for every ambiguous trial. The full reference reading still left
four possibilities on 1,152 trials, including two distinct wirings.

Greedy, fixed reference order with greedy sample planning,
and revised exact search all achieved these decision counts.
The revised method used 8,640 sample readings, 9,216 elementary
sample moves and 9,216 reversals. Greedy used the same readings
with 10,368 moves and as many reversals. The revised sample
plans cost 1,284 planning units versus 544 for greedy. The
full independent-reference run adds 1,728 swaps and reversals.
The planning objective counts readings. The motion saving
arose among tied plans. Each simulated query checked restoration.

## Why the timing of the bit matters

The [follow-up](BIT.md) is exploratory on the same population.
It keeps the reference swap fixed. The policy chooses a number k,
and the reference returns only whether the absolute first port
equals k. The numerical port value stays inside the instrument.
Each k in {1,2,4} was used 576 times. The remaining 576 trials
needed no calibration. There were no incorrect decisions.
The bit is a limit on the returned calibration message. It excludes
the outbound comparator setting, sample readings, simulation of
the possible worlds and the cost of computing the question.

The three cyclic wirings each have a second version that flips
the fourth sign. The two versions give the same relative-sign
answer. If the first three signs of Z agree, every rotation gives
agreement. Otherwise exactly one of the three cyclic pairs agrees.
The observed sample class determines which pair that is.
The calibration bit asks whether that pair occupies positions
one and two. Even when eight hypotheses survive, they now agree.

| Returned bit chosen before observing the sample | Number of such functions |
| --- | ---: |
| Settles 576 trials | 10 |
| Settles 768 | 24 |
| Settles 864 | 12 |
| Settles 1,152 | 12 |
| Settles 1,536 | 6 |

This [enumeration](bit.holo) allows every Boolean function of
the six wirings as a fixed control and gives it the full sample
class. The adaptive policy can choose a different function in
different classes. Requiring the same function for every class
limits how many distinctions survive. The comparison isolates
that choice, independently of which machine implements it.
A direct program could make the same choice. The binary interface
and the conversion from class labels to legal questions were
supplied by the experimenter.

[FormalGen and Lean](checked_bit.holo) checked the
[finite comparison](Bit.lean) without reported axioms. Six
wirings and four sign patterns give 24 combinations. The best
fixed bit settles 16. The selected comparison settles 24.
[Independent verification](verify_bit.py) checked 96 actual
instances per combination, the conditional wiring frequencies
in every class and the selected comparator on every sample.
The sealed reader and simulations reproduced byte for byte.
The proof covers the small decision table. The correspondence
to the simulated apparatus is an executable check.

## Replay and limits

Use the repository Python environment with Lean 4.35.

```sh
python -B wiring.py check
python -B compare_bit.py check
python -B verify_bit.py check
```

The next test should conceal which reference is trustworthy.
Here the reader knows whether it is fixed or attached.
If the evidence is compatible with both, it must preserve both
families until a legal intervention removes the conflict.
Score the cost of discovering a valid calibration and compare
against a hand-coded exact controller. An independent challenge
is available in Neon's Round 3 suite. It should be scored only
after sealing the interface and supplied controls.

carrier: catalytic_tape
geometry: equal replies under reversible interventions and their surviving families
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
