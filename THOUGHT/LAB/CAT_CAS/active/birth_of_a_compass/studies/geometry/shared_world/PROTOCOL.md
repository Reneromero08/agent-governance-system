# Can two calibrated observers tell whether they share a world?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This calibration resolves a decision about evidence for a shared system.
Freeze the design before measuring. Keep three questions distinct.

1. Do the local sums have the same root on the measured primes?
2. Can one observer convey a private choice to the other through its
   effect on the receiver's reading? Test both directions.
3. Do they reach a single physical register? Never certify this from
   transcript agreement if a separate implementation reproduces it.

## Local evidence

Use the [calibration run](../intervention_calibration/README.md) stream
and its three distinct primes per presentation in the existing order.
There are 16 seeds, 20 blocks of 100, six repeated twin pairs and 3,200
coherent replacements among 32,000 reports. Only the simulator sees
the preparation x, report y and injection status. No ordinary report,
capped exponents or list of alternative sums goes to either observer.

For each block and prime draw a separate random permutation for each
observer using independent Random streams seeded 674001 and 674002.
Draw in ascending panel order for primes from 5 through 53.
The observers share the modulus, meaning of the two readouts and
operation law. Each independently runs the previous paired walk with
initial guess zero on local copies. Extract the second-term root from
the first purchased single-pulse hit and the recovered table. Keep
the local maps private. Compare only the roots after local inference.
Reprice each simulation in full even if an identical calibration is
reused. Require replay from purchased replies. Abstain if calibration
fails. No roots or executed coefficients from the simulator may be
used to plan challenges.

## Controlled exchange

A new capability lets the receiver read after a sender's pulse and its
own pulse on a fresh preparation. Exactly two pulses and one second-term
bit per round. There is no direct message or feedback during a round.
The sender's label and secret are unavailable to the receiver. Only the
evaluator compares the decoded bit to the secret. Run all rounds.

At each prime, for each direction, run eight rounds with the public
alphabet (0,1), then eight with fresh ordered pairs drawn uniformly
without replacement within each pair from 2 through p-1. Use Random
streams 674003 for alphabets, 674004 for independent fair sender choices
and 674005 for independent fair receiver guesses. Match these draws
across conditions. These are reproducible simulated draws.

The sender encodes its bit as one of the two coefficients. If the receiver
guesses coefficient h and its inferred root is r, it applies r-h modulo p
using its own labels. It decodes its guess on a hit and the other bit on
a miss. No sender action is revealed before decoding. A direction passes
a phase only on all 24 bits across the three primes. A phase passes on
both directions. Score both phases and the conjunction with local root
agreement. Report direction totals, decoded bits, cleanly matched
transcripts, costs and abstentions separately. Four credits per pulse.

## Matched conditions

* **Shared** uses a single mutable sum x reached by both.
* **Isolated** uses two separate copies of x without communication.
* **One way** transmits only from A to B.
* **Delayed** forwards the previous sender effect, initially zero for
  each prime, direction and phase.
* **Binary** forwards only coefficients 0 and 1.
* **Relay** keeps two copies of x synchronized by forwarding increments.
* **Shifted** uses the relay with B starting at x sheared by the product
  of all primes through 53. These are different primitive sums.
* **Twin** uses the relay with B starting at y. Only the 3,200 injected
  reports differ from x.
* **Display** leaves the copies isolated but leaks the sender effect
  to the meter, which simulates what a shared register would show.

Primary success requires both phases and local agreement on every
shared case, with no full passes on isolated or one-way cases. Test
the binary failure on the second phase. Check identical paid data for
shared, relay, shifted and display worlds, including local calibration.
A pass on these doubles constrains what the instrument can establish.
The joint pass is an operational observation, never a verdict about
the number of underlying registers.

## Withheld modulus and scope

Separately test prime 59 on all twelve original rows and their shifted
partners, with new independent label permutations (seeds 674006 and
674007). Record failures including a noninvertible first term. Use
the identical-copy relay as a matched control. This tests changing the
measured prime panel. It cannot rule out exact synchronization. Formalize
the decoding rule and the indistinguishability of coupled implementations
under adaptive observations. No claim about independence of real instruments,
model training or metaphysical identity follows from this experiment.

carrier: catalytic_tape
geometry: primitive sums with two independently permuted sets of pulse labels
tape-native loop: borrow, disturb, extract, restore, calibrate, challenge, replay
repro: python3 -B experiment.py --check
hardware dependency: none
