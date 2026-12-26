# Can local observations teach a reader whether to trust a message?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability

Start from [the paid fleet](../forecast_validation/README.md) at
`3653cf45`. Its learned step schedule required simulated outcome
probabilities for training. Keep all those results fixed. Try to
learn from observations before the untried interventions. Do not
give a learner any correctness bits, hidden phase or target outcomes.

## First establish what can be learned

Assume the same 2,772 balanced words partitioned into 71 classes by
cyclic translation, reflection and global sign. A single unknown word
stays in place for the whole event. Draw it uniformly within a class.
The repeated intervention is the reader's learned full-rank setting.
Each trial uses fresh wiring and sensor noise. The fixed phase relation
within an event matters.

1. Find how many distinct population laws remain on blocks of length
   0, 1, 2 and so on. In particular, can two readings distinguish
   all pure classes? The [pair spectrum note](../../../../_refactor/CLOCK_SPECTRUM.md)
   covers binary marks. Here the single neutral site and global sign
   change the problem.
2. Allow an arbitrary mixture of classes conditional on the received
   message. Determine the rank of its observation map. Find the first
   order that identifies the full mixing law and the first order that
   identifies the probability each particular packet is correct.
   Exhibit explicit indistinguishable probability measures at a
   deficient order. Verify lower and upper rank bounds independently.
3. If the hidden word is redrawn with a fresh orientation for every
   reply, check whether *any* length can recover the missing information.
   Keep this control separate from reordering sites consistently.
4. Compare estimating correctness with learning the expected value
   of acting on a packet. The latter may require only a projection of
   the law. Look for an observable target sufficient for decisions even
   when the calibration map has a nontrivial kernel.

## Then test a reader that has no teacher

After the geometry is established, register the finite comparisons,
budgets and random streams before generation. Start with paid readings
and a seven-bit packet, preserving the anonymous observers. Test the
previous fixed and supervised schedules, local-only readers and equal
total measurement budgets. Require changes of reliability without
supplying a boundary flag. Report error and gain, abstentions and
all learning expenses. Distinguish a population identification result
from useful performance at a finite budget. Keep the simulated truth
on the scorer side of the decision lock.

## Next step

carrier: catalytic_tape
geometry: rotation classes of balanced patterns and the laws of repeated observations
tape-native loop: borrow, apply XOR phase changes, read, reverse, verify, update
repro: python3 -B run_trust.py check
hardware dependency: none
