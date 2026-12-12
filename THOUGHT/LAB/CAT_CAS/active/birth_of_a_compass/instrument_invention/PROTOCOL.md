# Can the Compass synthesize a new reading?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before the first search

In [blind geometry](../blind_geometry/README.md) a single supplied button
changed a data bit by another data bit. Remove that button and every partial
version. Predict that no sequence of operations commuting with simultaneous
data reversal can distinguish an opposite pair by the old sensor, even with
adaptive choices. Keeping memory fixed under that reversal matters.

Separately supply a hidden coupling to borrowed memory. We designed this
family knowing an XOR cancellation is possible. Test whether a learner
without the wiring or cancellation word can find it, then reuse a pattern
on new devices. This is finite, noiseless, internal calibration.

## Device and exclusions

Use four data bits x, k arbitrary borrowed bits r, and the old opaque
pair-product token. Use six shuffled, self-inverse buttons. Choose distinct
data positions s,t. One button toggles r[0] by x[s], k-1 buttons toggle
r[i] by r[i-1] for increasing i, and one toggles x[t] by r[k-1]. Fill the
menu with 5-k distinct unconditional data flips. No primitive may separate
opposite data for any common initial r. The first button can still write a
difference into memory. In matched sealed devices replace its control by
x[s] XOR x[u] for another position u distinct from s,t. This preserves
global reversal on the enlarged state. Check all primitives exhaustively.

Give the learner ten distinct uniform anonymous preparations out of 16.
These force at least two collisions. It sees the old token per row. Each
program test returns only the unordered set of final tokens per row across
all initial memory values, plus a single flag indicating whether memory
was unchanged at the sampling point for the entire test. No intermediate
observations, matched memory labels, individual restoration flags, latent
states, coordinate count, answers or wiring. Each trial runs the word,
reads once, undoes the word and must restore the entire input. Audit
bytes, hashes and the four initial phases of the prior sensor. Charge
logical observations even for cached phase readings.

Freeze the first program which returns the memory at sampling, has one
token per row independent of memory and distinguishes all ten rows jointly
with their original tokens. Score it on all 16 states and every initial r,
including six unseen states. Require unchanged r at sampling, data output
independent of r, full separation, and exact inverse restoration. A stable
reading with a damaged loan at sampling is a separate weaker objective.

## Tests and falsifiers

Use 32 replicates i=0..31 per depth k=1,2,3 with Python random.Random
seeds 51000 + 1000*k + i. Match the k=3 sealed controls to the same
replicates. Use separate random streams for baselines and walks by adding
100000 and 200000 respectively.

1. At k=1 enumerate every program in length order through four presses,
   then button order, omitting adjacent repeats. Retain the full census.
   Predict a first stable separation at length three, a first qualifying
   separation at four, and one common equality pattern among shortest
   qualifying programs. Encode the first winner by numbering buttons in
   order of first occurrence. Send just that pattern from replicate i to
   fresh devices at depths two and three. No common preparations, tokens,
   button labels or data positions are required.
2. The recipient starts by testing every button. Retain programs which
   return the loan but whose reading varies across memory settings.
   Substitute each retained program and each single button into the two
   slots of the received pattern. Repeat breadth first, in button order,
   through 24 program tests including singles. Complete each started
   layer within budget and freeze the first winner. No cancellation or
   shortening of programs. Predict 32/32 full successes at each open
   depth, and zero successes in the sealed control. The recursive search
   strategy and the choice to pursue variation are supplied.
3. Match the recipient's schedule using the same six singles, then uniform
   distinct ordered tuples of different buttons sampled without replacement
   per layer, nesting the same pattern from left to right. Ignore feedback
   for choosing tuples. Match the number and lengths of program tests,
   including inverse work. Predict strictly fewer population successes at
   both open transfer depths. Count training separately. Independently
   compute shortest valid lengths by breadth first search over the exact
   linear actions, dropping constant flips only with justification.
4. Use the frozen reading on 2048 unseen steps of a random sign walk and
   its matched single-edge switch, cycling twice through the 16 old edges.
   Both prior decoders receive only sequences of joint tokens. Require
   identical old transcripts, complete graphs, all four coordinate cuts
   recovered up to order and sign in the cube and rejection of the twin
   by both methods. Predict this in 32/32 runs at each open depth. Charge
   these downstream observations separately from search.

Report all failures. Check the symmetry limit and reversible cancellation
in Lean, and link proof and replay evidence with FormalGen. These checks
do not prove the learner's performance beyond the measured devices.

## Next step

carrier: catalytic_tape
geometry: antipodal classes, reversible relays and inferred binary coordinates
tape-native loop: borrow, disturb, sense, uncompute, restore, verify and choose
repro: python3 -B run.py --check
hardware dependency: none
