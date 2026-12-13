# When should the sender keep learning after it knows the answer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks

Replace the public suite after the [outside test](../outside_handoff/REPORT.md).
The last reader stopped at the fourth moment even when its message
could not fit. Preserve every prior packet. This new experiment is
motivated by that failure. It is a new synthetic scaling study, with
no claim that its designer was independent of the earlier run.

## Game

The sender already knows an answer in {0,1,2}. The receiver knows an
unordered pair containing it. The three possible contexts are the
edges 01, 12 and 20. Only one bit can be sent. With all three edges
possible, stopping immediately would require a two-coloring of a
triangle. A control omits the last edge. An impossible control permits
the identical side word in all contexts.

Both parties have access to the same n-bit word. The receiver knows it.
In context i the word ranges over an affine subspace specified by a
center and n/2 − 2 random binary generators. The sender can buy **one**
parity of any nonempty subset of the n taps, fixed before the actual
word and answer are revealed. The sender sees only its local answer
and this single additional bit. The receiver sees its edge, its word
and the message. Each observation and transmission must restore the
loan. Reuse the previous one-way leaf coloring procedure.

## Procedure under test

Use [the final active learner](../learning_to_inquire/reader3.holo).
First execute its local stopping rule. Keep it if its leaves can
already be encoded. Otherwise retain a failed example. Using small
calibrations, evaluate proposed observations by actual ability to
transmit every answer. Represent each context by which of the two
readings are attainable. Fit a union of conjunctions. Each context
can require a fixed 0, a fixed 1 or remain unconstrained. The learner
chooses the conjunctions from observed outcomes. Drop candidates
with any false positive and greedily cover remaining successes.
No target conjunction, successful mask or optimal encoder enters
fitting. This representation language, the subspace operations and
the feedback procedure are supplied.

Train on all 255 nonzero masks of 24 separate eight-tap devices
starting at seed 278900000. Validate on 16 starting at 278910000.
Require exact predictions throughout validation, at least one
new success and agreement on all 27 possible support signatures
with an independent exhaustive test of six-bit sender functions.
Keep the old reader on failure. Encode the selected program by a
constrained update to the same inherited network. Reopen it and
recheck old policies, measurements, prior proof and deployment
histories. No modification of frozen code after training begins.

A pilot with 32 devices at 723107 + 100 times width + index
found 27 distinct signatures and 635 viable masks of 8,160 at
width eight. Single taps found a solution on 18, 1, 0, 0 and 0
devices as width rose. The pilot and the earlier triangle motivate
these controls. Do not train on them.

## Compact family, sealed challenge and costs

For each device compile the learned conjunctions into a union of binary
linear systems on the mask. Commit the executable family **before**
asking for restrictions. No enumeration of the large masks. After the
commit, derive challenges from the exact packet hash and device index.
Ask for feasibility unrestricted, with two random fixed coordinates,
with four fixed coordinates, and with all coordinates forced off.
Also ask for each single tap. Retain a valid protocol or a verifiable
inconsistency certificate for every constituent system. Reopen the
solutions to test fresh uses in another process. Require explicit
verification of the equations on each center and direction, every
possible response for both endpoints, plus random physical words.
Independently enumerate the full eight-bit cases. Include FormalGen
and Lean proofs of the relevant bit, communication and certificate
invariants. Charge construction, search, witnesses, storage and use.

Use the fixed stream in [fibers.py](fibers.py), 64 regular devices
and eight controls of each kind per width at 8, 16, 24, 40 and 64.
At width forty all **1,099,511,627,775** nonempty choices belong to
the search domain. Report compact representation and exact feasibility,
never claim full enumeration from a witness.

Primary endpoint at each width is a cold verified one-bit handoff under
the random two-coordinate restriction. Count all 64 regular devices.
Require an absolute gain of at least 25 percentage points over local
stopping and positive paired 95% percentile lower endpoint with 10,000
draws at 791000 + width. Report all true impossibilities separately.
Compare single taps, a uniform legal mask, a direct algebraic reference
and all controls. The opportunity ceiling is one additional sign
reading and one transmitted bit, up to 64 taps. Count primitive work
as the system grows. The other restrictions are diagnostics on the
same devices. They are not extra independent samples.

carrier: catalytic_tape
geometry: unions of affine restrictions on shared measurements and representable messages
tape-native loop: borrow, accumulate taps, send, undo and verify restoration
repro: python -B run.py check
hardware dependency: none
