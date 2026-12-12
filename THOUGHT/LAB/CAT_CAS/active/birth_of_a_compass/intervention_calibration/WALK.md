# Follow-up after the nonlinear failure

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B walk_test.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

Exploratory calibration after [the frozen run](results.json). Cycling
commands 2 through p-1 broke the affine assumption. Local delivered only
88 of 96,000 intended coefficients. Keep that result and expand the
interface explicitly for this follow-up. A trial may now apply any pair
of commands to a fresh copy and ask about either the second term or the
total. Each pair costs two pulses for one bit. There are no standards.

## Construction

Let r be the undisclosed coefficient that gives a second-term hit.
Search for a single hit u. Search for a second-term hit on (u,z).
Then F(z)=0. Starting with x=z, repeat the following p-1 times.

* Find y giving a **total** hit on (x,y).
* Find the next command x' giving a **second-term** hit on (y,x').

The first hit means F(x)+F(y)=r-1. The second means F(y)+F(x')=r.
Subtract to obtain F(x')=F(x)+1 modulo p. Thus each step advances by
one in the underlying arithmetic, whatever the labels on the commands.
Search all residues as needed. Use the first inferred spacing as an
affine guess to reduce cost, never as evidence. Require a full distinct
list of p commands before making a fresh single-pulse challenge.
A failed search or inconsistent final bit yields abstention.

## Checks to run

Repeat the frozen three-prime jobs without changing their order. Test
identity, target slip, mixed affine, the cycle, a uniform random permutation
per job (Random(510071) in stream order), a map merging command 1 into
0, spoofed feedback and a substituted preparation. Charge every search
in full even when replaying a repeated simulation. Check the entire
recovered inverse table against the physical map, the delivered challenge
and both kinds of report errors separately. Compare paid responses to
the corresponding honest worlds in the last two controls. Independently
enumerate all maps through prime 5 and all permutations at 7, varying
the hidden root. The construction assumes a fixed deterministic map on
copies, additive composition and faithful readings.

carrier: catalytic_tape
geometry: primitive sums under modular shears and composition
tape-native loop: borrow, disturb, extract, restore, calibrate, challenge, replay
repro: python3 -B walk_test.py --check
hardware dependency: none
