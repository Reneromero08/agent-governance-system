# Can the Compass tell when to trust a command?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This calibration experiment resolves a decision. The
[preceding test](../coherent_substitution/README.md) got 102 false
alarms on 102 clean directed probes when every command slipped by one.
Freeze the following design before running it. The six pairs and their
separation by any three fresh panel primes are already known.

## Fixed inputs and costs

Use the unchanged coherent stream from [Budgeted Trust](../budgeted_trust/README.md).
Replay its 16 seeds, 20 blocks, 100 presentations per block and 10
substitutions per block. Plan from the screened report (A,B,C) alone.
Choose three primes without replacement per presentation by shuffling
the previous panel excluding divisors of ABC with Random(seed + 310041).
Use a separate random stream for instruments. Reuse each selection across
conditions and policies. This tests a mechanism on repeated synthetic
cases. There is no claim of generalization to arbitrary pairs.

A job is one prime p and one target t = -B/A modulo p. Each read starts
from a fresh copy. A pulse m adds F(m) copies of the first term to each
of the other two. Use residues modulo p, including a real pulse for
command zero. The original readout returns one bit for divisibility of
the second term. Buy the final challenge separately even if a diagnostic
already used that command. Count pulses, bits and four extra credits per
pulse including the readout. Start each presentation with the same one
ordinary credit. No reuse discounts. Run all three jobs. Withhold a report
on any completed contradiction, accept only after three passes and
otherwise abstain. Count unanswered jobs and abstentions explicitly.

## Policies

All see only p, t and purchased responses from their allowed interface.
No hidden rows, alternatives, instrument parameters, job labels or
validation answers. Replay decisions from the ordered paid bits.

1. Raw assumes identity and sends t.
2. Zero tests command zero on a separate primitive sum known by its
   public support to have p dividing the second term. Gate on a hit.
3. Both also tests command one on a separate sum with p dividing the
   total. Gate on two hits. Both references use the second-term bit.
4. Reference searches for commands u0 and u1 producing the two hits,
   starting at 0 and 1 respectively. If they exist and differ, send
   u0 + t(u1-u0). Otherwise abstain. Reuse concealed reference sums
   from the ordinary pool within a block. Neither reference reveals
   its integers. This assumes calibration transfers to the target.
5. Local has no references. On copies of this very preparation search
   for the second-term hit u, total hit v, and second-term hit w
   after two pulses (w,0). Start at t, u-1 and u respectively. This
   adds a total bit option and pulse composition. With h = u-v,
   infer gain 1/h and offset (u-w)/h. Send h*t - (u-w). Abstain on
   missing roots, zero h or final response inconsistent with the
   inferred root. This assumes stability on the target copies.

All arithmetic in the policies is modulo p. After the first guess
search unused residues in ascending order. Stop a search at its first
hit. A failed calibration never by itself indicts an equation.

## Hidden interventions and decision

Use a stable affine actuator F(m) = g*m+d within each job, except
for explicit controls. Compare identity, common +1 slip, doubled gain,
a random mixture, and a stuck actuator with g=0. For each block and
prime shuffle identity, random nonzero shift, random gain outside
{0,1}, and both errors across four banks. Use Random(seed + 772053)
for instrument and reference sampling. In the **primary condition**
both references work perfectly and every target slips by one, including
all its calibration copies. The target remains stable during composition.

Score exact identity of the physical target command map, restored delivery
F(command)=t, report detection, clean false alarms, wrong accepts,
abstentions and cost separately. Primary success requires Local to
recognize every slipped target, deliver every intended coefficient, flag
all 3,200 substitutions and retain all 28,800 clean reports. Compare
against Reference. Require the two correcting methods to restore all
invertible stable affine jobs with faithful feedback, and abstain on a
stuck actuator. Recheck the original 102 clean probes and exhaustively
vary affine parameters and hidden roots for small primes.

Run three out-of-model controls and report failures. Cycle commands
2 through p-1 while fixing 0 and 1. Separately, physically slip by one
but return feedback as though every pulse executed correctly. Finally
apply honest pulses only to the reported substitute. Compare paid
transcripts with the corresponding honest worlds. Success in these
controls is not assumed. The observation model, including faithful
support and access to a preparation, is part of the hypothesis.

carrier: catalytic_tape
geometry: primitive sums under modular shears and composition
tape-native loop: borrow, disturb, extract, restore, calibrate, challenge, replay
repro: python3 -B experiment.py --check
hardware dependency: none
