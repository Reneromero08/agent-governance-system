# How much past does a single bit need?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B shear.py
Research-Gate: diagnostic exact state bound and direct algorithm equivalence

[Goal](GOAL.md) · [Executable and counterexample](shear.py) · [Previous clock test](README.md)

**Result.** A one-bit observer can need 94 bits of predictive memory even
when every individual phase has just 32 bits. Restricting its future controls
can reduce that to 64, 48 or 33 bits without changing the instrument. The
minimum is independent of population above the threshold below. A direct
moment algorithm realizes the same reduction in work. This is a stopping
result for the proposed computational advantage over that algorithm.

## A reversible experiment

Take any known odd N ≥ 5 pairs of grid phases (xᵢ,yᵢ) modulo M = 2^k,
k ≥ 2. The initial phases are arbitrary. The observer reports just the
top bit of X = sum xᵢ modulo M, initially and after each public command.
Each command (u,v,b) acts on all pairs simultaneously, with arbitrary
residues u,v,b. Fix 0 ≤ a < k and 0 ≤ d ≤ k. Put h = 2^d v.

    xᵢ' = xᵢ + 2^a u yᵢ² + b
    yᵢ' = yᵢ + h

The kick uses the old y. To invert, undo the translation first and then
subtract the kick and b. Moving then kicking generally differs from kicking
then moving. All arithmetic is on an exact grid. There is no continuous
precision or calibration assumption. The one-bit output cannot be used to
reread initial phases. Only the maintained state and the next command are
available after ingestion.

## Exact minimum for all legal futures

Write Q = sum yᵢ² and Y = sum yᵢ. Set r = k−a and s = max(0,r−d−1).
The equivalence class is precisely

    X mod 2^k,   Q mod 2^r,   Y mod 2^s.

**Sufficiency.** Update X by adding 2^a u Q + Nb. Update Q by adding
2hY + Nh², then Y by Nh. Reducing each result to the stated modulus
is exact because the multiplier of Y contains at least d+1 factors of two.
For s>0, Y and Q share their bottom bit. Store that bit only once.

**Necessity.** Different X values are separated by a common rotation
because odd N makes Nb range over all offsets, and the semicircle bit has
no smaller translation period. If X agrees and Q differs modulo 2^r,
one unit kick makes X differ. If both agree and Y differs modulo 2^s,
one allowed translation by 2^d first makes Q differ, since its difference
changes by 2^(d+1) times the difference in Y. A kick and rotation expose
it. These distinguishing words use at most three commands.

**Realizability.** Choose any coded X, Q and parity-compatible representative
Y. If s=0 use Y equal to Q's low bit. Put X in one x slot. Choose 1, 2, 3
or 4 odd y entries equal to one according to Q modulo four, taking four
for residue zero. Adjust the last even entry to obtain the desired sum.
The square sum already agrees modulo four, sufficient also when r<2.
For j=1 through r−2, if bit j+1 needs correction, add 2^j to the first
odd entry and subtract it from the last even one. The change in Q is
2^(j+1) times an odd difference plus 2^(2j+1), toggling that bit and
preserving every lower bit. This constructs every code, so the exact
persistent state cost in bits is

    k + r + max(0,s−1).

The induced maps are permutations of these states. Initial compression is
many-to-one. It cannot restore a discarded input from its code.

| k | a | d | Required bits | 32-bit words | What survives besides X |
|---:|---:|---:|---:|---:|---|
| 32 | 0 | 0 | 94 | 3 | Q and 30 additional bits of Y |
| 32 | 0 | 30 | 64 | 2 | Q, which supplies Y parity |
| 32 | 16 | 16 | 48 | 2 | Low 16 bits of Q, invariant |
| 32 | 31 | 0 | 33 | 2 | Q parity |

A concrete failure of dropping Y occurs with five hands and one nonzero
y, either +1 or −1. Both have X=0 and Q=1. Translate by one, then kick.
The X values differ by four. A common rotation puts them on opposite
sides of the bit boundary. With d=30 that entire distinction disappears
for every permitted future, even though the original points are unchanged.

## Cost and decision

Literal simulation touches N pairs per step. Direct summation of the
equations gives a stronger comparison. Both the quotient and direct
moments read the initial pairs in O(N), then take O(1) fixed-width
arithmetic per command, including the readout. Every x and every y can
affect a future answer, so arbitrary initialization requires inspecting
each input coordinate in the worst case. Emitting T answers costs at
least T bit outputs in the online model. Both meet the O(N+T) bound.

For unrestricted 32-bit controls, storing full X,Q,Y uses three words,
the same as the 94-bit code. For s≤1 the direct method can omit Y too.
When d+1<r, the cross term is just the high bit of the r-bit field
selected by the parities of v and Q. When d+1≥r it vanishes. The constant
term Nh² vanishes when 2d≥r. The direct two-word recurrence in the
executable therefore also implements the reduced observer. In particular
at a=d=16 only X changes. No array, scratch tape or runtime table is needed.
These word counts describe persistent mathematical state. The Python
reference also holds command words, indices, temporaries and test fixtures.
It uses arbitrary-precision intermediates reduced exactly. It makes no
claim of constant total interpreter storage or measured speed. Each reverse
command costs at most two forward commands given the original command.
Test replay stores the words explicitly. No borrowed bits require restoration.

**Stop before timing.** With the same reduction rules the strongest direct
two-word implementation and the observer can use identical instructions.
Timing them as separate advances would measure noise. The mechanism removes
the population factor versus literal simulation only. Do not reopen the
earlier clock or sensor trials. A new study needs an operation count gap
against the best direct summary or a demonstrated resource constraint it
cannot meet.

## Independent checks

Run `python3 -B shear.py`. For k=2,3 and N=5 the verifier starts with the
literal y multiset and X, then repeatedly splits by successor colors for a
rotation, a kick and a translation. These generate every command. This
calculation starts from the output bit alone. All 18 machines (77,376
states across parameter choices) give exactly the predicted partitions.
Every one of 584 codes has a constructed witness. The direct two-word
recurrence matches all 201,216 applicable code/command combinations.
Across k=4,8,16,32,64 and N=5,31,257, the literal and coded executions
agree on 14,400 steps, including 9,216 two-word checks. All 75 forward
and inverse trials restored every original phase and code. These checks
support the proof only for this command family. Allowing independent
rotations of individual y coordinates would invalidate the closure.
