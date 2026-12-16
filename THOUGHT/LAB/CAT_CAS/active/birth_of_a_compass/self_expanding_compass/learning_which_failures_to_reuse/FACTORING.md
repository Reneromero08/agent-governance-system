# Which differences need their own measurement?

FRAME: bridge
CONSTRUCTION INPUTS: public row family, covariant ternary table and optional forbidden site triples
VERIFICATION INPUTS: pinned panel hashes, affine responses, drift and every single output substitution
CARRIER: catalytic_tape
REPRO: python -B factor74.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate phase recovery from local distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: retrospective finite code construction, no learning or new register writes

This is an analyst construction after [Reader 74](REPORT.md). The
three previously impossible panels can all be repaired if we can
reassign contact types. Neither the ternary function nor the phase
table needs to change. The six contacts can be wired from scratch.

## Separate the two jobs

Let x be a local pattern, h its hidden shift, d the drift and r=h+d
modulo q. The eight raw symbols are x+r. At least four designated
positions are always zero in x. Read three different triples of these
fixed positions with revised contacts. Each independently returns
z[h]+g[h]r, which separates h at fixed r by the uniform table guarantee.

Put three ordinary contacts on the varying sites. The ternary T is
translation covariant and T(0,0,0)=0. Thus each returns T(x on its
triple)+r. Write L(x) for the three local answers at offset zero.

For this wiring, the minimum distance between complete readings is
exactly

    min(3, min over distinct x,y of [distance(x,y) + distance(L(x),L(y))]).

Different r values disagree at all four fixed raw sites. With the same
r, different h values disagree at all three reference contacts. Exactly
three differences are attained by keeping x and r fixed and changing h
with compensating drift. With both r and h fixed, only the local term
remains. Every pair of patterns can be compared at the same h and r.

**The entire remaining design test fits into at most fifteen pattern
pairs per candidate wiring.** Neither the number of phase positions
nor the number of possible substitutions appears in this condition.

## Construct the three local contacts

Pad to four sites with a fixed zero if needed. Label the four A,B,C,D.
Choose three triples omitting different sites. Here is one ordering of
their incidence columns, with a one where a contact reads a site.

    A   B   C   D
    0   1   1   1
    1   0   1   1
    1   1   0   1

These are the data rows, transposed, of a systematic
[binary Hamming code](https://errorcorrectionzoo.org/c/hamming743)
up to permutation. Only the incidence pattern is used. The existing
clock operations need not be binary or linear.

For each triple separately, accept an input order if any two projected
patterns differing at just one input give different outputs. There are
at most six orders per triple. One changed site then affects at least
two extra readings. Two changed sites have distinct columns, so at
least one triple sees exactly one of them. Three changes suffice in
the raw readings. The condition is sufficient and may decline a valid
design. A ternary such as T(a,b,c)=a can lose necessary distinctions.
If a new ternary is permitted, a+b−c modulo q satisfies the local rule
universally. The replay used the original functions throughout.

Within a design that keeps reference and ordinary jobs separate, the
three plus three split is tight for the wide panels. Each of four
sites can change alone and must appear twice, requiring eight input
positions. Two ordinary triples offer only six. Distinguishing two
hidden shifts at the same r needs three revised readings. This lower
bound does not cover contacts that can do both jobs at once.

## Check and limits

| Construction | Archived panels passing |
|---|---:|
| Fixed input order on first three local supports | 133/192 |
| Local sensitivity check, freely chosen supports | 192/192 |
| Local sensitivity check, supports absent from the original bank | 160/192 |

[Replay](factor74.py) verifies each archived panel hash and checks the
uniform and covariance assumptions. The free design used 720 local
order checks, at most 11 per panel. Its output passed 87,455,280 clean
and one-substitution histories across 323,760 worlds. The fresh-only
version passed 68,225,436 histories, overlapping the first count. It
declined 32 wide panels. It still solved size 16 wide 10 and overlap
11 and 14, all three earlier impossibilities, with fresh supports.
Their old type counts were six, six and five revised contacts. This
directly tests the effect of lifting the fixed type constraint.

The design uses the public pattern family, local truth table and
the existing uniform phase guarantee. Whole-word validation never
selects a wiring. The test is retrospective. Error correction here
means one output symbol after encoding. Three copies of one reference
would not protect against a common upstream failure. The Compass did
not discover this decomposition. A test of learning would hide the
roles and ask the reader to infer the partition and certify it.

carrier: catalytic_tape
geometry: separate common shift from residual local distinctions
tape-native loop: reuse the recovered Reader 72 rule and pinned Reader 74 inputs without a new weight write
repro: python -B factor74.py
hardware dependency: none
