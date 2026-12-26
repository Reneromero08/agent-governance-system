# Independent checks on the signed calculation and the S5 control

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_modes
CORE_TARGET: uniform deterministic simulation and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: verification of existing results, no new solver
Research-Gate: diagnostic proof review and enumeration checks
REPRO: python3 -B -W error global_modes_review.py --check

## What to verify

Two independent GPT-6.3 Astra reviews at Max examined mathematical
summaries of [the signed calculation](GLOBAL_MODES.md) and the
[S5 argument and control](GLOBAL_BANDS.md). Both were text-only.
This supplement checks the proposed strengthenings directly. Keep
the pre-existing stop decisions. No retuning or new numbered study.

Verify the parity of the highest-rank support on every affine slice
of codimension through H for the original 4,096 circuits, using
binary monomials. Try deleting one member. Compare the grouped
transition sum to the full transform on every initial row at widths
1–3, all masks and both signs if present. Check the forward and
backward parity-control identity on every input at widths 2, 3 and
5 with both original head parities. Reject any result on mismatch.

## Scope of the space bound

The T bound is supplied. The input is read-only. All of m, A, B_i, u
and b must be generated within the bound. For the unrolling in the
[construction](GLOBAL_MODES.md), indices have logarithmic length and
each constant comes from the fixed machine or an input scan. Allowing
an arbitrary constant oracle makes even m=1 and K=1 meaningless.
The [determinant proof](GLOBAL_TABLEAU.md#deterministic-rank-with-no-free-elimination-table)
handles binary cancellation in the rank subroutine. The configuration
argument counts head positions, clock and control. A write-only output
is never reread and its position cannot serve as an external clock.

## A stronger check for a missed coefficient

Let H>0 be the maximum active rank, and M the set at rank H.
**Every affine slice of frequency space of codimension d≤H contains
an even number of elements of M.** Write the slice as Cα=b with
independent rows of C. The sum of coefficients there equals

    2^(−d) Σ_t (−1)^(b·t) F(Cᵀ t).

This follows by expanding the indicator of Cα=b and inverting the
transform. Multiply by 2^H. For d<H the result is even. For d=H
it is the sum of an even number of signs. Only the rank-H coefficients
contribute odd integers. This proves the claim, including d=0.

Each nonempty slice has at least two members of M. Separate two by a
coordinate, creating two nonempty slices of one higher codimension.
Continue to depth H. Each of the 2^H leaves has at least two members,
so **|M|≥2^(H+1)**. On the S5 encoding H=T. The 2^T full-rank terms
at the single mask marking the last letter therefore leave at least
as many elsewhere. This strengthens the census bound without changing
the asymptotic cost of search. It cannot identify missing terms on
its own. Even omissions may pass a parity test.

## What persists after grouping

The fixed 13-letter steering segment in [the S5 restriction](GLOBAL_MODES.md)
can follow any surplus fixed prefix. Use one such prefix and n product
blocks. Restriction turns a character into a single signed character.
The sum of absolute Walsh coefficients cannot increase. On the
restricted inner product it is 4^n times 2^(−n), hence **at least
2^n** before restriction.

More generally, let P be a sum of s characters on the original error
variables. On this restriction suppose it has root mean square at most
B>0 and absolute correlation at least ρ with the correct sign, both for
uniform choices of the 2n free bits. The restricted signal has at most
s terms. Its correlation is bounded by 2^(−n) times their absolute
coefficient sum, at most 2^(−n)√s B by Cauchy–Schwarz and orthogonality.
Thus s≥4^n(ρ/B)². This addresses approximating the restricted family.
The computation only needs the zero-error answer, so this bound alone
cannot exclude an answer-specific shortcut.

## Genuine influence through the return sweep

In the [changed feedback control](GLOBAL_BANDS.md), order the state as
head parity followed by tape bits. One forward sweep gives the prefix
sums in order of updated tape then final parity. Calling its lower
triangular all-ones matrix L, the backward sweep takes those ordered
values to suffix sums in the original order. Thus the pair is LᵀL
over the binary field. The last column is all ones. Toggling the far
endpoint toggles every returned bit and head parity. The example with
cheap regeneration really does carry information all the way back.

## Verification

[Audit](global_modes_review.py) · [Receipt](global_modes_review.json).
The fixed question through the newline before the next blank line has
SHA-256 `01a7e40898cefb947f204ae22c71c38e65ae1f039fef2d04df61b34c6e32d778`.

- 275,200 monomials checked across all circuits with H>0. Indicators
  of codimension-d affine slices are binary polynomials of degree
  at most d. Testing the basis covers them all. Deleting one element
  failed the constant test on all 3,840 applicable circuits. Minimum
  layer counts for H=1,2,3 were 4, 8 and 32.
- All 4,164 grouped coefficients matched an independent direct sum
  over physical errors on all 14 rows. There were 3,810 nonzero over
  the rationals and 2,690 modulo three. The proof uses the restricted
  family to get a bound valid in both settings.
- All 88 endpoint toggles matched the predicted change. The altered
  rule retains its role as a control only.
