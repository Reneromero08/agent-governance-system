# Does an extra Weyl phase improve the existing votes?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_qch_vote
CORE_TARGET: unmodified coupled S5 and a matched A5 control
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: direct algebraic comparison requested by CatOS, no performance promotion
Research-Gate: diagnostic equality of phase and classical signed ballots
REPRO: python3 -B -W error global_qch_vote.py --check

## Frozen direct reply test

[CatOS request, item 3](../../../../_refactor/handoffs/CATOS-20261226043455.md).
Keep the full covering shifts from [Votes](GLOBAL_VOTES.md) and the
three-bit loan. Try each of the four binary characters of the difference
between a predicted pair and the actual pair. Include the old weight
(lambda = 1/4), equal averaging of the four characters, a direct
equality check, and the same character computed by classical parity.
Charge the request for the real pair in every arm. Compare the lowest
correctly oriented signed expectation of a bit, including both signs
and every initial bank. A gain requires strictly greater worst-case
margin than the matched classical alternative or a smaller retained
request. A different weighting alone does not count. Try an uncompensated
character inside a shifted call and an omitted inverse.

Use every width-two input, four steps, all eight incoming banks,
then widths 3 and 5 with seed 260243, eight new inputs per width,
w squared steps. Check all bits of the bundled transition and the
whole final result. In the A5 control replace the odd left generator
by (01)(23) and the odd right generator by (13)(24), keeping the
same permutation numbering, nonlinear rule, time and head dynamics.
Verify group closure. Include all sixteen two-variable Boolean
functions to separate a group effect from an encoding effect.
One proof and falsification pass. No selection of favorable frequencies.

## Result

**No phase-specific margin gain.** The same four-point calculation
works for both groups. For every fixed character the worst correctly
oriented signed expectation was **7/64**. A uniform average of all
four characters produced **16/64**, exactly the direct equality
filter. The number of real-pair requests was unchanged. Querying the
pair once and applying its known transition directly is an even
stronger local comparator. It still has to obtain the pair.

This answers the [QCH broadcast](../../../../_refactor/handoffs/CATOS-20261226043455.md)
under the specific shift and observation model below. It does not
exclude a changed generator or a joint coherent operation between
different stories. The [separate transfer](GLOBAL_HARMONICS.md)
uses a phase to check history constraints across time.

### What actually commutes

The existing loan is three bits under XOR. Its translations form
the group (Z₂)³. The conjugate characters are products of three
binary Z operators. A cyclic Z₈ shift would change the group law
and the nested reindexing proof.

Use shifts δ in {0,4,2,6}. Let Ls be the two low bits XOR the
replicated high bit. At time i, v = L(s XOR δ) XOR (i mod 4).
For each s the four guesses v are a permutation of all pairs.
The real pair x is recovered while the parent shift remains active.
With m = Lᵀz, a Z character before and after undoing the shift
gives the sign

    χ_m(s XOR δ) χ_m(s) = χ_z(Lδ).

A parent translation changes the origin. An uncorrected relative
character can flip the result of a subcall. Of 128 seed, shift and
mask triples, 48 had negative relative phase. Omitting the inverse
changed the loan in 96. To retain the original invariance, multiply
by χ_z(Ls XOR (i mod 4) XOR x) to get **χ_z(v XOR x)**. This is
exactly classical parity of a known two-bit difference. It can be
computed after both real symbols arrive without retaining another
copy of the loan. Both versions use the real pair. A fixed mask
is public. A sampled mask needs two random bits, retained or
regenerated if used across the call, and a sign bit for the
relative phase. Integrating all masks costs four terms unless
the direct identity below is used. The shift index, caller,
control, address and earlier-bit request are common costs.

### Worst-input calculation

For one bundled bit write f(v) for its value if the read pair is v.
A wrong bit of the guess has the previous attenuation 1/4. Orient
each ballot by the true answer for **scoring only**. The mean is

    M_z(x) = (1/4) sum_v (1/4)^distance(v,x)
                    (−1)^( f(v) XOR f(x) ) χ_z(v XOR x).

The true term has numerator 16 over 64. The other three contribute
at worst −4, −4 and −1. Every fixed mask attains 7/64, even with
a fixed nonlinear two-variable truth table when minimizing over x.
Indeed multiplying by a character changes f to f XOR (z·v).
Every nonlinear two-bit table has odd weight, hence one minority
input after any such change. Taking that input for x makes all
three other signs disagree. The test exhausts all 16 truth tables,
including the affine exceptions. On a known affine function the
appropriate character aligns its votes, a trick classical parity
also implements.

Averaging over z kills every v distinct from x. Thus the sum equals
the equality-screened vote, 1/4 after orienting. If a sign is
converted into a binary success probability, the excess over half
is half the signed expectation. No normalization by the number
of surviving trials is hidden. An answer conditioned on success
would require its own price.

### Independent checks and full cost

[Replay](global_qch_vote.py) · [Receipt](global_qch_vote.json).
The S5 control uses the original oracle. The A5 control changed only
the two declared generators in a private in-process copy of the
group table. Explicit permutation composition supplied an independent
oracle for that control. Closure sizes were 120 and 60. The immutable
files were unchanged. All four single characters, the averaged
character and the direct screen were decoded before comparison with
the true event. Event tables are cached for the finite audit after
checking the termwise identity on every shifted call.

| Arm | Returned banks | Virtual ballots per method | Nested requests | Input or direct row reads |
| --- | ---: | ---: | ---: | ---: |
| S5 width two | 128 | 40,960 | 9,728 | 72,192 |
| A5 width two | 128 | 105,728 | 25,920 | 185,536 |
| S5 fresh | 128 | 8,704 | 0 | 17,408 |
| A5 fresh | 128 | 8,704 | 0 | 17,408 |

The width-two cases replay earlier writes recursively. The fresh
controls use the real row directly and test the local margin only.
They count eight inputs at each width, each with eight loans. The
complete final state, both tapes and the reversal count passed on
512 runs. The 14,249 distinct event-bit checks include controls,
positions, read and write bits and counters. Direct row execution
needs eight work-symbol reads per width-two run and 4,352 for all
fresh runs of each group. Our Python verification holds prior
controllers, the simulated rows for checking, the small group tables
and cached comparisons. It is not a space-optimized simulator.

**Decision.** Prune diagonal phase reweighting as an independent
gain on these calls. The identity holds on any group with the same
two-bit observation channel. Neither the Wave 2 entropy formula nor
the Wave 4 concentration bound separates these machines here. A
changed proposal must explain how it changes the weight of valid
histories or reduces what is retained during the actual request.
