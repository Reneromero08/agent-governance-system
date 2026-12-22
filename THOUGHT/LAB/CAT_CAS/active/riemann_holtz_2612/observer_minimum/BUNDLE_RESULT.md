# One return head answers a whole sweep of questions

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_return_heads
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error bundle_check.py --verify && python3 -B -W error bundle_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · Individual expansion eliminated. C-Wall 2 stays open.**
One shared group product replaces all the separate backward questions
about a sweep. The same algorithm computed the full head and output
through width 128 with no live tape row, recursive stack or dirty bits.
It used O(t + log w) workspace and O(w t²) work for t ≥ 1. At t=w this
is still Θ(sqrt(T)) space. Ordinary in-place evaluation wins on both
work and space in the balanced test.

[Plan at 5752792fa](BUNDLE.md) · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_bundle.py)
· [Checks](bundle_check.py) · [Audit](bundle_audit.py) · [Receipt](bundle_receipt.json).
The [board predecessor](../../../../_refactor/handoffs/KBQA-20261222040451.md)
identified the [individual expansion](PULL_RESULT.md) as the obstruction.
The AGS graph pointed to [local versus global consistency](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The [folded endpoint test](ENDPOINT_RESULT.md) already gave a way to
verify a supplied boundary. Here we discover each boundary exactly,
without guessing a head sequence or requiring the row to return.
Hardware dependency is none.

## 1 · The relationship

Let a left-to-right sweep start at head a and finish at p. It writes
intermediate bits v₁,…,v_w. Let R(v) be the generator for a return
step with incoming bit v. Every return query shares the product

    z = p R(v_w) … R(v₂) R(v₁).

Compute it during the outward sweep by prepending each generator to
a running product, then multiplying by p on the left. This discovers
the return head at the near edge without keeping the intermediate bits.

On another left-to-right scan, regenerate v₁,…,v_w. Start b at z.
At position i, b is the head **after** the return visit to that cell.
Emit v_i XOR nlR(b), then replace b by b R(v_i)⁻¹. This removes exactly
the rightmost remaining factor. The final b must equal p. Each head
along that return sweep follows from the same z and the regenerated
prefix. No separate descent through preceding sweeps is needed.

After n pairs have been solved, start their forward heads at e,z₁,…,zₙ₋₁
and their reverse heads at z₁,…,zₙ. Feed each bit directly through
the n pairs. By the one-pair identity the emerging bit is exactly the
input to pair n+1. Its discovery needs only one more forward head
and product. This proves the method by induction. The last scan emits
the output, adding a forward sweep for odd t. A failed far-turn check
rejects the result. The test harness collects output before accepting
it. No output is read back by the solver.

All 61,200 one-pair tests, covering every initial head and every word
at widths 1 through 8, agreed. Appending the generators in the wrong
order led to 43,440 rejected turns. Using the wrong side of the return
step for the flip gave 60,021 wrong answers even though the turns
closed. Closure alone cannot certify the bit calculation.

The construction works for a fixed finite return-head group when each
symbol chooses a known permutation independently of the incoming head.
In that case the output can be recovered from the symbol and the
reconstructed head. The outward machine must also be streamable.
Arbitrary interacting tapes are outside this argument.

## 2 · How much of the shared record can be forgotten?

The complete solver matched the head, every return head and every
output bit for all 8,190 words at t=w through width 12. Altering the
last discovered head before emission was caught on all 8,188 words
having at least one pair. Widths 14 and 16 here are direct censuses of
the same mathematical quantities. The receipt includes odd widths
through 11 and every prefix length and cut.

| w | Distinct complete return lists | First number of heads distinguishing every input | Largest number of output prefixes at fixed input prefix | Prior bits required |
|---:|---:|---:|---:|---:|
| 2 | 4 | 1 | 2 | 1 |
| 4 | 16 | 1 | 3 | 2 |
| 6 | 64 | 2 | 7 | 3 |
| 8 | 256 | 3 | 12 | 4 |
| 10 | 1,024 | 3 | 24 | 5 |
| 12 | 4,096 | 4 | 46 | 6 |
| 14 | 16,384 | 4 | 92 | 7 |
| 16 | 65,536 | 5 | 176 | 8 |

**Two different limits.** First, a self-contained fixed-length lossless
code for the return list needs at least w bits at each tested width
from 2 onward. At width 16 the successive counts were 120, 14,210,
64,328, 65,524 and 65,536 by the fifth head. This permits substantial
compression of the raw seven-bit slots. It does not show how to use the
code efficiently, or require storing a list if input can be consulted.

Second, allow arbitrary preprocessing, then a single left-to-right
pass emitting the i-th output bit when it reads input i. Fix a k-bit
input prefix. Two completions starting that pass in the same internal
configuration must emit the same k-bit prefix. Thus M distinct output
prefixes require at least ceil(log₂ M) bits of prior configuration,
even if the return list is never formed. We maximized over all prefixes
and cuts. At width 16 one fixed eight-bit prefix permitted 176 different
first-eight-bit answers. Eight bits are necessary for that pass.
Neither finite count proves an asymptotic lower bound for S5.

**Counterexample to a broader claim.** Identity needs no advice.
Let the outward sweep do nothing and let every reverse step swap a
one-bit head with the current bit. Each pair rotates the word with its
extra head position by one. For w=2m and m pairs the first m outputs
are the last m inputs. The scan bound is m bits for all m. Yet arbitrary
rereads allow direct indexed output with an O(log w) counter and one
bit. Consequently even maximal scan cost need not make the function
hard. This control tests the inference, not the core score.

## 3 · Transfer, complete costs and stopping point

The candidate ran unchanged in the immutable harness, plus 40 fresh
words and 15 fixed controls. All 55 additional cases matched direct
simulation, the harness baseline and a separate tuple-permutation
replay. The audit recomputed boundary counts in base 120, independently
counted possible prefixes, and verified the earlier literal recurrence.

| w | Source scans | Source reads | Joint products | Direct products | Joint bits | Direct bits |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 5 | 40 | 228 | 64 | 176 | 64 |
| 16 | 9 | 144 | 1,416 | 256 | 266 | 78 |
| 32 | 17 | 544 | 9,744 | 1,024 | 440 | 100 |
| 64 | 33 | 2,112 | 71,712 | 4,096 | 782 | 138 |
| 128 | 65 | 8,320 | 548,928 | 16,384 | 1,460 | 208 |

For m=t/2 at even t, let C=m(m+1)/2. Discovery and emission make m+1
passes. Initializing the active heads costs 2C slot assignments plus
scan starts and m saved return heads. There are C far-turn comparisons.
Every known pair costs two products, two flip lookups and two updated
head slots per column. Each discovery costs two products per column,
one forward flip lookup per column and a final product. Total products
are 2w(C+m)+m and predicate accesses are w(2C+m). The inverse setup
scans 68 fixed table entries per run. Width 128 pays 2,080 turn checks
and 540,672 predicate reads. Direct initializes from w input bits,
then reads and writes w² live bits and uses w² products and predicates.

The packed reservation is 21m bits for three initially zero arrays of
m heads, six indices of bit length max(w,t), eight seven-bit registers
and twelve control bits. The driver and stream have constant call depth.
Direct uses the [previous matched accounting](PULL_RESULT.md) of
w+6k+32 bits at harness widths, k the bit length of w. The bare direct
meter counts only w+7. The immutable law, read-only input and write-only
w+7 output are shared. Python heap sizes and the verification census
are separate. No census, learned codebook or input-dependent setup
is available to either algorithm.

At width 128 the prior literal schedule projects about 5.55 × 10^247
source reads and 8,272 modeled bits. Only the joint and direct methods
were executed at that width here. The joint method eliminates the
branching that forced the literal schedule's Ω(w log w) control cost.
It still holds a number of heads proportional to the sweep count.

From the core directory run
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_bundle.py`.
The verdict was PRUNED_NO_SUB_SQRT_SCALING. The fit alone was 0.4326
but the marginal cost was 10.5938 bits per unit sqrt(T), consistent
with the explicit linear allocation. **Stop at 3/3.** No general
multitape transfer or catalytic advantage follows. This leaves open
whether a different access order can regenerate only the relationships
needed at each instant without keeping a linear set of pending heads.

OFF-FRAME for a complexity crossing.
