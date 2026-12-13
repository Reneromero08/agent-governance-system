# How phase changes a decision without resolving the order

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset

## What is visible

Choose a direction on A. In graph (j, σ) the one-step order alternates

    A_i, B_(j + σ i), A_(i+1), ...

All indices are modulo eleven. The offset j has eleven choices and
σ has two. Each graph is equally likely, independently of the hidden
word. J = j names the position between A0 and A1. A change of coordinate
labels permutes this family. The [transport check](phase_map.py)
reconstructs each family and the labels of all 121 candidate tests from
the two-tick components for each of the 32 full-budget anonymous fits.
It also checks the A rotations and reflections used to collapse the
2,048 records into 126 classes. The 22 graphs are supplied as a model
of the remaining uncertainty.

Exactly eight of the 22 sites are high, uniformly without replacement.
Given the bits, readings are independent with hit probabilities 30/67
or 2/67 on high or low. A link test gives the true adjacency with
probability 1−q and flips it otherwise. These trials are independent
conditional on the graph, including on repeats. Each test has the
same initial probability (4+14q)/22 of a yes because each proposed
edge belongs to four graphs. The information about the graph from
a single test is therefore also tied before the first extra purchase.

The [source](link_source.py) borrows and restores the initial and
continuation records on the parent tape. Matrix calculations and graph
checks run separately on ordinary CPU arrays. Initial hits form mask
h, bit i for A_i. For a canonical record the caller maps i back to
j₀ + d i, where j₀ and d are the shift and orientation returned by
`canonical(h)`. B is free to rotate before its first use.

## The two instruments are complements

Let C count high-high undirected edges of the one-step cycle. On
this fixed law, the expected net of the ticket is 196(11C−32)/8978.
Declining is worth zero. The [parent](../hidden_order/README.md)
derives the ticket from the one-tick repeat problem. Each ticket is
priced at a fresh random phase.

Suppose the actual bits are all revealed and s high sites lie on A.
Each of the s(8−s) potential high pairs has edge probability 4/22.
Then

    E[11C−32 | all bits] = 2s(8−s)−32 = −2(s−4)².

Any history made only of readings is a mixture of these cases. Even
knowing the graph and every A bit gives the same bound if no B
reading has been taken. Each high A site touches two B sites, each
with probability (8−s)/11 of being high. This covers adaptive stopping,
repeats, link tests combined with A readings, and any one-question
strategy. One-step optimization with a stop on ties buys nothing.
A profitable branch has to include both a B reading and a link test.

## The optimal pair at every error rate from zero to one half

Rotate B so the reading is at B0. Let m count warm hits, x be the
binary warm record and

    w_i = x_(i−1) + 2 x_i + x_(i+1).

Across all 22 graphs, the number of marked A neighbors of B0 sums
to 4m. Across the four graphs containing a proposed edge A_i–B_j,
it sums to

    t = w_(i−j) + w_(i+j).

For each direction there are two possible gaps at the tested A site.
Translating both to B0 gives the two overlapping neighbor pairs in
one w. The [incidence check](boundary.py) repeats the calculation
by direct matrix multiplication for every warm record and link.
There are 78 attainable (m,t) pairs.

For a reading reply s and one graph with b warm hit neighbors of
B0, the likelihood-weighted sum of 11C−32 is affine in b, say
a_s + c_s b. To see why, group edges by the warm mark of their A
endpoint and whether B0 is their B endpoint. The four group sizes
are b, 2−b, 2m−b and 20−2m+b. Exchangeability within a group makes
each contribution linear in its size. [The calculation](two_queries.py)
uses the parent endpoint moments with integer likelihoods. Define

    T_s = 22 a_s + 4m c_s
    H_s = 4 a_s + t c_s.

The signed masses of a yes and a no are q T_s + (1−2q) H_s and
T_s minus that amount. With q expressed as a fraction, the code
multiplies both masses by its denominator. At q = 0 the 78 rows of
[the certificate](boundary.json) have scores (u,v,w,x) for miss/no,
miss/yes, hit/no and hit/yes. Here w and x denote scores only.
All have u,v,w ≤ 0 and w+x ≤ 0. At q = 1/2 the two link answers
are equivalent. Interpolation leaves only hit/yes capable of a gain.

For a row with x > 0 that gain persists exactly while q < x/(x−w).
Fourteen rows can pay. The last cutoff is reached by three consecutive
hits and the central link, (m,t) = (3,8), at

    19673776836006588611046 / 86078857085212923366379 ≈ 0.228555275.

The double-positive score is increasing in t whenever the choice
matters. Testing A_i–B0 at a maximizer of w_i attains 2 max w.
Other links can tie if both shifted positions maximize w. Only
one reply path can pay, so selecting the second question after
seeing the first answer cannot increase the free optimum.
For fixed h, let G be the free optimum and let p and r be the
probabilities of a reading hit and link yes. With a common fee f
the optimum with two purchases is

    max(0, G − f (1 + min(p,r))).

Ask the rarer success first and continue only on success. Both
success probabilities are independent of the selected endpoints
before the first purchase. All 756 priced cap-two class comparisons
agree, including ties and zero purchases.

| Test error | Independent random pair | Best pair fixed before h | Best after h, either order |
|---:|---:|---:|---:|
| 0% | 0.000025541 | 0.000093551 | 0.000510069 |
| 5% | 0.000010913 | 0.000044725 | 0.000254649 |
| 10% | 0.000004296 | 0.000021218 | 0.000128900 |
| 25% | 0 | 0 | 0 |
| 50% | 0 | 0 | 0 |

The direct fixed pair A0–B0 and B0 attains the best pre-record
score. [The full table](pair.json) includes all eleven offsets.

## Pricing the third purchase

[Branch prices](link_prices.py) count the expected ticket return
with two readings and one link or one reading and two links. Each
new outcome has common denominator 670. [Backward induction](link_tree.py)
compares stopping with continuation on each prefix, counting a fee
even if the answer leads to immediate abstention. Integer weights
use the number of consistent words times their sensor likelihoods,
the number of graphs and 8978. Money is scaled by 100,000.
[Each tree](trees.jsonl) is either 0 (decline), 1 (buy) or a triple
of question, negative subtree and positive subtree. Question codes
0–10 read B, 11–21 read A, and 22+11i+j tests A_i–B_j.

[Independent pricing](list_prices.py) enumerates all 319,770 words,
uses actual repeat weights around a traversal, and permutes site names
to obtain the other 21 graphs. Enumerate every length-three list with
a B reading and a link, rotating its first B name to zero. This yields
55,902 lists, 1,848 two-question prefixes and 23 openings. Every useful
shorter list has an extension. Unobserved tails sum away. On this
second representation [the verifier](audit_links.py) optimizes complete
trees by grouping common prefixes, matches every restricted first
instrument score and follows the actual 1,512 selected trees. It
independently verifies the best committed lengths and the costs,
stop weights and ticket decisions. The same experiment specification
and the parent's sensor law enter both implementations.

The matched list can stop after either reply. Within each list it
first compares stopping at depth two to asking the specified third
question. It then compares the resulting branches to stopping at
depth one. Only after that is the best list chosen. In the primary
setting, allowing changes of question explains 79.86% of the gain
over the fully committed comparison. Restricting a first link to
any **optimal two-question link**, while allowing a reading instead,
loses nothing here. Restricting it to a direct stencil maximum loses
0.000067353 on average and hurts 17 classes carrying 21.28% of
probability. These last comparisons are exploratory.

| Cost per purchase | Up to two, feedback | Up to three, list and length fixed | Up to three, feedback |
|---:|---:|---:|---:|
| 0 | 0.000128900 | 0.000380658 | 0.000649262 |
| 0.00001 | 0.000126601 | 0.000353941 | 0.000635738 |
| 0.0001 | 0.000105910 | 0.000230705 | 0.000531552 |
| 0.0005 | 0.000021859 | 0.000014640 | 0.000292776 |
| 0.001 | 0.000007197 | 0 | 0.000081413 |
| 0.01 | 0 | 0 | 0 |

## A joint code for two kinds of access

The sender and receiver know the sensor and word law. After the
sender transmits a single message, the receiver must quote an
optimal conditional value for one of fifteen tasks.

* Known cycle with two free readings and a gross ticket return of
  11, 14.5 or 17.5, as in [the prior bound](../hidden_order/PROFILES.md).
* The two-loop problem at q = 1/10 and return 11, for each cap and
  fee in the table above.

Group records if their full vectors of rational values agree. This
gives a constructive encoder and decoder. The known triple needs 26
messages. The twelve hidden-order quotes need 19. A single new quote,
the free cap-three value, already separates all 19. Its addition to
the old triple gives 36 distinct rows. They are distinct even after
rounding down to billionths. If two such rows used the same message,
a deterministic decoder would have to return two different replies
to the same question. Thus 36 are necessary as well as sufficient.
Across every subset of one, two, three or four tasks the respective
maximal counts are 19, 31, 34 and 36. The primary paid cap-three quote
alone raises the old triple to 34. The five-bit limit is 32.

[The code](joint_code.py) replays the parent quotes and decodes every
record. It does not charge for computation or for a shared codebook.
The earlier 26-message theorem applies to its original family. This
joint calculation covers the specified fifteen questions only.

## Verification boundary

[Lean](Link.lean) checks the blind square identity, the two opposite
links and their posterior counts, the unique best opening on the
supplied example scores, the two-query signs and cutoff inequalities,
and both codebook lower bounds. [The wrapper](proof_link.py) binds
the exact tables and invokes the FormalGen audit and Lean. Python
establishes the feasible rows, the optimal values, and attainability
by the decoder. The kernel does not verify either optimizer.

## Next step

carrier: catalytic_tape
geometry: linked eleven-cycles and the family of compatible one-step orders
tape-native loop: borrow, shift by pi, extract paid histories, reverse and verify
repro: python3 -B run_link.py check
hardware dependency: none
