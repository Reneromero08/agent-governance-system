# An exact shortcut for a rare endpoint

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: folded_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error endpoint_check.py --verify && python3 -B -W error endpoint_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 remains open.** A 124-bit input of the unmodified S5
core returns to its full initial state after four sweeps. We certified
the answer to 124 sweeps without executing the remaining 120. A direct
verifier did equally well. Across all widths 1–128, only two words
return in four sweeps. On ordinary inputs a separate local shortcut
saves some group products but retains the entire live tape.

[Plan](ENDPOINT.md) at 624f34807 · [Census and tests](endpoint_check.py)
· [Independent replay](endpoint_audit.py) · [Exact words and counts](endpoint_receipt.json)
· [Core candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_endpoint.py).
The AGS graph led back to the [ordered-sweep result](REREAD_RESULT.md)
via its [board card](../../../../_refactor/handoffs/KBQA-20261222023840.md)
and to [local versus global consistency](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
We tested a global boundary condition directly on this gate law. The
previous lower bound assumes an input-identifying trace on each sweep.

## 1 · Determine the endpoint by meeting at the far turn

Write P for one left-to-right sweep followed by one right-to-left sweep.
A state is the head permutation and the full tape. Start from (e,x).
If P^k(e,x) = (e,x), remove multiples of 2k sweeps and run the remainder.
This is sufficient for a shortcut. Other ways to predict an endpoint
need not satisfy this test.

For a single round trip fix both near-end heads, entering a and returning
b. Read the word from the left. At source bit u advance the left head
to a' = a gL[u]. The outgoing bit is v = u XOR nlL(a'). The return
visit entering this cell must see v, leave head b and write
y = v XOR nlR(b). Its head on the far side is b' = b gR[v]⁻¹.
Carry (a',b') to the next cell. At the far end require the two heads
to agree. There is no other freedom in a column. Hence this check is
necessary and sufficient, including the turn.

For one trip start (e,e) and require y=u at every column. For two trips
guess the middle head z, start (e,z,z,e), pipe the first pair's y into
the second and require the last output to equal u. Require both far
turns to close. A successful z is unique because the first trip is
deterministic. The same proof works for k trips with k−1 guesses.
Streaming verification by enumeration costs at most k w 120^(k−1)
pair updates, O(k + log w) bits for fixed-size heads and indices,
plus any residual simulation and output. It can be prohibitively
expensive for large k.

### Exact census

Propagate integer path counts over both choices of each source bit.
A state consists of the live heads. Merge equal states by addition.
This counts words exactly because successful guesses are unique.
No table of words, counts or successful heads enters either solver.

| Trips | Distinct states expanded | Layer expansions | Largest layer | Accepted nonempty words through width 128 |
|---|---:|---:|---:|---|
| 1 | 16 | 255 | 2 | None |
| 2 | 11,372 | 21,530 | 316 | One at 14, one at 124 |

For one trip the reachable set is closed. The only diagonal state is
the start and no reachable edge leads back to it. **No positive width
can return in two sweeps from e.** The independent audit constructs the
right transition relation by enumerating forward permutations and
checks closure. For two trips the graph is still open at 128, so the
two counts have a strict width limit. At width 124 the fraction is
exactly 1/2^124. The symbolic search that located this input is offline
work. The witness is deliberately selected, outside the fresh test set.

Exhaustive oracle comparison over all 2,046 words at widths 1–10
agreed for each power. Without the far-turn condition, 20 and 454
different words respectively passed incorrectly. Six identity-rule
controls took the fast path. The census stores head tuples, two layers
of counts, diagnostic edges and separate witness prefixes. Its budgets
are independent of the streaming solver's memory.

### Price of finding the middle head

The separate four-sweep verifier in `finish_four` receives just the
input and a bank. Try z in pairs. A dirty bit orders each pair. The
pair index, side and chosen z encode the prior bit. Temporarily XOR
the first return predicate into the bank to form the intermediate
symbol and undo it from the adjacent symbols, even before early
rejection. The held z and side are charged. Direct tries z in numeric
order and uses the predicate directly. No z is given to either search.

| Width | z | Guesses | Source probes in search | Products | Predicates | Remaining sweeps |
|---|---:|---:|---:|---:|---:|---:|
| 14 | 30 | 31–32 | 67–68 | 238–241 | 268–272 | 2 |
| 124 | 66 | 67–68 | 263–264 | 986–989 | 1,052–1,056 | 0 |

The direct verifier attains every lower endpoint. The upper endpoints
include all failed guesses for the other seed. Per column attempt the
bank variant adds two dirty writes and three dirty reads, plus a read
per guess. Both restore exactly. A conservative register allocation is
four live heads, two head temporaries, z and its pair index, 16 bits of
scalar scratch and three bit_length(w+1) counters. This is at most 93
clean bits at 124 plus one borrowed bit. Direct drops the bank. Charge
w more source reads to copy the answer or initialize the remaining
sweeps, and w+7 output bits to both methods. The 14-bit case needs
14 working tape bits and 28 more products and predicates. It loses
to 196 ordinary transitions. At 124 there is no working tape after
certification. Ordinary replay performs 15,376 products and predicates
each. The answer is e and the entire original word. This is a genuine
whole-sweep skip on that word, with no catalytic separation.

## 2 · Skip repeated transitions inside arbitrary runs

The registered core candidate only tests the one-trip condition on
even t ≥ 4. We kept the failed screen in its costs. The two-trip
verification above is separate, never selected with knowledge of which
test cases succeeded.

Within a sweep split the incoming tape into maximal runs in visit
order. For n identical bits a fixed generator acts n times. Its order
p is 5, 2, 3 or 4 for L0, L1, R0, R1. Therefore both the sequence of
heads and their nonlinear predicates repeat every p. Compute only
min(n,p) predicates and min(n,p−1) products. The p-th head is the
starting head. Save the head at residue n mod p, with residue zero
meaning the starting head. This skips local transitions even in a
nonperiodic full tape. All positions still have to be scanned and
written. It does not remove a whole sweep's information requirement.

For a phase appearing more than once, all its cells begin at the same
bit b. XOR the borrowed bit d into each, change d to d XOR f using the
phase predicate f, then XOR that into each cell. Every cell now holds
b XOR f. XOR the first such cell and b back into the bank to restore
d. The next operation depends on the measured run length. A clean
direct alternative writes b XOR f to each position without the two
passes. Both skip exactly the same group operations.

The 11,520 run checks covered both directions, all 120 heads, both
symbols and seeds and lengths 1–12. Reducing the period by one broke
9,234 answers. Suppressing repair left 4,620 banks wrong while all
answers still passed. All 4,092 seeded full computations at widths
1–10 matched the complete oracle and restored the bit.

## 3 · Matched transfer

Totals below sum eight fresh words at each width, one count per word
after checking both seeds. Ordinary uses the stated count for each
of products and predicates. The adaptive columns include screen work.

| w | Ordinary each | Adaptive products | Adaptive predicates | Direct run-only products | Direct run-only predicates | Both counts reduced vs ordinary |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 512 | 472 | 530 | 432 | 482 | 1/8 |
| 16 | 2,048 | 1,653 | 1,880 | 1,613 | 1,832 | 8/8 |
| 32 | 8,192 | 6,301 | 7,275 | 6,259 | 7,225 | 8/8 |
| 64 | 32,768 | 25,288 | 29,120 | 25,252 | 29,076 | 8/8 |
| 128 | 131,072 | 100,639 | 115,924 | 100,589 | 115,866 | 8/8 |

Aggregate products fell 23.05% and predicates 11.38% against ordinary
replay. This is an operation count only. The matched direct version
with the same screen reproduced both counts and every run exactly.
The stronger run-only version avoids the failed screen. The 15 extra
zero, one and alternating controls and 40 fresh words passed with
both seeds. The receipt records each case separately.

| Accesses across 40 fresh words | Ordinary | Direct run-only | Adaptive |
|---|---:|---:|---:|
| Source bits | 1,984 | 1,984 | 2,108 |
| Working tape reads including final copy | 176,576 | 262,836 | 352,831 |
| Working tape writes including initialization | 176,576 | 176,576 | 213,278 |
| Dirty reads / writes | 0 / 0 | 0 / 0 | 106,586 / 33,182 |

The audit independently derives the run costs from multiplicities of
visited permutation states. Each of 88,244 runs requires boundary
detection, a generator selection and a remainder. The ordered scan
rereads the first cell across each internal run boundary. For 36,702
broadcast cells the adaptive version performs two read-modify-writes
and one additional tape read per repeated phase (16,591 phases).
The fixed order facts need four three-bit values. The screen uses two
inverse permutations, obtained by two index lookups per attempt from
the shared S5 definitions. They can be specified by two seven-bit
indices in the fixed enumeration. There is no input-specific setup
table. Read-only input, transition tables, and the w+7-bit output
sink are common. Python heap, reference replays and audit logs are
outside modeled registers.

The [immutable harness](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
pruned the candidate and raw baseline. Width 128 costs 251 clean bits
and one dirty bit, versus matched direct at 251 clean and ordinary
at 198 clean under the prior control accounting. The candidate charges
w tape bits, nine bit_length(max(w+1,t+1)) counters, five seven-bit
registers and 16 scalar bits. Ordinary charges w + 6 bit_length(w) + 22.
The built-in raw meter alone charges w+7. The adaptive marginal cost
was 1.1406 bits per unit of sqrt(T). The full working tape alone rules
out sublinear space on this fallback. From the linked harness directory
run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_endpoint.py`.

**Stop at three rounds.** A useful distinction is between certifying
that the answer repeats and predicting a changed answer. Only the first
escaped the sweep trace here. A general shortcut for changed endpoints
and a catalytic clean-space advantage both remain open.

OFF-FRAME for a complexity crossing.
