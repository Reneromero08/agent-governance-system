# Can a catalyst carry the live edges of a DAG?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_live_dag
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error dag_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only, no tuning

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Replace the
[reentry study](REENTRY_RESULT.md)'s tree by the actual shared transition
DAG. The [earlier DAG work](../../c_wall_2_multitape/catalytic_2026/wall2_cat_dag/REPORT.md)
tested cancellation and blocking. Here a live word decides which rail
holds the unmodified seed. Ask separately whether this avoids expansion
and whether it reduces space. A win requires fewer worst-case clean
bits than direct streaming with the same access, including addressing,
control and restoration, without increasing visits. Require sublinear
clean scaling in width and the fixed core gate before any transfer.
A linear live frontier suffices to falsify the proposed space benefit.
No score fitting or follow-up sweep.

## Ten-line screen

1. A ping-pong gate consumes the horizontal state and last vertical bit.
2. Both successors can use the same gate. Stream in topological order.
3. Store a live word v on clean and dirty rails whose XOR is v.
4. Let parity of v select which rail holds the arbitrary original seed.
5. Decode once per use and reassign the roles from the new value.
6. At retirement output v and route the seed back without a replay.
7. A matched direct solver can discard both the mask and the selector.
8. Test whether another encoding could keep fewer bits at the handoff.
9. Count pairs of input and seed consistent with one machine state.
10. Grant even one late input probe per question and test the bound.

## 1 · Actual sharing and restoration

Use triples with a short final word. Exhaust widths 1 through 6, t=w,
all inputs and all dirty strings. Compare gate sequence and output to
the immutable law, verify seed equality and count transitions, role
switches and dirty changes. Break the selector and omit final repair
separately. Compare against an unmasked streaming frontier and count
the syntactic dependency tree of the final control by recurrence only.

## 2 · One late question

OFF_MOONSHOT: auxiliary family for a space proof only. Feed w independent
three-bit symbols through the bijection (a,b,c) -> (a,b,c XOR ab).
Share each result across k=w/8 accumulator rows using a public binary
matrix. Ask for just one row after the pass. Allow a single source
symbol reread per question, require exact restoration on every branch.
Prove or refute a 3k-bit cut bound by examining all questions from a
fixed state. Certify every nonempty row sum has weight > k or report
failure. Use one random matrix each at widths 32, 64, 128 with Python
Random(22122026+w), k successive getrandbits(w), no replacements.
Check 32 fresh input/seed pairs per matrix and every answer, compare
row-first direct and column streaming. Single-coordinate rows should
allow zero retained data and one reread. State the costs of knowing
the question in advance and of unlimited rereads.

## 3 · Transfer and stopping rule

Run the untouched balanced_s5_pingpong harness at widths 8..128, and
four additional cases per width from Random(22122027). Price indices,
temporary registers, tape, output, transitions, packing and repair.
Prove or break the no-early-output full-result bound with r late probes.
For a single unknown question (q or one tape bit), grant one late bit
probe. Enumerate all inputs for w=8,10,12 and bound the size of a cut
class by answering q and the first k-1 bits on separate continuations,
k=2,3,4 respectively. Use identity dynamics as a control. A weak
finite bound stays finite. No inference to unrestricted rereads,
early answers or general simulation. Stop after the three tests.

OFF-FRAME for a complexity crossing.
