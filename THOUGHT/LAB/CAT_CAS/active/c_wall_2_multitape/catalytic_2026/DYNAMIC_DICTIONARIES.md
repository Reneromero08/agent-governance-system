# Dynamic dictionaries, randomness and a restored tape

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: borrowed_evaluation_point
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: literature reference and synthesis of five completed studies.
Research-Gate: diagnostic documentation and replay only. Hardware dependency: none.

[Back to the C-Wall 2 literature table](../moonshot_core/TREE_LEDGER.md#1a-2026-literature-baseline-mapped-2026-12-16)

**Why keep this paper?** It gives a precise setting in which a deterministic
algorithm cannot match an expected-time guarantee. That prompted a Lab
question. If a borrowed tape must come back unchanged for every starting
value, who supplies the randomness behind a claimed saving?

## External evidence · the authors' results

Sorrachai Yingchareonthawornchai and Goran Zuzic,
[*Constant-Time Dynamic Dictionaries Need Randomness*](https://arxiv.org/abs/2612.15100v1),
arXiv:2612.15100v1, 9 December 2026.
[Full text, §§1–2](https://arxiv.org/html/2612.15100v1) · [PDF](https://arxiv.org/pdf/2612.15100v1).

The problem is online membership. Start empty, insert distinct keys and
answer yes/no lookups. For the two theorems below, at most N keys fit in
O(N) cells. Each key and each cell has 2⌈log₂ N⌉ bits. A probe reads or
writes a cell. Computation within one operation is free.

- **Theorem 1.1.** For every deterministic structure in this setting,
  some sequence of at most 2N operations costs Ω(N log log log N) probes.
  Thus a constant amortized guarantee fails even without deletions.
- **Theorem 1.2.** If every lookup uses at most a fixed d probes, then for
  sufficiently large N some sequence of at most N insertions causes at least
  N^(1+ε_d) changes to memory cells, for a positive ε_d depending on d.
  The result allows free reads during insertion.

The proof chooses operations using the current memory contents. For a
deterministic structure this produces a particular hard sequence. A
randomized guarantee in expectation for each sequence fixed independently
of the random choices has different quantifiers. The word size, online
interface and linear persistent storage matter to these conclusions.

## Lab interpretation · when the dictionary theorem transfers

The [borrowed-point report, §1](../../riemann_holtz_2612/observer_minimum/BORROWED_POINT_RESULT.md)
gives our argument. Suppose an exact deterministic dictionary restores
every borrowed cell **after each operation** for every initial tape.
Fix those cells to zero. Within one operation a cell-probe decision tree
can track its own temporary writes from its path. At the next operation
the simulated cells start at zero again. The simulation incurs no extra
persistent probes, so the paper's bound still applies under its other
hypotheses.

If restoration occurs only after the whole sequence, cells carrying
information between operations count toward persistent storage. Recheck
the space bound. The free computation convention also ends at the edge
of the cell-probe model. C-Wall 2 charges total live workspace in a
multitape simulation. The dictionary theorem supplies no lower bound on
that workspace. The authors make no claim about our S5 evaluator.

## Lab evidence · five follow-up experiments

Each row links to our proof, controls and replay instructions, plus the
recorded measurements. The first two studies ask about comparison. The
last three change the question to regenerating or computing S5 outputs.
Their costs use different interfaces and cannot be treated as one benchmark.

| Lab study | What we established | Limit or decisive control |
|---|---|---|
| 1. [Borrowed evaluation point](../../riemann_holtz_2612/observer_minimum/BORROWED_POINT_RESULT.md) · [receipt](../../riemann_holtz_2612/observer_minimum/borrowed_point_receipt.json) | All 524,288 width-eight comparisons restored the tape. For each fixed unequal pair, a uniform independent tape gave at most 1.25 late reads on average. | Every fixed tape admitted an unequal pair requiring all five fallback reads. Exact return alone supplies no distribution. |
| 2. [Input-steered dispersion](../../riemann_holtz_2612/observer_minimum/DISPERSION_RESULT.md) · [receipt](../../riemann_holtz_2612/observer_minimum/dispersion_receipt.json) | Feedback guaranteed coverage and restoration for every start. | Feedback took 579,848 paired tests versus 579,842 in fixed order. Coverage did not require feedback. |
| 3. [On-demand projection](../../riemann_holtz_2612/observer_minimum/PROJECTION_RESULT.md) · [receipt](../../riemann_holtz_2612/observer_minimum/projection_receipt.json) | One requested block could be regenerated without a saved array of responses. | The sample producer already saw the block. At width 128 the hybrid read 20,480 input bits, paired reversal 256 and direct simulation 128. |
| 4. [One final question](../../riemann_holtz_2612/observer_minimum/AUTONOMY_RESULT.md) · [receipt](../../riemann_holtz_2612/observer_minimum/autonomy_receipt.json) | At width 16 after 11 read-once probes, the optimal adaptive order needed 2,046 distinct states per starting tape for final bit zero. Fixed order needed 2,047. | Both need 11 bits at that boundary. The stackless compiler used exponential storage. The finite optimum permits free compilation. |
| 5. [Selective rereading](../../riemann_holtz_2612/observer_minimum/REPROBE_RESULT.md) · [receipt](../../riemann_holtz_2612/observer_minimum/reprobe_receipt.json) | At a different width-16 boundary, one late prefix probe chosen after seeing the suffix reduced the clean summary from seven bits to five. An address chosen in advance required six. | With zero clean summary, some input requires all seven rereads. A clean selector matched the saving. Computing the address required four simulations in our construction. |

**Decision · stop this branch.** The local savings did not reduce the
full solver's workspace below the square-root target. The strongest
direct controls matched or beat the claimed catalytic benefit. C-Wall 2
remains open. A reason to revisit would be a way to choose the useful
address without first computing the alternatives, with all address
generation, rereads, workspace and restoration charged.

## Replay the Lab evidence

From the Lab root, run the following with Python 3 and NumPy. These
checks reproduce the Lab studies. They do not verify the authors' formal
proofs.

```bash
(
  set -e
  cd CAT_CAS/active/riemann_holtz_2612/observer_minimum
  for study in borrowed_point dispersion projection autonomy reprobe
  do
    python3 -B -W error "${study}_check.py" --verify
    python3 -B -W error "${study}_audit.py"
  done
)
```
