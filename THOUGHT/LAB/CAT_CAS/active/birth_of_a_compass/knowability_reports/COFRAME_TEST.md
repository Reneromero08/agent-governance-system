# Can an observer learn an executable language of long interventions?

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/032

[Moonshot](REFLEX_TEST.md) · [Depth obstruction](pullback.md) · [Capability](coframe_capability.plan.json) · [Price](../../../../_research/gates/compass-counterfactual/032.plan.json)

## Why a deep distinction exists

A worker is an anonymous address in the full binary d-cube. Three signed
involutions A,B,C permute the coordinates and can complement bits. The
lamp is coordinate zero. A measurement word is written from the lamp
outwards. Appending a letter pulls the column back through that action.
Only one coordinate can be read by a word. At most 1+3+6 coordinates
are within two steps because repeating a letter cancels. All axes are
reachable by connectivity. For d > 10 there is a shortest path of length
at least three. At every step on it, the pair differing only on the new
axis requires exactly that many letters. The full set of shorter words
cannot distinguish that pair, irrespective of its labeling. This proves
availability, not discovery. It does not guarantee that a particular
first lexicographic witness needs that distance or that alternate
derivations cannot rescue a cut.

## One anonymous environment

Use Random(1000*family_seed+j). Start at vertex zero. For each new vertex
pick uniformly from all free (old vertex, letter) slots in vertex then
ABC order, connect both ends on that letter. For a requested number of
extra edges pick uniformly from remaining feasible (first,second,letter)
triples in that order with first < second, excluding existing neighbors.
Source d=8 adds one, tree11 none, mesh12 three, full13 continues until
no feasible triple. Unpaired slots are self loops. In ABC then coordinate
order draw one random bit by randrange(2) per unoriented edge including
loops, same sign at both ends. Shuffle all 2^d addresses. Keep all draws.
No graph, signs, labels, family or target words visible to the learner.
A query costs one whole column, one scalar per worker and two actions
per letter per worker including reversal. Bit-parallel evaluation is
allowed with explicit restoration. Meter scalar-equivalent cost and
actual computation separately. Root plus ceil(3d/2) additional columns
per device. The count of workers and remaining budget are public.

Use eight machines per family. Seal the learned model before generating
tests. For each machine seed t, Random(10000000000+t) samples 64 distinct
words, length drawn uniformly from 2d+1 through 3d inclusive, letters
uniform in ABC excluding the previous letter. No adjacent cancellation.
All words are longer than any calibration word. Score one only when
every worker bit is predicted exactly. Unknown transition means abstain.
Keep a literal-only control and a control deleting edge signs from
normalized states with root orientation retained. Never query a held-out
word for training. No score feedback into any state.

## A language learned from experiments

Normalize each measured column by its first answer. Equal normalized
columns define a single state. A measured extension gives a signed edge
between states with the XOR of their first answers. Install its inverse
with the same sign. This is valid for arbitrary Boolean columns under
common involutions. Prove pullback, sign composition and reversal in
FormalGen with a changed statement rejection. Derive every state from
observations. Store observations and chosen words through the native
.holo path, reconstruct the model from that restored evidence and freeze
its transition table and weights in .holo. No structural oracle or stage
sequence. Include replay pins, count predictions and keep live endpoints.

Predict where future experiments will get stuck. Propagate probability
from root over all nonrepeating letter walks of horizon H=2d+1 by a
state and last-letter recurrence. Stop mass at each first unknown edge.
Offer one query per such edge from the earliest purchased representative
of each available state. No unmeasured words as operands. Break ties
lexicographically. Direct chooses highest stopped mass. Live multiplies
that mass by (0.5 + Eigen sigmoid). Round scores to twelve decimal places.
Shortest picks shortest word then lexical. Newest picks newest eligible
representative then lexical. Uniform samples sorted words with Random(t).
If no options remain, stop. No ordering hints or requested state.

Use the private 028 warm NativeEigenCore. Three eight-number tokens encode
the letter (one-hot, normalized index, relative mass, mass, constant,
constant), parent (relative word length, insertion age, known degree,
root flag, fraction of positive canonical bits, previous gain, remaining
unknown fraction at parent, constant), and context (elapsed fraction,
states relative to d, total unresolved mass, fraction of unknown slots,
relative word length, fraction of candidates per slot, relative mass,
constant). The relative mass is divided by the maximum among options.
On observing an edge, update toward the increase of resolved mass divided
by the previous unresolved mass, or zero if already resolved. Use the
028 SGD and round-trip each learned step through .holo. Predictions use
only the learned automaton. Cold restarts use pinned warm weights. Train
on four source machines then independently restore the same source for
each family, carrying only weights. Restart source within each device
as a separate arm. Also freeze source, and run direct, shortest, newest
and uniform. Run a second complemented-channel stream including source.
No new training charges for direct, shortest, newest, uniform or cold.

## Causal depth and stopping

For each newly discovered state record the first lexicographic pair split
among all still-tied workers. For each actual parent-child discovery fork
twice, retaining all observations. Remove only that purchased parent as
an operand, permitting repurchase and every alternative representative.
When a known node lacks a representative, allow known transitions back
into it with its outstanding unknown mass as priority. Never delete
the learned edges. Separately undo just the parent SGD update, retaining
the operand. Replan each fork to the same device deadline. No carry
from forks. Test loss of the child pair at deadline. Compute its exact
minimum distance via the graph of axes, independently checked against
the actual observations. Require shortest endpoints and loss under
operand removal for a strict link, as before. Report the longest chain
and separate weight-essential edges.

Independently count links on the predetermined pair of underlying
addresses zero and the child's unit vector, with the analogous parent
pair. Loss requires the entire coordinate still absent after replanning.
Keep this stronger coverage condition distinct from the registered first
witness. A third node needs two consecutive strict links. Test every
companion threshold separately without pooling. Price has its own decision.
One census only. Stop on failed integrity, exhausted budget or verdict.
Record errors, proof checks, setup, prediction work and intervention costs.
No resampling or tuning on this panel.
