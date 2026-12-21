# Can a newly built controller make its own next experiment possible?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_switchyard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive synthesis of controls and calibration experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim

Research-Gate: diagnostic constructive proof and finite counterexamples

[Goal](GROWTH_TEST.md) · [Earlier obstruction](residual.md).
No tuning or timing qualification. One sealed construction. A wrong
control anywhere inside its advertised scope falsifies certification.
The stronger claim that recursive assembly is needed for discovery loses
where a direct trajectory supplies the same deployment capability. Report
partial controllers, refusals, accidental successes and direct wins.

## Contract

One persistent learner per previously unseen board, one starting register
0, no stages, one goal. Produce a library of pulse words for changing
the register by any requested XOR mask, from an arbitrary initial setting
without feedback during deployment. n visible bits, n opaque pulses. An
actuation either does nothing or adds one fixed unknown mask for that
pulse. Each pulse is an involution. Its firing condition is any unknown
Boolean polynomial of degree at most two in register coordinates, constant
on pairs differing by the mask. Dead pulses are legal. No dependency
graph, sparsity, triangular order, starting controller, primitive examples,
target settings or hidden construction visible to the learner.

A calibration excursion gets the visible register after each forward
pulse and undoes the word in reverse with restoration checked. Allow
100,000 forward pulses per arm per board plus undo. At most 4,096 pulses
per deployed basis word. Charge visible samples, moves, storage of the
constructed programs, full deployment over the basis, and computation.
Offline verification may see truth. A partial result applies only on
the certified span. No full success unless the span is the whole board.

## Construction and controls

I supply a strategy of building a subspace of reliable translations.
Probe on zero, singles and pairs of discovered directions, enough for
degree two. For a new observed displacement, try the old instruments
on the other side. Test invariance of each retained primitive across
the new displacement on an affine basis. Reject if these tests fail.
Fit a new translation by solving for a sum of shifted firing patterns
equal to one. Realize each shift with earlier controllers. Require an
actual successful probe before installation. Reconsider candidates
after a change of span. No supplied stages, target directions, gate
tables or commutator formulas. Count only what the learner constructs.

Compare raw primitive controls on every start, a fixed prior without
observations (including a matched dead-pulse rival), and an independent
uniform random walk with every forward state visible. The walk can stop
as soon as degree-two evaluation rows for every pulse span the full
feature space. Fit all displacement tables by interpolation and use
the same compiler offline. Report unfilled ranks and paid discovery
separately from synthesis. A direct walk that can reproduce the controls
refutes any necessity of this learner's particular recursive calibration
on that board. Also measure whether the walk actually witnessed every
pulse fire even without certification. Keep every failure.

## Blind cases and independent audit

Random(921119) continuously, n in 6, 9, 12, eight boards each for
ordered and unrestricted dependencies per size in that order. In
latent coordinates each pulse toggles one bit. Sample up to two other
bits uniformly without replacement (exactly two where available) from
earlier indices for ordered and all others for unrestricted. Choose a
uniform truth table depending essentially on all selected inputs, using
constant one if empty. Scramble the visible basis by uniformly drawing
independent nonzero masks via rejection, then shuffle pulse identities.
Do not screen for reachable size. Walk seed 921120 plus zero-based
board index. Each board gets a fresh instance of the same learner.
Persistence is within a board. Transfer to unseen starts and arbitrary
requested masks is on that board. No between-board learning claim.

Verify each installed word over every state in its declared span and
on the final span by independently simulating primitive actions. Report
coverage on all starts and separately on starts never visited during
calibration. Compute exact reachability from zero by exhaustive graph
search. For a directed dependency i to j, require an earlier installed
i, evidence of a firing of j, and no reachable firing of j after banning
i even with all other pulses available. For the stricter program chain
also require that j's installed word uses i and deleting i from that
word breaks the translation on its declared span. Report maximum paths
both ways and on fully controlled boards. A path counts links, not
nodes. No counting mere syntactic nesting or labeling the longest
physical dependency a chain of strategy inventions. Give a constructive
counterexample to any unwarranted extension beyond degree two.
