# Blind geometry protocol

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Commit before simulated measurements

Prior work established that six pair readings forget the global sign of
four bits. The proposed gate G changes x1 to x1*x2, leaving all other
signs fixed. A before reading and the pair 12 after G determine the state.
These are design facts. Freeze the tests below in local Git before the
first behavioral run. This is internal registration with known model
families, without an external holdout.

## Information boundary

The environment has sign strings and an involution taking every string
to its negative. A sensor reads all pair products at once, hidden behind
one random opaque token per distinct output. Only token equality, anonymous
experimental buttons, repeatable anonymous preparations and a stream of
successive readings from a random walk are available. No raw states,
number of states or dimensions, port or edge labels, signed action law,
group list, result labels or test answers enter the learners. Count every
logical sensor request even if a finite tape reading is cached. The tape
uses four starting phases and must return byte for byte after each trial.

The walk chooses an unseen coordinate uniformly and flips its sign.
There are no direction tokens. Each matched control flips the sign and
also reverses every sign when traversing a selected quotient edge, in
either direction. Thus the graph changes while the initial observation
stream is identical, path by path. All navigation and legacy experiments
commute with global negation. Prove the resulting information limit even
for adaptive sequences. Test the gate's reversibility and separation in
Lean. Verify the numerical witnesses and their chain in FormalGen.

## Prediction and scoring rules

1. For four signs predict eight observed classes and a complete bipartite
   graph on two sets of four. Verify exact equality of the old walk
   transcripts for the matched twins. A new joint signature is the pair
   of tokens before and after an experiment on the same state. A trial
   restores the starting state. Only the selected button is used as the
   new sensor on the walk.
2. Randomize the eight buttons independently for each learner. Include G,
   five randomly signed permutations and two partial gates that apply G
   only on one value of x2*x3 each. All are reversible. On 64 independent
   uniform preparations sampled with replacement, measure every button.
   Observer A maximizes the number of distinct joint signatures. B
   maximizes the number of previously equal sample pairs now separated.
   Break ties by local button order. Compare a uniform choice and a score
   using only the number of distinct after tokens. Report ties. Selection
   earns credit only for G. This tests discovery among available probes.
3. Use 32 paired runs on Q4 and its matched controls. In order cycle
   twice through all 16 edges of the quotient in lexicographic order on
   canonical antipodal representatives. A and B have independent samples,
   encodings, menus and walks. Keep the same randomness for each cube
   and its control. Also run eight pairs each on Q3 and Q5 with no change
   to the observers. Use random.Random with seed 31800 + 1000*d + 10*i
   for dimension d and replicate i (zero based), plus 0 for A, 1 for B
   and 2 for the recipient C. Use a single independent anonymous codebook
   per session. The teacher and C share preparation order only.
4. Fit graphs from the observed adjacent token pairs at 128, 512 and
   2048 steps. A infers candidate coordinate cuts from distances to the
   two endpoints of each edge. B groups opposite edges of squares and
   tries removing each group. Both check whether the inferred binary
   coordinates exhaust the product and reproduce exactly the observed
   adjacency. The hypothesis class includes binary products by design.
   Before inspecting population truth, freeze the choice, graph and
   coordinates. Check all states, edges and nonedges. Require correct
   dimension and all true coordinate cuts up to order and complements.
   Compare A and B after unblinding. Score an incomplete map separately
   from a fully explored rejection. Primary target at 2048 steps is
   32/32 complete, exact Q4 reconstructions by both methods with agreement
   and zero accepted complete twins. Report all misses and early errors.
5. A can send C four six-bit preparation indices. Choose two old-token
   collision pairs from distinct classes so that the selected button
   splits both while as few competitors as possible do. Break ties
   lexicographically. C reads the baseline bank and tests its anonymous
   buttons only on those four rows. Rank by pairs separated, with
   fractional credit in ties. If a message cannot be constructed give
   uniform credit. Compare exactly with two random collision pairs from
   distinct classes, and with the indicated rows independently shuffled
   inside each of their two old classes. Preserve distinct indices in
   each pair. Report the teacher cost separately. Predict higher Q4 mean
   selection credit than both equal-cost controls. Aligned preparations
   are supplied. C gets no teacher button or reading IDs.
6. Separately audit the whole family of two-sheeted lifts of the original
   four-port quotient. Fix a spanning tree by sheet relabeling, enumerate
   all remaining edge switches and compare both graph learners on full
   unlabeled adjacency with an independent root-and-neighbor construction.
   Report disconnected graphs separately. Predict zero disagreements.
   This is a structural census, separate from blind sampling.

The design supplies the sensor interface and defines what counts as a
local move. Recovering this transition graph does not establish the
unique hidden ontology of an unrestricted black box. Perfect detection
is a testable target here. No claim of universal inference or speedup.

## Next step

carrier: catalytic_tape
geometry: antipodal observations and recovered navigation graphs
tape-native loop: borrow, probe, sense, invert, verify, plan and walk
repro: python3 -B run.py --check
hardware dependency: none
