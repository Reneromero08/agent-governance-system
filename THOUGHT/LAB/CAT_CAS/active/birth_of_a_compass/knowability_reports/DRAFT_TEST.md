# Can the Compass learn to change how it grows the next experiment?

FRAME: readout
OFF-FRAME: lossless byte retrieval by batched prefix verification
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_draft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn an experimental search program from its own rejected branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline byte-stream verification, no inference speed or hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/068

[Plan](../../../../_research/gates/compass-counterfactual/068.plan.json) · [Earlier limit](octant.md) · [Earlier learned search](search_rule.md) · [Resident prefix work](../../../../_refactor/handoffs/NEO-20261222104311.md)

## Change the source of experience

The observer receives a 4,096 byte prefix and must recover the following 512 bytes exactly. One synchronous call proposes a prefix-closed tree of up to 16 nonempty byte strings extending the current prefix. The verifier follows the longest actual path, then releases the next actual byte too if one remains. Each accepted or rejected branch changes the evidence for where to spend future query capacity. Never issue a proposal past the horizon. No text, name, length beyond the horizon, seeded task ID or alternative outcome comes from a file before release. Results concern this oracle. They cannot predict tokens per second.

The learner is given a suffix prediction engine, priority queue, greedy rule induction and verification interface. Its jobs are to grow the query trees, learn new executable prioritization tests, and use the resulting distribution of failures to generate more practice. We supply neither a correct priority formula nor labels for which rule to add, and never intervene between descendants. All arms can build the same physical experiments. Any gain here is computational. Counterfactual tests isolate scoring, curriculum and reconstruction separately.

## Frozen source

Use Git 0d556148c49ccba5892dba914010a3b9fa6a05a4. Use regular blobs of at least 6,144 bytes, excluding AGENTS.md, without executing file contents. Within each source sort by SHA256 of ASCII draft/ followed by the raw Lab-relative path, then by path. Keep distinct blob IDs, excluding earlier selections globally. Take the first twelve .py and twelve .md files under CAT_CAS/active excluding birth_of_a_compass. The first eight of each are practice and the last four development. Use only bytes [1024,5632) in each. Seal the complete lineage and selected programs before accessing the test files. Take twelve distinct .py files under EIGEN_HOLO then twelve .md under FORMULA by the same rule. No filtering, redraws or chosen favorable offsets. Keep only digests, paths, counts and program records in the evidence.

## Queue and evidence

Index actual past n-grams of order 0 through 12 ending before the unknown suffix. Score hypothetical children against that frozen past, with the parent proposal appended to the conditioning context only. Start with a uniform 256-byte distribution. For each available suffix in increasing length update p(x) to (count(x) + D p(x))/(T + D) with total count T and distinct symbols D. Offer up to four most probable children by this distribution, lower byte first on equal probabilities. Each expansion adds the chosen node to the tree and proposes its children. Use log probability of the entire speculative path for initial priority. Resolve ties by shorter length then byte string. Stop at 16 selected nodes or exhaustion. All score edits retain the same children generator.

Use the following integer evidence at a proposed node. Depth, edge rank starting at zero, longest suffix order with data, longest order supporting this edge, its count, total and distinct count at that supporting order, gap to longest available order, negative edge log probability in eighth bits, negative path log probability in eighth bits, maximum edge surprisal so far in eighth bits, minimum supporting order so far, sum of edge ranks, maximum rank so far, byte and parent byte. Round to nearest even and clip features to [0,255]. Also allow a feature for the current predicted probability on the 0..255 scale. Future edits can branch on what earlier ones believed. Recompute that feature at each edit. Give no unseen metadata or grammar.

Turn the initial path probability into a log odds score in sixteenths of a natural log unit, rounded nearest even and clipped to ±192. For the unedited analytic arm compare the original unrounded path probabilities. For learning start from the integer score. At every queried position every offered node, selected or unselected, is one training example. The target is one if its whole proposal matches. The receipt determines the label because every offered node has its parent selected. A mismatch anywhere through the parent refutes it, otherwise its last byte is known. Prohibit future peeking even on rejected branches. Replay practice to train each subsequent generation using only that generation's receipts.

## Self-editing

Fit one binary tree per generation. For every example let p be the logistic of its current score divided by 16. Use integer gradient G = round(4096p) − 4096 y, curvature H = max(1,round(4096p(1−p))). At each node aggregate G,H. Split at the integer feature threshold maximizing the sum of G²/(H+8192) on the two children, requiring a strict gain over the parent and at least 64 records per child. Use float64 for this score, feature order then lowest threshold on ties. Grow at most four levels. At leaves emit round(−12 G/(H+8192)), clipped to ±32. Add to the running integer score with saturation at ±192. Restore each generation from a tape-sealed program before its next rollout.

Use eight edits per trajectory, unless an entire edit has zero updates. Choose the prefix with fewest development calls including generation zero, ties to earliest. Each development pass is cold apart from the program and actual revealed prefix. Repeat with a trainer whose examples always come from the initial integer queue. Recompute every current score and feature on this frozen inventory. Both learners have all earlier verified bytes and eight updates. Independently rebuild the adaptive lineage from the practice data with no saved rules. Replay the selected installation on the same revealed bytes with an independently constructed suffix index. A changed program or action violates the control. Check arm parity and exact coverage in all cases.

Other rivals use the same number of verifier slots. Pure longest-order priority uses products of maximum-likelihood frequencies at the longest nonempty order, with its own top four proposals. Most-recent copying selects the last occurrence of the longest matching nonempty suffix up to length 12 with at least one known successor, repeats the continuation at its matching distance if it overlaps, and issues the single path through length 16 or the remaining horizon. If no match exists use the last byte repeatedly. Include the full first edit and the unedited integer queue as competitors.

Score the smallest total across competitors separately per test family. Withhold each installed adaptive edit in turn, preserving all others and the complete accessible prefix on every call. Recompute the queue and dynamic features from scratch. Count consecutive deletions causing a strict cost increase. Report first and last edits, logs of all development calls, exact totals, program sizes, computation, candidate and executed nodes. Distinguish changes under knockout from improvements against the equal-training control and from irreversible changes to access. One registered run and replay only. Cap the initial run at 1,800 process CPU seconds. Save incomplete evidence on failure. No editing policy or study after inspecting transfer.
