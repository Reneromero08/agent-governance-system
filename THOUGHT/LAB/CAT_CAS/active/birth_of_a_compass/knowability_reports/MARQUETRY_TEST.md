# Can the Compass recognize a missing decision before it measures?

FRAME: readout
OFF-FRAME: aggregate acquisition for bounded binary prediction
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_marquetry.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize observations whose absence excludes every common optimal decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived bits and anonymous aggregate access in software

Research-Gate: diagnostic preregistration for compass-counterfactual/061

[Plan](../../../../_research/gates/compass-counterfactual/061.plan.json) · [Recompilation](filament.md) · [Prior stop](latticework.md)

## Objective and access

Solve a distributed training task. Given an archive with private binary outcomes, minimize squared error on its population with a predictor that can inspect at most three of eight attributes per record. Each observed bit can control the next test. Predict the empirical positive rate at each leaf. The cost is the number of remote scans needed to return an exactly optimal program and its leaf probabilities. No prediction on future files is claimed. Evaluate the unchanged acquisition strategy on two fresh archive families. The learner sees each bank independently. The program grammar, objective, query ranking and proof methods are supplied.

Use Git 2629fbffd9a86cff429a1b9699cff37b902c09f6. For code use AGENTS Python files and for prose use CAT_CAS/active Markdown excluding AGENTS.md. In each family sort paths by SHA256 of UTF-8 'marquetry/'+Lab-relative path then path. Take the first 64 distinct 4096-byte prefixes across both, code first, rejecting shorter files and any prefix in the Latticework manifest. Each four consecutive files form a bank. Within each prefix take 3640 disjoint nine-bit records, low bit first per byte. Use the first eight bits as binary attributes numbered from zero and the ninth as outcome. Discard unused bits. No script execution or language assumptions.

One paid scan provides input counts for all 256 words without outcomes. Seven calibration scans each read one bit (0 through 6) as address and return all separate attribute/outcome tables there. This supplies the positive mass of every conjunction of at most two bits. Every later scan reads bit i and then j if zero or k if one, routing to four addresses. It returns the same per-address counts for each attribute and outcome. With known pair counts this exactly adds all positive triple moments containing pair ij or ik. For the zero branch subtract its count from the known pair. Use j,k distinct from i. Reversing j and k exposes the same information, so ask with j < k. Repeating j can only expose a subset. Use the same access for all arms. Return aggregates through a restored catalytic tape. Charge the inventory, calibration, all acquisitions and compilation, including alternatives and grant tests. Computational costs are reported separately. No runtime claim.

## Certificate that constrains the experiments

A prefix assigns the first two reads of a predictor, using all 392 ordered choices including j=k. For each of its four paths the last split could read any of six remaining bits. A triple's eight positive counts are affine with slopes ±1 in its all-ones positive count. Intersect the eight intervals from zero to input mass, fixing measured triples exactly. These marginal intervals can be wider than the jointly feasible set. Compute the most optimistic split cost over that interval at one of its endpoints by concavity of the refitted squared error. A finite achievable price uses the best fully known split or the constant leaf. Use exact fractions. At each path take the least optimistic price and the least achievable price separately, then sum over the four paths. Stop when the best achievable price equals the smallest lower bound. The fully measured table is sufficient. Ties in cost prefer lexicographic decisions, with the constant leaf before a split. No repeated test or early leaf can beat every padded tree.

For each prefix with lower bound L below the best achievable total U, collect the positive gaps from path upper to path lower. Assign that prefix's threat U−L to the unknown triple attaining each path lower bound, in proportion to those gaps. A known path lower bound equal to its upper creates no debt. Sum over prefixes. Choose the scan covering greatest total assigned weight, then greatest number of still unknown triples, then lexicographically earliest (i,j,k). Use exact weights. Rebuild after every response. This is the only live controller.

Use three comparators. The direct controller takes the prefix with the lowest optimistic total and acquires both its edges. For repeated edges add a second edge at that root maximizing new coverage. The coverage controller chooses the most unknown triples. The complete schedule uses (0,1,2), (3,0,1), (2,1,3), then the same with four added to each index. Skip already covered scans. Use lexicographic ties and the same stopping test for everyone. At most 56 informative scans after calibration. One attempt. No tuning.

## Prospective decision witnesses

Given only the inventory and previous readings, before charging a live question try to construct two laws that differ in an unobserved moment it will disclose. Each law assigns a rational expected positive mass between zero and the inventory count at each input. The learner does not assume deterministic labels. The actual banks have integer counts. The alternatives describe bounded conditional probabilities. They need not encode source files.

When possible require both laws to agree on the complete alternative question from the previous step (defined below). Choose the highest-weight new triple in the live scan outside that grant, breaking ties by increasing bitmask. If there is none, drop the grant and record a break. Maximize the difference on this triple by a joint linear program with the measured moments fixed for both laws, and equality on all granted triples. Use SciPy HiGHS dual simplex once. Recover each variable with denominator at most one million. Require exact feasibility after reconstruction and a nonzero separation. A failed reconstruction, zero separation or an inconclusive optimum earns no credit. LP optimality is unnecessary. This audit operates before the actual reply and cannot change the controller's choice.

For each feasible pair solve independently for the minimum summed loss of any **common** three-read tree, allowing separate optimal forecasts for its leaves after disclosing which law is real. Compare with the sum of the two independent minima. A strictly positive gap is a verified decision link. Equality disproves forced choice for this pair. Compute the next live question under each of the two hypothetical replies. After the actual answer choose as the next grant the first nonterminal alternate (maximized bank first) disclosing a different set of remaining moments from the actual next question. Only a verified link can supply a grant. Count a chain when the following purchase is itself verified with that grant enforced. Maintain the same rule to exhaustion. These are separate alternative pairs along one actual path. This intervention tests access and a decision fork. Any other measurement could also distinguish the pair. No claim of a unique minimum acquisition schedule.

Seal questions, alternative laws and replies before grading against individual records. Recompile live choices from the retained aggregates, verify all replies independently, reprice all returned programs and verify their optimum with a separate raw-data tree calculation. Check complement symmetry. Report the maximum linked depth, cost, lower-bound failures, paired effect and all controls. STOP_LOCAL_TUNING on any registered miss.
