# Learning to address a child port

FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_willow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic learned communication rule and failed competitive test for compass-counterfactual/052

[Plan](../../../../_research/gates/compass-counterfactual/052.plan.json) · [Test](WILLOW_TEST.md) · [Result](../../../../_research/gates/compass-counterfactual/052.result.json) · [Pairs](willow_pairs.json) · [Ledger](willow_ledger.json)

**STOP_LOCAL_TUNING.** Removing a pulse immediately reduced unique matches in 153 of 155 nonzero file-rounds. Recompiling without the dedicated sent-word input reproduced all 155. Useful interventions and a new ability to design interventions are different claims. Zero trees qualified for two consecutive exclusive decisions.

## Who supplied what

[Grove](grove.md) gave an unlimited-time price for breaking sibling symmetry. Here we supplied directed access, a public class dictionary, a local counting grammar, a greedy intervention simulator, a one-step ambiguity penalty and an eight-round deadline. Each vertex starts with its type, root flag and arity. The parent sees child order. Each child lacks its own index. Each round neighbors receive the whole old record as a class label. A parent may also send a private bit to each child. Records retain the observations, including those bits. This changes the channel from Grove.

On four training files per panel the Compass tried 1,379 expressions per step (11,032 total). It chose a first pulse wherever an odd number of later siblings had the same current label. For all seven remaining rounds it chose the second child of each currently equal class. We supplied neither a target bit vector nor that sequence. The learner selected within a fixed grammar. No neural weight changes or new physical channel were learned.

Retraining with the sent-word field disabled tried 461 expressions per step (3,688 total). It recovered exactly the same eight expressions. Current labels already reflect the private bits received. Matching labels imply matching received words. The learned rules never read the separate word field. This tests the additional input while preserving all previous observations. It does not test erasing experience.

## Frozen transfer

[Training seal](willow_policy.holo) preceded fresh files. [Action seal](willow.holo) preceded grading. One program crossed both panels of 16 files each, indices 16–31. Each test matches two independent permutations of the same parsed file by unique labels. The two views agreed and cyclically shifted truth gave zero correct matches. This measures correspondence under relabeling. Transfer between independently learned representations remains open.

| Panel | Live unique at deadline | Broadcast only | Live cost | Retrained cost | Binary cost |
|---|---:|---:|---:|---:|---:|
| Syntax | 13,092 / 13,092 | 8,631 | 21,363 | 21,363 | 21,725 |
| JSON | 3,060 / 4,774 | 152 | 41,901 | 41,901 | 29,425 |

Lower cost wins. Each view pays one per unmatched vertex per round, one per private one and eight per remaining unmatched vertex. Score one view. Of twelve alternatives, the retrained controller tied on syntax and alternating pulses cost 21,368. Binary rank left 256 JSON vertices unmatched and saved 12,476 units. Both panels missed the required 16-unit win. The census describes these files only.

Live used 1,796 and 3,447 pulses respectively in 104,608 and 38,064 available directed slots. Ordinary labels took 1,990,704 and 527,296 bits per view under the shared vocabulary. Dictionary construction, ordinary traffic and learning time are outside the price. Observed CPU seconds were 0.275 live and 0.167 restricted for learning, 0.882 live and 0.531 binary for deployment, 8.078 through sealing all arms and 4.728 further for verification and grading. Elapsed 21.273 seconds, peak 600,580 KiB. Separate replay and proof excluded. No speed claim.

## Why the rule breaks at scale

Post hoc analysis of sealed actions only. Consider identical ordered sibling subtrees receiving the same sequence of private bits at their roots. By induction all corresponding records agree. Root inputs agree because the parent is common. Internal ordered lists then agree, so deterministic internal actions and corresponding child observations agree. The entire copies stay paired.

The first bit makes at most two groups. Within each, follow the copies receiving only zeros afterward. They still have equal labels, so a second-occurrence rule can remove at most one of them per round, even with other children present. After another t rounds each first group can fully separate at most t + 1 copies. Thus R rounds permit at most **2R** identical siblings for this program. Arbitrary R-bit tags allow up to **2^R** distinct words. At R = 8, 16 is feasible in the abstract count. For r > 16 at least r − 15 copies remain tied, since at most one surviving group can have size one.

Training maxima were 12 on syntax and 17 on JSON. The failure was already possible in training. Fresh maxima were 15 and 182. A small group can also fail because observations arrive late. The ceiling is necessary, never a guarantee.

* Applying the bound recursively and counting each tied subtree once forces at least 1,131 JSON vertices to remain unresolved. Fixing the observed first split raises this to 1,152.
* With all eight tags fixed, 1,242 vertices share identical paths of ordered subtree types and incoming words. They remain tied under any number of further ordinary broadcasts. A second count by repeated sibling words agrees. The other 472 unresolved vertices have distinct eventual signatures and ran out of rounds.
* [Lean](Willow.lean) checked the induction on counts, capacity, overflow and boundary under the one-removal premise. [The binding script](willow_proof.py) checks sealed words, that premise on the data, the pinned theorem skeleton and rejection of a changed statement. The tree reduction above is a mathematical argument outside Lean.

The training objective rewards resolving cheap ambiguities now. It contains no test of how a rule's capacity grows. A stronger target is for the learner to construct a stress test from a failure within its own training observations and use that test to reject its own rule before transfer. The bound here was analyst-derived and cannot count as autonomous discovery.

## Replay

Run beside this report in order. The verifier independently reconstructs the frozen decisions. Check mode reproduces the seals and prices.

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_willow.py
../../../../../../.venv-linux/bin/python -B -W error audit_willow.py check
../../../../../../.venv-linux/bin/python -B -W error willow_proof.py
```
