# The Geometry of Knowability · Lab reports

[Compass home](../README.md) · [Gold nuggets & harvest map](../GOLD_NUGGETS.md) · [Complete grouped catalog (all 1,973 files)](CATALOG.md) · [Find a gate by number, question or filename](../COMPASS.html#gates) · [Browse all the reports](../COMPASS.html#reports)

## How to review the record

Research-Gate: diagnostic index of historical decisions through compass-counterfactual/104. No current promotion.

The names are study labels. The numbers below belong to `compass-counterfactual`.
A reader number, a Primon study number and a gate number can refer to different experiments.
The [register](../COMPASS.html#gates) links to the [official records](../../../../_research/gates/compass-counterfactual/).
A stopped run can still contain a useful counterexample. Some runs stopped before scoring.

| Gates | Question | Suggested entry |
|---|---|---|
| 001–012 | What does a failed action reveal? | [Regret](regret.md) and [Graft](graft.md) |
| 013–020 | Can a discovery make a new experiment possible? | [Kiln](kiln.md), [Keystone](keystone.md) and [Folio](folio.md) |
| 021–034 | Can the learner change its language and its questions? | [Protocol language](protocol_language.md), [Rivals](rivals.md) and the [administrative stop for 034](../../../../_research/gates/compass-counterfactual/034.stop.json) |
| 035–056 | Can failures change what the learner remembers or measures? | [Bytecode](bytecode.md), [relevance](relevance.md), [active reads](active_reads.md) and [Recourse](recourse.md) |
| 057–068 | When is feedback essential? | [Twill](twill.md), [Damask](damask.md) and the [fixed-script counterexample](suture.md) |
| 069–084 | Can one measurement enable another? | [Shelf](shelf.md), [Heron](heron.md) and [Maple](maple.md) |
| 085–102 | What survives a real model handoff? | [First CatOS failure](scientist.md), [Afterimage](afterimage.md), [Faultline](faultline.md) and [Recast](recast.md) |
| 103–104 | Can it predict unseen interventions? | [Blind grouping](section.md) and [arithmetic reuse](register.md) |

### Compare the same archive under three access rules

| Study | Available to the learner or analyst | Evidence |
|---|---|---|
| [Retrospective calculation](phase_slabs.md) | Analyst saw original and exported model state | [Witness](phase_witness.py) · [calculations](phase_slabs.json) |
| [103](section.md) | Anonymous inputs and responses, with engineered grouping among the options | [Reader](section_reader.py) · [forecasts](section_forecasts.json) · [checker](section_verify.py) |
| [104](register.md) | Same anonymous training data, with arithmetic construction and a reuse rule | [Reader](register_reader.py) · [forecasts](register_forecasts.json) · [checker](register_verify.py) |

For a fair comparison, use the [104 score table](register_chart.png). It evaluates both predictors on the same new interventions. The two original test sets differ.

### Six historical review decisions

Of 104 registrations, six reached the review threshold when scored. The other 98 stopped. Earlier eligibility has no continuing authority. Open the reports to check exactly what each result depended on.

- [013 · Kiln](kiln.md) used a measured result to make another input.
- [017 · Keystone](keystone.md) inferred necessary choices under a monotonicity promise.
- [020 · Folio](folio.md) retained installations across tasks. Both arms used the same symbolic planner.
- [057 · Twill](twill.md) turned local signal histories into addresses.
- [059 · Damask](damask.md) changed what four bits could distinguish.
- [103 · Section](section.md) found shared directions under a supplied fitting procedure.

## Earlier overview and subject guide

The illustrated overview ends at 083. The original subject index and the expanded data links below remain useful for looking up claims by failure mode.

[Maple · when two individually uninformative measurements matter together](maple.md) follows up on page 12. The learner recovered both necessary sensors. Its fixed cutoff failed to transfer reliably.

**[Final report through Compass gate 083](Geometry_of_Knowability.pdf)** · A 14-page synthesis of what an observer can distinguish, interpret and use. Page 9 compares real reply histories. Page 12 shows why two individually uninformative measurements can settle a question together. [Rebuild the figures and report](build_knowability_report.py) here with `python3 -B build_knowability_report.py` using NumPy, ReportLab and the system DejaVu fonts.

Read [The Geometry of Knowability](THE_GEOMETRY_OF_KNOWABILITY.md) for the illustrated story of two worlds that look identical to an observer. The reports below trace the experiments behind it.

**Where did the distinction go?** Two instruments can give the same wrong answer for very different reasons. Start with the failure you see, then follow the report to its measurements, controls and proof assumptions.

| If you see this | Open | First comparison |
|---|---|---|
| Two possible worlds produce the same readings | [Observers and calibration](observers.md) | Unsigned versus signed moves, shared versus isolated reversals |
| The closest match fails, or the instrument misses a zero | [State identification and zero counts](identification.md) | Label assignment, an independent fourth zero and the underlying coefficients |
| A better fit gives a worse answer | [Prime weights and disclosure costs](weights.md) | A missing mode, an exhausted search interval and a compensation error |
| More samples fail to separate two signals | [Frequencies and orientation](frequencies.md) | Sample spacing, neighboring harmonics and a missing direction convention |
| Correct readings cease to identify the same object | [Binding and memory](binding.md) | Linked rows versus anonymous lists, actual replies versus all permitted replies |

## Enter the hypothesis

**Entropy is the boundary.** Use this [Lab rule](../../../DIRECTION_LOCK.md#why) when framing a Compass experiment. Say which distinctions the observer receives, which are withheld and what question must be settled. Predict how changing one boundary condition will change the answer, then test that prediction. Track the alternatives that remain compatible together. An empty set calls for revisiting the assumptions. A nonempty set whose members all agree settles the question under those assumptions.

In [Study 268](../automorphic_instruments/one_digit/STUDY268.md), knowing that each fit belonged to exactly one wave reduced 32 local choices to one assignment. Duplicating one compulsory choice left none. A separate test found that neither of two synthetic finite waves could satisfy the proposed infinite reflection law within the stated bounds.

## What must survive until the next instrument arrives?

Use the topic headings below to follow the argument. For a specific
measurement, open its report first. The test records the question and
controls, and the paired observations and ledger let you inspect the evidence.

<details>
<summary>Find the test, data and replay code for the ledger studies</summary>

| Report | Design | Data | Replay sources |
| --- | --- | --- | --- |
| [Can two encoders assign the same meaning to a reply?](kauri.md) | [Protocol](KAURI_TEST.md) · [Program](kauri.holo) | [Scores](kauri_pairs.json) · [Decisions](kauri_results.json) | [Replay](kauri.sh) · [Audit](kauri_audit.py) |
| [Can a hidden response conceal optimizer memory?](juniper.md) | [Protocol](JUNIPER_THEORY.md) · [Native verification](juniper_native_results.md) | [Native calls](juniper_native.json) | [Certificate](juniper_proof.py) · [Replay](audit_juniper_native.py) |
| [How many signs certify a response law?](ironwood.md) | [Protocol](IRONWOOD_THEORY.md) | [Counterexample](ironwood_fork.py) | [Constructor](ironwood.py) · [Bound](ironwood_box.py) |
| [Can sign readings reveal when a final correction is impossible?](hickory.md) | [Protocol](HICKORY_THEORY.md) · [Law](hickory.holo) | [Scores](hickory_test.json) · [Final weights](hickory_outcomes.jsonl) | [Replay](audit_hickory.py) · [Checker](hickory_proof.py) |
| [When must an answer change the next experiment?](beech.md) | [Protocol](BEECH_THEORY.md) · [Program](beech.holo) | [Evidence](beech_test.json) · [Calls](beech_calls.jsonl) | [Replay](audit_beech.py) · [Checker](beech_proof.py) |
| [Can every smaller training experiment miss the same answer?](alder.md) | [Protocol](ALDER_THEORY.md) · [Rule](alder.holo) | [Evidence](alder_test.json) · [Calls](alder_calls.jsonl) | [Replay](audit_alder.py) · [Checker](alder_proof.py) |
| [Which part of a weight change escapes the learned sensor?](linden.md) | [Protocol](LINDEN_TEST.md) · [Rule](linden.holo) | [Evidence](linden_test.json) · [Replay](audit_linden.py) | [Checker](linden_proof.py) · [Lean](Linden.lean) |
| [Can a certificate of failure generate the next experiment?](banyan.md) | [Proof targets](BANYAN_THEORY.md) · [Law](banyan.holo) | [Exact](banyan_exact.json) · [Native](banyan_native.jsonl) | [Replay](audit_banyan.py) · [Checker](banyan_proof.py) |
| [Can the outcome of one key edit determine the next experiment?](sorrel.md) | [Protocol](SORREL_TEST.md) · [Learned program](sorrel.holo) | [Scores](sorrel_pairs.json) · [Native replay](audit_sorrel.py) | [Counterexample](sorrel_proof.py) · [Lean](Sorrel.lean) |
| [Can intervening readings determine the next learned row?](larch.md) | [Protocol](LARCH_TEST.md) · [Controller](larch.py) | [Interrupted journal](larch_calls.jsonl) · [Prefix](larch_prefix.holo) | [Native replay](larch_prefix.py) · [Proof](larch_proof.py) |
| [How many comparisons verify a proposed 32-channel transfer?](heron.md) | [Protocol](HERON_TEST.md) · [Learner](heron.py) | [Stopped acquisition](heron_stop.json) | [Counterexamples](heron_proof.py) · [Conditional arithmetic](Heron.lean) |
| [When do three readings make an adapter experiment reliable?](kestrel.md) | [Protocol](KESTREL_TEST.md) · [Learner](kestrel.py) | [Decisions](kestrel.holo) · [Transfers](kestrel_test.json) | [Replay](audit_kestrel.py) · [Bounds](kestrel_proof.py) |
| [Can a frozen output head prevent even an oracle from reaching the target?](fulcrum.md) | [Protocol](FULCRUM_TEST.md) · [Learner](fulcrum.py) | [Program](fulcrum.holo) · [Attempts](fulcrum_test.json) | [Replay](audit_fulcrum.py) · [Verified count and proof](fulcrum_proof.py) |
| [Can the learner build a detector for a signal too weak to see alone?](ochre.md) | [Protocol](OCHRE_TEST.md) · [Learner](ochre.py) | [Instrument](ochre.holo) · [Measurements](ochre_decisions.json) | [Replay](audit_ochre.py) · [Proof](ochre_proof.py) |
| [When can silence make another probe possible?](halite.md) | [Protocol](HALITE_TEST.md) · [Learner](halite.py) | [Seal](halite.holo) · [Counterexamples](halite_test.json) | [Replay](audit_halite.py) · [Proof](halite_proof.py) |
| [Does learning make a previously unsafe probe admissible?](parallax.md) | [Protocol](PARALLAX_TEST.md) · [Learner](parallax.py) | [Law](parallax.holo) · [Native witnesses](parallax_test.json) | [Replay](audit_parallax.py) · [Proof](parallax_proof.py) |
| [Can imagined experiments teach a calibration rule?](sienna.md) | [Protocol](SIENNA_TEST.md) · [Learner](sienna.py) | [Rule](sienna.holo) · [Decisions](sienna_decisions.json) | [Replay](audit_sienna.py) · [Proof](sienna_proof.py) |
| [Can the learner answer later comparisons after disconnection?](fresco.md) | [Protocol](FRESCO_TEST.md) · [Learner](fresco.py) | [Programs](fresco.holo) · [Decisions](fresco_decisions.json) | [Replay](audit_fresco.py) · [Proof](fresco_proof.py) |
| [Which failed changes combine into a legal experiment?](mica.md) | [Protocol](MICA_TEST.md) · [Learner](mica.py) | [Rule](mica.holo) · [Decisions](mica_decisions.json) | [Replay](audit_mica.py) · [Proof](mica_proof.py) |
| [Can a cancellation point predict whole weight edits?](opal.md) | [Protocol](OPAL_TEST.md) · [Learner](opal.py) | [Law](opal.holo) · [Writes](opal_ledger.json) | [Replay](audit_opal.py) · [Proof](opal_proof.py) |
| [Can a failed weight edit teach the equations of a safe one?](etch.md) | [Protocol](ETCH_TEST.md) · [Learner](etch.py) | [Law](etch.holo) · [Writes](etch_ledger.json) | [Replay](audit_etch.py) · [Proof](etch_proof.py) |
| [Can a search result make a previously impossible query useful?](shelf.md) | [Protocol](SHELF_TEST.md) · [Shortest path](SHELF_BOUND.md) | [Program](shelf.holo) · [Traces](shelf_ledger.json) | [Replay](audit_shelf.py) · [Proof](shelf_proof.py) |
| [When do five readings replace 1,365 fixed probes?](umbra.md) | [Theory targets](UMBRA_THEORY.md) · [Theta energy](../automorphic_instruments/theta_return/ENERGY.md) | [Inherited rule](thimble.holo) | [Certificate](umbra_proof.py) · [Lean](Umbra.lean) |
| [Can one completed transcript simulate every later experiment?](draft.md) | [Protocol](DRAFT_TEST.md) · [Cost identity](Draft.lean) | [Programs](draft.holo) · [Ledger](draft_ledger.json) | [Replay](audit_draft.py) · [Proof](draft_proof.py) |
| [Can every optimal tree need three consecutive direction changes?](octant.md) | [Protocol](OCTANT_TEST.md) · [Axis bound](OCTANT_BOUND.md) · [Feedback](OCTANT_FEEDBACK.md) | [Trees](octant.holo) · [Certificates](octant_feedback.json) | [Replay](audit_octant.py) · [Proof](octant_proof.py) |
| [Can one pair of measurements teach a multichannel update?](thimble.md) | [Protocol](THIMBLE_TEST.md) · [Lean](Thimble.lean) | [Ledger](thimble_ledger.json) · [Program](thimble.holo) | [Replay](audit_thimble.py) · [Identification](thimble_proof.py) |
| [How can learning a rule make its key term invisible?](vernier.md) | [Protocol](VERNIER_TEST.md) · [Lean](Vernier.lean) | [Ledger](vernier_ledger.json) · [Program](vernier.holo) | [Replay](audit_vernier.py) · [Counterexample](vernier_proof.py) |
| [When do eight rounds of feedback require only one measurement code?](carillon.md) | [Protocol](CARILLON_TEST.md) · [Lean](Carillon.lean) | [Ledger](carillon_ledger.json) · [Program](carillon.holo) | [Replay](audit_carillon.py) · [Witnesses](carillon_proof.py) |
| [Why can every individual decision be replaceable when feedback is necessary?](facet.md) | [Protocol](FACET_TEST.md) · [Proof plan](FACET_BOUND.md) | [Ledger](facet_ledger.json) · [Replacements](facet_certificates.json) | [Replay](audit_facet.py) · [Optimality](facet_proof.py) · [Feedback](facet_delay.py) |
| [How can a fixed script get a discovery chain?](suture.md) | [Protocol](SUTURE_TEST.md) · [Bypass](SUTURE_BOUND.md) | [Ledger](suture_ledger.json) · [Optimal trees](suture_optimum.json) | [Replay](audit_suture.py) · [Planner](suture_optimum.py) |
| [What can feedback make possible?](stencil.md) | [Protocol](STENCIL_TEST.md) · [Cycle control](STENCIL_SHORT.md) | [Ledger](stencil_ledger.json) · [Pairs](stencil_pairs.json) | [Replay](audit_stencil.py) · [Depth certificates](stencil_check.py) |
| [Does a later experiment need the earlier discovery?](mortise.md) | [Knockout](MORTISE_TEST.md) · [Spelling](MORTISE_SPANS.md) · [Shared program](MORTISE_SHARED.md) | [Census](mortise.json) · [Bypass](mortise_shared.json) | [Verifier](mortise_check.py) · [Rebuild](mortise_shared.py) |
| [What can a new symbol measure?](linotype.md) | [Gate](LINOTYPE_TEST.md) · [Links](LINOTYPE_LINKS.md) · [Order law](linotype_information.md) | [Corrected paths](linotype_witness.json) · [Alternatives](linotype_links.json) | [Replay](linotype_witness.py) · [Count](linotype_law.py) |
| [When must the question change?](marquetry.md) | [Gate](MARQUETRY_TEST.md) · [Bound](MARQUETRY_BOUND.md) · [Joint proof](TENSION_TEST.md) | [Costs](marquetry_pairs.json) · [Conflicts](tension.json) | [Replay](audit_marquetry.py) · [Omissions](marquetry_omissions.py) · [Check](audit_tension.py) |
| [What survives a fresh start?](filament.md) | [Audit](FILAMENT_TEST.md) · [Reset](FILAMENT_RESET.md) | [Witnesses](filament_receipt.json) · [Exact costs](filament_reset.json) | [Replay](audit_filament.py) · [Lean](Filament.lean) · [Trees](filament_reset.py) |
| [When an answer changes the next measurement](latticework.md) | [Test](LATTICEWORK_TEST.md) | [Pairs](latticework_pairs.json) · [Ledger](latticework_ledger.json) | [Compiler](latticework.py) · [Replay](audit_latticework.py) · [Attribution](latticework_proof.py) |
| [What does a four-bit instrument give up?](damask.md) | [Test](DAMASK_TEST.md) | [Pairs](damask_pairs.json) · [Ledger](damask_ledger.json) | [Compiler](damask.py) · [Replay](audit_damask.py) · [Capacity](damask_capacity.py) |
| [What survives a change of wiring?](salvage.md) | [Protocol](SALVAGE_TEST.md) | [Receipt](salvage_receipt.json) | [Audit](audit_salvage.py) · [Repair](salvage.py) · [Proof](Salvage.lean) |
| [When an address becomes an experiment](jacquard.md) | [Test](JACQUARD_TEST.md) | [Pairs](jacquard_pairs.json) · [Ledger](jacquard_ledger.json) | [Audit](audit_jacquard.py) · [Verifier](verify_jacquard.py) · [Two-step audit](jacquard_proof.py) |
| [A new address can become the next experiment](twill.md) | [Test](TWILL_TEST.md) | [Pairs](twill_pairs.json) · [Ledger](twill_ledger.json) | [Audit](audit_twill.py) · [Verifier](verify_twill.py) · [Depth check](twill_proof.py) |
| [A discovery can guide construction and disappear from the device](assay.md) | [Test](ASSAY_TEST.md) | [Pairs](assay_pairs.json) · [Ledger](assay_ledger.json) | [Audit](audit_assay.py) · [Verifier](verify_assay.py) · [Depth check](assay_proof.py) |
| [When a measurement destroys its successor](alloy.md) | [Test](ALLOY_TEST.md) | [Pairs](alloy_pairs.json) · [Ledger](alloy_ledger.json) | [Audit](audit_alloy.py) · [Verifier](verify_alloy.py) · [Proof](Alloy.lean) |
| [A long history can hide one repeated question](spool.md) | [Test](SPOOL_TEST.md) | [Pairs](spool_pairs.json) · [Ledger](spool_ledger.json) | [Audit](audit_spool.py) · [Verifier](verify_spool.py) · [Proof](Spool.lean) |
| [When equal measurements generate different experiments](unison.md) | [Test](UNISON_TEST.md) | [Pairs](unison_pairs.json) · [Ledger](unison_ledger.json) | [Audit](audit_unison.py) · [Verifier](verify_unison.py) · [Proof](Unison.lean) |
| [Learning to address a child port](willow.md) | [Test](WILLOW_TEST.md) | [Pairs](willow_pairs.json) · [Ledger](willow_ledger.json) | [Audit](audit_willow.py) · [Verifier](verify_willow.py) · [Proof](Willow.lean) |
| [Experiments across anonymous branches](grove.md) | [Test](GROVE_TEST.md) | [Pairs](grove_pairs.json) · [Ledger](grove_ledger.json) | [Audit](audit_grove.py) · [Verifier](verify_grove.py) · [Proof](Grove.lean) |
| [When repetition breaks](pleat.md) | [Test](PLEAT_TEST.md) | [Pairs](pleat_pairs.json) · [Ledger](pleat_ledger.json) | [Audit](audit_pleat.py) · [Verifier](verify_pleat.py) · [Proof](Pleat.lean) |
| [Learning the cost of a measurement](selvedge.md) | [Test](SELVEDGE_TEST.md) | [Pairs](selvedge_pairs.json) · [Ledger](selvedge_ledger.json) | [Audit](audit_selvedge.py) · [Verifier](verify_selvedge.py) · [Proof](Selvedge.lean) |
| [Prediction errors as sensors](wicker.md) | [Test](WICKER_TEST.md) | [Pairs](wicker_pairs.json) · [Ledger](wicker_ledger.json) | [Audit](audit_wicker.py) · [Verifier](verify_wicker.py) |
| [Forced discovery order](interlock.md) | [Test](INTERLOCK_TEST.md) | [Pairs](interlock_pairs.json) · [Ledger](interlock_ledger.json) | [Audit](audit_interlock.py) · [Verifier](verify_interlock.py) |
| [When the answer becomes a sample](reagent.md) | [Test](REAGENT_TEST.md) | [Pairs](reagent_pairs.json) · [Ledger](reagent_ledger.json) | [Audit](audit_reagent.py) · [Verifier](verify_reagent.py) |
| [Dependence between discoveries](bearing.md) | [Test](BEARING_TEST.md) | [Pairs](bearing_pairs.json) · [Ledger](bearing_ledger.json) | [Audit](audit_bearing.py) · [Verifier](verify_bearing.py) |
| [Corrections that replace a test](recourse.md) | [Test](RECOURSE_TEST.md) | [Pairs](recourse_pairs.json) · [Ledger](recourse_ledger.json) | [Audit](audit_recourse.py) · [Verifier](verify_recourse.py) |
| [Repeated questions](aftermath.md) | [Test](AFTERMATH_TEST.md) | [Pairs](aftermath_pairs.json) · [Ledger](aftermath_ledger.json) | [Audit](audit_aftermath.py) · [Verifier](verify_aftermath.py) |
| [Choosing the next observation](active_reads.md) | [Test](ACTIVE_READS_TEST.md) | [Pairs](active_reads_pairs.json) · [Ledger](active_reads_ledger.json) | [Audit](audit_active_reads.py) · [Verifier](verify_active_reads.py) |
| [Consequences hidden by equal counts](relevance.md) | [Test](RELEVANCE_TEST.md) | [Pairs](relevance_pairs.json) · [Ledger](relevance_ledger.json) | [Audit](audit_relevance.py) · [Verifier](verify_relevance.py) |
| [Choosing a backup](repair_team.md) | [Test](REPAIR_TEAM_TEST.md) | [Pairs](repair_pairs.json) · [Ledger](repair_ledger.json) | [Audit](audit_repair_team.py) · [Verifier](verify_repair_team.py) |
| [Diversity before transfer](priority_memory.md) | [Test](PRIORITY_MEMORY_TEST.md) | [Pairs](priority_pairs.json) · [Ledger](priority_ledger.json) | [Audit](audit_priority_memory.py) · [Verifier](verify_priority_memory.py) |
| [Discarded strategies](archive.md) | [Test](ARCHIVE_TEST.md) | [Pairs](archive_pairs.json) · [Ledger](archive_ledger.json) | [Audit](audit_archive.py) · [Verifier](verify_archive.py) |
| [Pruning and failed transfer](search_rule.md) | [Test](SEARCH_RULE_TEST.md) | [Pairs](search_pairs.json) · [Ledger](search_ledger.json) | [Audit](audit_search_rule.py) · [Verifier](verify_search_rule.py) |
| [Learning from a wrong decision](feedback.md) | [Test](FEEDBACK_TEST.md) | [Pairs](feedback_pairs.json) · [Ledger](feedback_ledger.json) | [Audit](audit_feedback.py) · [Verifier](verify_feedback.py) |
| [Adding an instruction](bytecode.md) | [Test](BYTECODE_TEST.md) | [Pairs](bytecode_pairs.json) · [Ledger](bytecode_ledger.json) | [Audit](audit_bytecode.py) · [Verifier](verify_bytecode.py) |

</details>

### Shared references and control

[The delayed reference](delayed_reference.md) returns to the four switches. A one-bit observer can change what it measures first to avoid losing a distinction it cannot yet use.

[Can the observer build the instrument?](invention.md) checks synthesis from anonymous readings and identifies exactly which menus make it possible.

[How much shared experience does a rule need?](shared_reference.md) shows when the receiver can use a decision without identifying the whole frame.

[Agreement on actions without agreement on names](consequences.md) tests copying a policy with no paired events, even when both orientations remain uncertain.

[Two rotations build a local operation](joint_control.md) tests whether independent global motors can construct a reusable selective swap.

[The same constraint predicts an action and guides a repair](wall.md) uses the old fourth-position law to infer unseen outputs and a restored feedback program to exchange them.

[When a capability changes a prediction](revision.md) tests whether a failed repair can trigger revision while preserving the old rule for later reuse.

[Which successful beliefs deserve a challenge?](challenge.md) derives the minimum audit and identifies when a precise alarm is impossible.

### Learning from repairs and feedback

[Persistent Compass moonshot](GROWTH_TEST.md) · [How many walls can one learner cross?](growth.md) tests whether one discovered instrument enables another on an unfamiliar bench.

[Feedback and silent failure](bough.md) separates necessary rounds from new discoveries and derives the price of checking a route when the learned rules may be wrong.

[Learning an endpoint check](afterword.md) follows the 6,144 repairs and shows why three readings can certify an answer that takes linearly many questions to find.

[When feedback saves an experiment](reprise.md) checks whether alternative openings remove the need for feedback and derives an exact phase example.

[Which parts of a map do the readings force?](meridian.md) recovers hidden rings and separates conditional reconstruction from verified decisions.

[Can the learner tell which discoveries it needed?](graft.md) tests material and informational dependence separately and derives the cost of ruling out another route.

[When a prediction becomes an ingredient](kiln.md) follows three successive experiments made possible by generalizing from familiar outcomes.

[When one exception makes every input look essential](chorus.md) removes the two-input assumption, reconstructs exact tables from counts and separates rule growth from sparse changes.

### Which discoveries are necessary?

[Could a technician have supplied every discovery?](canopy.md) replaces every live experiment, checks 96 unchanged learner states and derives the smallest groups needed to expose different test costs.

[Which discoveries can a different experiment replace?](ballast.md) compares equally priced successes and shows why seven necessary rounds can coexist with few indispensable individual readings.

[Can a failed test tell the Compass what it must try next?](keystone.md) finds necessary groups from one-bit replies and checks which discoveries depend on the learned search strategy.

[Can one question serve conflicting goals?](junction.md) measures joint launch and outage experiments and records the failed price test.

[What the Compass cannot learn from individual answers](junction_freedom.md) proves which implications can survive between unresolved cases and gives a sharp threshold counterexample.

[What did the Compass earn, and what did we give it?](cofactor.md) prices a supplied law, reconstructs an unseen device and records the failed learned search.

[When can a local observation become a new experiment?](folio.md) measures transfer across rewired sheets and tests a single learned operator as a basis for the whole library.

[When does feedback change what can be built?](clasp.md) derives the exact price of a repair from a recovered cell and separates fixed measurements from adaptive decisions.

[Knowing what is possible and knowing how to do it](hinge.md) learns when one wiring works across competing explanations and exhibits eight intervals where the same capabilities require different actions.

### Choosing measurements and repairing mistakes

[An error became a sensor](wicker.md) distinguishes two populations that agree on every three-input count. In 22 comparisons a more accurate predictor cost more readings.

[When three discoveries have to happen in order](interlock.md) found two settings of one trio where no experiment can bypass the preceding discovery. Every comparator found the same chain.

[When the answer becomes a sample](reagent.md) traces 14 cases with two successive access gains. Every baseline reached the same 14. Even unlimited calls leave 200 cases unresolved.

[A necessary reference and a hard limit on the third discovery](bearing.md) found 2,640 dependent transfers. Every recipient repeated a program already identified elsewhere. A fixed order reached the adaptive ceiling.

[A rule against wasted questions grew into a replacement test](recourse.md) fixed the 29 wasted rehearsal purchases. The first rule advanced the second discovery by two cases. The knockout recovered it anyway.

[When the Compass paid for answers it already knew](aftermath.md) found 29 uninformative purchases. The induced policy solved 152/162 and its parent solved 153.

[Choosing the next measurement](active_reads.md) recovered 149/162 programs from at most eight target replies each. Fixed design reached 131. Simpler adaptive rules won.

[When identical counts hide different consequences](relevance.md) recovered 25 witnessed failures with learned context tests. They solved 32/32, tied with full response profiles.

[Learning which failures a backup can repair](repair_team.md) selected rule 17 before transfer. It repaired two exposure failures. Greedy picked the same team, and difference tasks saw no gain.

[Preserving different judgments](priority_memory.md) kept 28.70 distinct nominations versus 23.05 for prior coverage. It added no exact solves over correlation. One of 10,660 teams captured every standalone success.

[Preserving prior successes](archive.md) lost two future specialists. The shared archive solved four of 32 tasks and added no new solution over the standalone union.

[Learning a search rule from failures](search_rule.md) improved fresh practice from 8 to 12 solves out of 20. Only the absolute correlation control solved all eight transfer cases.

[Learning a measurement from failed decisions](feedback.md) recovered the hidden exposure score on all byte pairs. It enabled eight exact programs and stalled on overlap.

[Raw byte language expansion](bytecode.md) solved 11 of 12 held-out tasks. The strict gate failed because threshold interpolation was exact on all four extrema tasks.

### Rival worlds and programmable observations

[Prospective rival worlds](rivals.md) settled 65 long questions. Every settlement returned to a familiar state and was ineligible as a parent. Strict depth peaked at two.

[Signed observations as an executable language](coframe.md) predicted 409 unseen interventions and certified ambiguity on 964 abstentions. Recovery kept strict depth at two.

[Inferring the next measurement](pullback.md) gained 123 identities over global counts and preserved 142 shared decisions. Only seven pairs could witness a third edit.

[Learning what to reward](appeal.md) changed later experiments. Some corrections helped, but transfer failed. A verified exchange rule exposes replaceable credit.

[Programmable return measurements](return_lens.md) recovered all 12 observed blind machines. Two chains reached depth two. The learned objective still missed identities.

[Invariants as experiments](reflex.md) joins native Eigen updates, restored .holo programs, FormalGen and learned diagnostic choice. See the [persistent goal](REFLEX_TEST.md).

[Question selection from terminal rewards](strategy_stop.md) records the two completed families and the odd-cycle counterexample that stopped gate 027.

### Learning a measurement protocol

[Five adaptive questions or six fixed](protocol_questions.md) recovers the L2 equality partition from binary replies and checks every fixed five-question set.

[Three measurements closed the gap](protocol_closure.md) tests whether L2 generates its own counterexamples and whether the resulting coverage depends on L2.

[From local readings to a four-station test](protocol_induction.md) reports separate capability and price verdicts after a [stopped acquisition](recursive_stop.md).

[Level 3 protocol language gate](protocol_language.md) tested a learned order-sensitive instruction across three anonymous dispatcher families. The grid margin missed the registered threshold.

### Blind spots and controller memory

[A failed correction becomes the next instrument](weir.md) certifies the dimension of unseen disturbances and gives a family where eight feedback batches are necessary and sufficient.

[What the Compass can prove about its own blind spots](keel.md) shows when a surprise makes later checks cheaper, and which decisions depend on an assumed limit on hidden change.

[A safe next experiment can cost every chance to finish](quay.md) shows when the same successful launch destroys access to a missing measurement.

[Exactly when to touch an unknown system](wake.md) recovers a controller from one uninterrupted trajectory and derives the unique timing of a single calibration pulse.

[The same belief can require two memory states](harbor.md) proves a nine-state controller must preserve a phase difference even after the evidence agrees.

[What five handoffs preserved](estuary.md) separates necessary memory from invention and shows when one remembered bit changes the next experiment.

[When one more source settles every disagreement](atoll.md) derives a sharp limit on competing layouts and finds the recorded zero that the learner ignored.

[When a local mystery already has a global answer](shoal.md) shows how the Compass separated identical echoes and spent almost half its launches on questions the rest of the evidence had settled.

### Experiment cost and safe reuse

[The rule that writes the next sensor](thatch.md) follows three program revisions to a minimum-bit encoder and a two-way conflict the learned rule cannot escape.

[Which trials can settle the comparison?](hedge.md) shows how the Compass learned an optimal batching rule and why five sites can require a conditional explanation of failure.

[When verifying a saving costs the entire saving](tide.md) shows how one early experiment can pay for many later jobs, why the learner missed it, and what its own receipts cannot establish.

[The exact price of curiosity](briar_unique.md) shows why every universally optimal forecast starts with the same reading and prices a deliberate detour.

[When the best experiment leaves the natural trajectory](briar.md) learns a minimum-cost way to challenge a forecast, with a random case where following the process alone needs an extra reading.

[When feedback is unavoidable](cedar.md) infers two reusable experiments, bounds feedback for every exact policy and counts the cost of checking the assumption that each switch occurs once.

[When previous experience changes what can be known](chime.md) recovers four populations that no local experiment could identify and proves why one earlier installation always suffices here.

[What evidence makes a learned rule safe to reuse?](rivet.md) counts the unavoidable checkpoint comparisons and tests whether a new learner can replace the old instruments.

### Prediction errors and competing plans

[When a prediction error creates a new test](glyph.md) traces a hidden decoder state missed even after a perfect traffic replay and records the cost loss to direct bisection.

[When is feedback worth paying for?](panel.md) proves two changes of reading order suffice where one loses, and prices learning before the next assignment.

[Can a failed prediction teach a later controller?](fork.md) identifies a four-reading transfer and shows how a benchmark can manufacture an arbitrary chain of necessary discoveries.

[When does learning hide a mistake?](slope.md) shows how the Compass earns a wider experiment and why questions about uncertain answers alone can never falsify its theory here.

[What should two rival plans measure?](duel.md) turns a disagreement into a sensor experiment and tests which decisions the resulting evidence forces.

[How much does a failed plan rule out?](peel.md) finds 35 forced choices and checks how many the Compass could justify from its own rejection rules.

[When is a repair unnecessary?](shuttle.md) shows how changing the order of observations eliminates a provably shortest local repair.

[From a learned equation to a challenge](transport.md) tests a three-link chain and shows when a final probe can certify a predictor without adding a class.

[Learning from a paid reference](access.md) shows why an unnecessary purchase can teach a reusable experiment and why no online rule always buys the minimum.

[Generating experiments from roles](roles.md) tests a learned rule across new stock vocabularies and gives a lower bound for finding a hidden exit.

## Which experiment would change the answer?

The previous account brought together three failures that call for different repairs.

1. **The sensor erased a sign.** Starting from 6 or 35, apply the same prime toggles. Every unsigned log-energy difference agrees. One signed edge separates those worlds. [Divisor experiment](../studies/geometry/divisor_tesseract/README.md)
2. **The decision rule erased a distance.** The first three zero gaps for Maass candidates 1555 and 1590 were .017001, .016653 and .029802. A .03 tolerance admitted both even with exact readings. Keeping the distances and requiring reciprocal nearest neighbors repaired the known panel. The [original score](../automorphic_instruments/spectral_150_160/README.md) and [fresh transfer](../automorphic_instruments/spectral_160_170/README.md) answer different questions.
3. **The record erased a relationship.** Two recorders retained accurate lists but lost the pairing. In the mixed Picard test, probe 6 left two actual ties. A replay using the position of the lowest x reading settled those ties, assuming the recorder had kept it. Charge the cost of keeping that position before comparing policies. [Study 241](../automorphic_instruments/one_digit/BUY241.md)

A fourth possibility is that the **check itself cannot see the error**. The original numerical reference stopped at term 45. Varying the explicitly added weight at 47 shifted the tested zeros by at most about 4 × 10⁻³¹. A successful zero prediction there supplies very little evidence for the weight. [Sensitivity calculation](../automorphic_instruments/node_guard/visibility.json) · [Bound and scope](../automorphic_instruments/node_guard/THEORY.md)

## Questions carried forward

| Earlier question | What the follow-up established |
|---|---|
| Can the observer discover the calibration groups? | [Hidden groups](../studies/geometry/hidden_groups/README.md) adds a paid common fluctuation. Under this law a difference can exclude a shared channel. Matching finite records can be accidental. |
| Will the instrument know when to ask again? | [Study 240](../automorphic_instruments/one_digit/HORIZON240.md) supplied a retrospective rule. [241](../automorphic_instruments/one_digit/BUY241.md) predicted all four additional requests. The forecast that all ambiguity would disappear failed. |
| Can a cue safely eliminate work? | [Spatial samples](../automorphic_instruments/one_digit/SPATIAL242.md) helped order checks. The [window argument](../automorphic_instruments/one_digit/WINDOW242.md) justified skipping comparisons among measured waves. Neither result licenses discarding an unmeasured spectral region. |
| Does the prime-gas bound survive modular constraints? | The [lower witness](../automorphic_instruments/one_digit/BRACKETS224.md) permits independently varied Euler factors. A corresponding pair of admissible Maass states would need a separate construction. |

## Using the record

These are routes into existing studies. The underlying reports own the numbers, including misses and revised interpretations. Use their protocols for replay. A proof about an interval model, a numerical test on a fixed panel and a physical claim about a singularity have different scopes. The [automorphic overview](../automorphic_instruments/README.md) explains the supplied model.

Draft lines refer to **The Geometry of Knowability** in Shizzle, `AGI/AGS/CAT_CAS/Core/Canon/The Geometry of Knowability.md`, vault commit `f5dfaf9b332f612a3c8fd571c5f0205cf27e03f7`. The five guides cover the full body, lines 13–659, grouped by question. The six rows of the opening results table share the citations on line 38. The last comparison returns to the observer guide.

At the December 15, 2026 review, 304 local citations resolved to 301 distinct tracked files at AGS commit `bba433205040c771086271ccf19602fa73bd530b`. They comprise 144 Markdown documents, 84 JSON records, 42 figures, 26 Lean files and five Python files. The guides retain the external references and add links for passages that relied on surrounding text. The review checked files and attribution without rerunning experiments.

**For future results**, write the detailed report beside the experiment. Link it here when it changes the answer to one of these questions. Keep the vault Canon conceptual.
