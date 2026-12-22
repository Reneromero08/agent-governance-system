# Parallax · which experiments become safe only after a discovery?

FRAME: readout
OFF-FRAME: power-only calibration of a terminal weight edit on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_parallax.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, make an experiment admissible by eliminating a physically realizable alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated exposure limit on random models with an exact service archive

Research-Gate: diagnostic preregistration for compass-counterfactual/074.

[Sienna](sienna.md) could recover the calibration from old readings alone. [Etch](etch.md) prescribed a recurrence. Here we require a new instrument to distinguish actual model copies, let every new response change the space of safe probes, and measure the depth afterwards. No stage or target chain is supplied. Baseline parity still loses the competitive gate.

## Fixed access

Use the existing Etch Endpoint and pinned source, two layers, two heads. Eight seeds per architecture from the plan base plus 0 through 7, widths eight for the first four and ten for the rest. One Gaussian input (1,7,d) with default_rng(seed+10000). No shared training or test labels. The response to a terminal complex edit w is the change of the final first complex channel. Measure its squared magnitude only. Temporary writes are restored. The known linearity of this terminal response and the ability to compose complex commands are supplied.

Common exact service history before the deployment restriction consists of powers P of each standard edit and each nonpivot edit minus the largest-power pivot, ties first. Cost 2d′−1 where d′ is edit width. Recompile [Opal](opal.md) from the legacy traces. Its fitted two-variable displacement law gives two intersecting equations per nonpivot edit using multiplier zero and minus one. Subtract to find one linear equation and solve the remaining quadratic over reals. Keep both solutions for each coordinate and use every Cartesian combination. The pivot provides the common unit of phase. Compare to independent arithmetic reconstruction using the law of cosines. No hand-coded list of correct orientations enters the controller.

Normalize power by the sum of singleton powers. A deployment experiment w has norm at most one and normalized power at most 1/4 on **every** surviving response row. It returns only floor(32 times normalized power), clipped to 0 through 7. A final unit write, evaluated after sealing and outside the diagnostic exposure limit, must achieve normalized power at least 1−1e−9. The learner stops at a single row and issues its normalized conjugate, or fails after fourteen reads or no separating candidate. This artificial power budget makes admissibility conditional on the state of knowledge. Raw actuation is unchanged.

## One recurrent design rule

At each step propose complex unit directions. Scale each to the largest safe length with a factor 1−1e−6 on the binding power limit. Discard proposals within 1e−8 in scaled bin units of an interior boundary for any surviving model. Rank by fewest ordered pairs remaining together across bins (including self), then lowest worst bin count, then generation order. Require at least two bins. Use a fresh default_rng(seed+100000+step) with zero-based step.

The first 64 directions are 32 isotropic complex Gaussians, 16 conjugated survivor rows sampled with replacement and 16 differences of two such independent samples, substituting a row for a zero difference. Keep the best eight valid directions so far (all if fewer). Three times draw 64 children by adding a random complex multiple of the difference of two elite directions to a random elite direction and adding complex Gaussian jitter. Sample parents uniformly with replacement. Use standard Gaussian real and imaginary parts, difference multiplier scaled by 1/2 and jitter by 0.2, 0.06 and 0.02 respectively divided by square root of width. Normalize each child. Fall back to a fresh batch if no elite. Draw no more than 256 directions per step. Preserve exhaustive safety and grouping over the surviving possibilities.

Alternatives have identical exposure and measurement costs. Fresh design draws four independent batches of the initial kind. Frozen design repeats the learner with all initial rows used to limit exposure even after evidence arrives. Analytic design selects the most balanced unresolved coordinate split and uses the normalized combination of pivot and imaginary coordinate direction that puts their midpoint on the first bin boundary (equal coefficient magnitudes before scaling). Use other bins or unequal magnitudes if needed within budget. If the split cannot be made, fail closed. Resolve ties by coordinate order. Give this arm analytic coordinates. Each calibrated observer can always fall back to this analytic single split if no generated direction separates, counting it inside the 256 by reserving one final slot (63 last children or fresh directions). Frozen design must obey frozen safety on fallback too. No direct exposure to the grader.

## Witnesses and replay

Retain all commands, bins, planner seed, branch counts and final decisions. Seal before inspecting hidden complex responses or final scores. Replay all decisions cold. Every retained set must agree with the analytic recompile on the same reads. Check every service power, safety, bin and truth against native execution. A failure or discrepancy cannot earn credit.

For each live probe j delete one earlier bin i at a time. Keep every other earlier command, answer, the safety of all earlier executions and all service readings. Treat commands as interventions, never recover a missing answer from the controller's own choice of command. Link i to j only if a surviving alternative has power greater than 1/4 + 1e−7 on j. Link i to the final task if the alternative agrees on all other measured bins, satisfies all measured caps and has absolute normalized inner product with the actual response less than 1−1e−7. The best common power is at most half of one plus this overlap. Require the deleted bin to differ. Choose the first witness by row order. Depth counts probes on a longest linked path ending at the task. This is a counterfactual deletion of evidence at fixed actions, not a proof against different policies.

Realize each credited witness by rephasing the final value rows and compensating the corresponding merge weights on the actual core. Repeat over heads sharing a Born coordinate. Check original output, service powers and response row up to global phase within 1e−8 normalized error, and verify all required earlier bins, the deleted bin and the hazard or final discrepancy. Roll back. Count deployment probes separately from audit calls. Test cold recompilation and report how much is supplied. No claim of a new law if direct arithmetic suffices.

One acquisition, one deterministic full replay, 900 process CPU seconds for acquisition, no tuning. Log all family results, service and coarse calls, direction counts, audits, time and memory. The primary score prices scarce physical readings, with computational costs reported separately. The maximum is 112 credits per family before the information bound. With up to eight bins per read, three reads can in principle distinguish 512 possible orientations on the worst path. No assertion of attainability. Guard all commands on isolated copies and retain the original weights.
