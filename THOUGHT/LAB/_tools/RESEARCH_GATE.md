# When is another round worth running?

A local metric can improve while the best simple solution still wins. Before
spending another round, answer **what would change for the user if the
optimized component became free?** If the best possible saving cannot cross
the minimum useful effect, record that bound and stop. Look for a different
mechanism. Give the comparator the same preprocessing, information and budget.
Count setup, conversions, verification, clean space, and any work pushed outside
the timing interval.

## Before compute

1. Read the board and run `python -B -m _tools.research_gate --status` from
   the Lab root. Reuse the experiment's lane even if its code moves. Review
   earlier stops and nearby alternatives. A renamed implementation is the
   same mechanism. For theory, state a decisive counterexample or transfer
   test. Maintenance and pure theory need no empirical score.
2. If the premise is unclear, allow one bounded diagnostic pilot. State the
   cap and falsifier first. Try removing the claimed mechanism, shuffling
   pairings or replacing the method with the simplest direct computation.
   Stop if the answer survives removal or a sham reproduces the effect.
   No repeated pilots, tuning or promotion on those data.
3. For empirical optimization, freeze `_research/gates/LANE/001.plan.json`
   in a separate Lab payload commit before observing outcomes. Every new plan
   must declare an `"external_anchor"` naming the immutable external
   mathematical singularity, frozen cross-lane artifact, or hardware/QEMU
   constraint that pushes back against the solver — never run an open-ended
   self-invented benchmark loop where the same agent authors and grades its
   own synthetic games. Use the smallest useful independent strata, protecting
   every required case, scale and regime. Use held-out identifiers or manifest
   hashes, never secret answers. Plan for variance, repetition, pairing and
   measurement uncertainty in the protocol. Validate the draft with `--status`.
   Run `python -B -m _tools.research_gate --before LANE/001` before starting or
   resuming. Keep a running trial ledger. Resumption never resets the budget.
4. At the cap, close the plan even on failure. Stop early for invalid controls,
   dominance or futility. Malformed or missing measurements cannot qualify.
   Preserve a failed run with a stop record if it cannot be scored.
5. **Consecutive-stop circuit breaker (`ADR-050`):** Once a lane hits 5
   consecutive `STOP_LOCAL_TUNING` stops without an `ELIGIBLE_FOR_REVIEW`
   outcome, the gate blocks any new plan automatically. Retire the lane or
   reopen only with explicit owner approval (`"owner_reopen"`) anchored to a
   new external singularity. Historical plans already committed in Git remain
   grandfathered.

## Worked example

These fictional weather measurements illustrate the file formats. Replace
the example names, controls, costs and thresholds with the actual protocol.
The scope is a stable, Lab-relative experiment directory. The lane is a
lowercase slug. Store the following as `_research/gates/forecast/001.plan.json`.

```json
{
  "scope": "weather/forecast",
  "external_anchor": "Independent NOAA coastal and highland weather station logs",
  "objective": "Reduce held-out forecast error on both stations",
  "metric": "mean absolute error in degrees over matched dates",
  "direction": "min",
  "mechanism": "temporal filtering",
  "baseline": "seasonal mean",
  "baseline_reason": "best of persistence and seasonal mean on training dates",
  "prediction": "recent history reduces error by at least one degree",
  "falsifier": "reversing history has negligible impact on predictions",
  "intervention": "mean absolute change in degrees after reversing history",
  "negative_control": "same statistic after shuffling irrelevant station IDs",
  "uncertainty_method": "half-width of a 95% paired interval over withheld weeks",
  "min_effect": 1,
  "min_signal": 0.5,
  "max_noise": 0.1,
  "caps": {"seconds": 20, "extra sensors": 0},
  "trial_limit": 4,
  "holdouts": ["coast", "hills"]
}
```

Collect one paired row per registered holdout in `weather/forecast/pairs.json`.
Use identical cases and units for both arms. Set `valid` only if both
passed the same correctness and task constraints. Use the SHA-256 of the
exact plan bytes from Git. Store underlying observations and the replay
driver with the study. Include all attempted variants in `trials`.

For new studies use [paired.build](../_lib/experiments/paired.py) after
preflight. Pass the exact plan bytes, the independently pinned `plan_sha256`,
all `trials` and `observations` as ordered (holdout, row) pairs in plan order.
Keep the returned evidence even if the second return value lists stop reasons.
The study computes its preregistered uncertainty and controls. The helper
does no fitting, writing or authorization. Inspect `comparisons` with
`ags-graph audit decisions --against LANE --json` after indexing.

```json
{
  "plan_sha256": "REPLACE_WITH_PLAN_DIGEST",
  "trials": ["fit-A", "fit-B", "fit-C", "fit-D"],
  "rows": {
    "coast": {
      "candidate": {"value": 2, "costs": {"seconds": 19, "extra sensors": 0}},
      "baseline": {"value": 3.5, "costs": {"seconds": 1, "extra sensors": 0}},
      "signal": 0.6, "noise": 0.05, "valid": true, "uncertainty": 0.3
    },
    "hills": {
      "candidate": {"value": 1, "costs": {"seconds": 17, "extra sensors": 0}},
      "baseline": {"value": 3, "costs": {"seconds": 1, "extra sensors": 0}},
      "signal": 0.7, "noise": 0.03, "valid": true, "uncertainty": 0.2
    }
  }
}
```

Add `_research/gates/forecast/001.result.json` alongside the evidence in the
next commit. Compute hashes with `sha256sum`. Keep evidence paths immutable.

```json
{
  "evidence": "weather/forecast/pairs.json",
  "sha256": "REPLACE_WITH_PAIRS_DIGEST",
  "replay": "python -B weather/forecast/replay.py",
  "limits": "Two stations and one season"
}
```

Run `--status` locally and `--staged` against the proposed commit. For
`min`, subtract candidate from baseline. For `max`, subtract baseline from
candidate. Subtract the preregistered uncertainty margin from that gain
(use zero only for an exact measurement). Every row must meet the absolute minimum effect, pass validity,
meet the signal floor and noise ceiling, and fit every cap on both arms.
One failure yields `STOP_LOCAL_TUNING`. Passing yields
`ELIGIBLE_FOR_REVIEW`. Independently replay the raw observations and check
the comparator, sample selection, intervention, uncertainty and tradeoffs
before drawing conclusions. There is no automatic scientific endorsement.

## Stop, pivot or report

- If the study cannot finish, add `001.stop.json` instead of a result with
  exactly `{"reason":"...","evidence":"..."}` describing the failure and
  its replay. An older study without a plan can register an initial historical
  stop like [B5](../_research/gates/b5-recursive/001.stop.json). It cannot earn
  an empirical claim retroactively.
- Records are append-only. A successor uses `002.plan.json`, the same scope,
  fresh holdouts, `"replaces": "forecast/001"` and a `"change"` explaining
  the new hypothesis. After a stop, change the mechanism and prediction.
  A faster inner loop alone does not change the hypothesis.
- For a progress claim add a standalone `Research-Gate: forecast/001` line
  to a report in scope. Include it on any board card making the claim and
  link the exact `_research/gates/forecast/001.result.json`. JSON uses a
  top-level `"research_gate": "forecast/001"`. Only the current eligible
  result can support a fresh claim.
- For a descriptive comparison, quote, negative finding or pilot, use a
  reasoned declaration such as `Research-Gate: diagnostic local timing only`.
  It carries no promotion or continuation authority. Plain maintenance and
  noncomparative findings require no declaration.

## Coverage

The shared Lab pre-commit path checks the candidate index, including pure
board submissions. It checks all registered records and explicit bindings
in changed reports. Common comparison phrases in new text prompt classification.
Source code is checked for explicit declarations only. Binary content is
outside the prose check. The check cannot
understand arbitrary language, detect every renamed idea, authenticate
self-reported measurements or prevent a standalone program from starting.
The four clients' preflight rule covers those decisions. Reviewers should
challenge the simplest alternative first.

The gate reads registry and staged evidence blobs in batches by full Git ID.
It checks regular modes, stage, object framing and content, then rechecks the
listings and HEAD. Retry a changed view. No previous verdict is cached.
Draft checks still read local files and staged claims still use Git blobs.

Run `python -B -m pytest -p no:cacheprovider -q _tools/test_research_gate.py _tools/test_gate_inputs.py`
for the gate regressions.
