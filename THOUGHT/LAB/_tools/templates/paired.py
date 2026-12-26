"""Synthetic fixture. Replace the plan, pin and both measured arms before use."""
from _lib.experiments import inputs
from _lib.experiments.paired import build
from .measurement import readings

PLAN = {"example_plan.json": "318583b8d01a4ad53fd5510aa21007b5e790a0692cfc00304b9190a8f169e32d"}


def compare(root):
    plan = inputs(root, PLAN)["example_plan.json"]
    coast, coast_base, hills, hills_base = readings(root)
    def row(candidate, baseline):
        return dict(candidate=dict(value=candidate, costs={"units": 4}),
                    baseline=dict(value=baseline, costs={"units": 2}),
                    signal=1, noise=0, valid=True, uncertainty=0)
    evidence, reasons = build(plan, plan_sha256=PLAN["example_plan.json"], trials=["example-1"],
                              observations=[("coast", row(coast, coast_base)),
                                            ("hills", row(hills, hills_base))])
    # Save the same evidence on a stop. The gate replays all reasons independently.
    return evidence
