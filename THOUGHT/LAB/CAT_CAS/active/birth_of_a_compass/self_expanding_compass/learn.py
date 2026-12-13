"""Freeze the learned program generator separately from the devices that challenge it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
import sys
import torch

from ledger import HERE, check, decode, digest, filehash, ident, pins, retain
from geometry import SCHEMA_HASH, export_policy, import_policy, inspect_trust
from panel import training_observations
from pointer import SOURCE, fit, scores


def run(write=False):
    observations, receipts = training_observations()
    model, summary = fit(observations)
    raw = export_policy(model.export())
    recovered = import_policy(raw, digest(raw))
    check(scores(model) == scores(recovered), "Proposal changed during handoff")
    check(len(set(scores(model, True))) == 1, "Magnitude leaked phase")
    trust = inspect_trust((HERE.parent/"autonomous_trust/trust.holo").read_bytes())
    data = dict(engine=SOURCE, torch=str(torch.__version__), schema=SCHEMA_HASH,
                survey_slots=24, training=summary, transfer=trust,
                calibration_and_trials={k: sum(t[k] for t in receipts)
                                        for k in ("shots", "pulses", "changed")},
                receipts=ident(receipts), parameters=sum(t.numel() for t in model.parameters()),
                table=scores(model), erased=scores(model, True), bytes=len(raw))
    retain("pointer.holo", raw, write)
    data["hashes"] = pins("pointer.holo", "PROTOCOL.md", "geometry.py", "pointer.py",
                          "panel.py", "ledger.py", "learn.py", "../autonomous_trust/trust.holo")
    key = retain("training.json", data, write)
    print("Training", key, data["training"], data["calibration_and_trials"], flush=True)
    return key


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
