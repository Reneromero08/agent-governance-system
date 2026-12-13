"""Replay the three frozen coordinate studies under the current FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B recheck_formalgen.py all
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preserve reversible measurements across verifier updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software verification of the recorded finite experiments

The original check commands require the original auditor's exact bytes.
Here the decisions are fixed. Check the current Lean proofs, tape, .holo
banks and every score against those runs without reissuing any evidence.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

from labio import ROOT, check, digest, keep, pin, verified, verify_parent
from ledger import LAB, filehash, ident
from formalgen import lean_certifier
import follow
import switch
import trial
import verifier

# Archived study and auditor at d4736cb8. The live auditor is identified separately.
ARCHIVE = "e8ed2a62033d168193760ba9369477ad41e90b0026c65c4f4345a10d0785a061"
AUDITOR = "9eee0b56b14860caeaa905098429b0f735390a7d7ca8f5bb7cb017423651a369"
STUDIES = {
    "study": ("", "carry.holo", trial.schedule, trial.device, trial.METHODS),
    "follow": ("follow_", "follow_carry.holo", follow.fresh_cases, follow.device, follow.ARMS),
    "switch": ("switch_", "switched.holo", switch.subjects, switch.apparatus, ("learned", "other")),
}


def archive():
    manifest = ROOT / "SHA256SUMS"
    check(filehash(manifest) == ARCHIVE, "Unexpected study manifest")
    files = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ")
        files[name] = expected
        check(filehash(ROOT / name) == expected, "Archive mismatch for " + name)
    verify_parent()
    source = LAB / "FORMALGEN/formalgen/lean_certifier.py"
    check(Path(lean_certifier.__file__).resolve() == source.resolve() and
          trial.certify_lean_source is verifier.certify_lean_source is lean_certifier.certify_lean_source and
          filehash(source) == verifier.AUDITOR, "Unexpected FormalGen verifier")
    return files


def compare(old, live, full):
    """Check both commitments to the entire gate, including all control arms."""
    a, b = old["proof"], live["proof"]
    check(a["auditor"] == AUDITOR and b["auditor"] == full["auditor"] == verifier.AUDITOR,
          "Unexpected auditor identity")
    check(b["digest"] == ident(full), "Current gate digest mismatch")
    # Only the historical commitment uses the historical identity. No artifact
    # or live receipt is changed, and each control claim contributes to the hash.
    check(a["digest"] == ident(dict(full, auditor=AUDITOR)), "Historical gate digest mismatch")
    check(full["batches"] and all(row["kernel"] == "lean_kernel_verified"
                                  for row in full["batches"]), "Live Lean required")
    expected = dict(a, auditor=b["auditor"], digest=b["digest"])
    check(ident(dict(old, proof=expected)) == ident(live), "Evidence changed beyond auditor identity")


def run(name):
    files = archive()
    prefix, bank, schedule, apparatus, methods = STUDIES[name]
    plans, certs, scores = (prefix + suffix + ".json" for suffix in ("proposals", "certificates", "scores"))
    proposal = verified(plans, files[plans])
    old = verified(certs, files[certs])
    check(old["hashes"] == {k: files[k] for k in (plans, bank)}, "Wrong evidence links")
    check(proposal["proof" if name == "switch" else "change_proof"] == trial.certificate(),
          "Coordinate proof changed")
    cases = schedule()
    check(proposal["cases"] == cases, "Wrong cases")
    panels = [apparatus(c) for c in cases]
    initial = [dict(survey=d.survey(), trials=[]) for d in panels]
    check(digest(trial.export_memory(initial)) == proposal["survey"], "Changed survey")

    # Supply the real gate via the constructor so its full receipt remains
    # available after commission returns. No verifier or gate methods change.
    gate = trial.Gate()
    with patch.object(trial, "Gate", lambda: gate):
        packets, live = trial.commission(panels, initial, proposal["plans"], methods)
    keep(bank, packets["learned"], False)
    live["hashes"] = pin(plans, bank)
    compare(old, live, gate.receipt())
    if name == "switch":
        result = switch.score(cases, proposal, live, packets)
    else:
        result = trial.summarize(cases, proposal, live, packets, methods)
    # Compare the score payload with its original, already checked evidence link.
    result["hashes"] = {certs: files[certs]}
    key = keep(scores, result, False)
    check(key == files[scores], "Archived score mismatch")
    archive()
    print(name, "verified", live["proof"]["all_installed"], "installations and",
          live["terminal"], "terminal claims. Score file", key, flush=True)
    print("Original gate", old["proof"]["digest"], "current gate", live["proof"]["digest"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*STUDIES, "all"), nargs="?", default="switch")
    selection = parser.parse_args().study
    print("Original auditor", AUDITOR, "current auditor", verifier.AUDITOR, flush=True)
    for which in (("switch", "study", "follow") if selection == "all" else (selection,)):
        run(which)
