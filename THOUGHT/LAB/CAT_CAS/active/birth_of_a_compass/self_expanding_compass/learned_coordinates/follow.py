"""Run both frozen relative edits against the original and matched search controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B follow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
import subprocess
import sys

from labio import ROOT, HERE, check, decode, digest, keep, pin, verified, verify_parent
from devices import device, schedule
from editor import transform
from geometry import export_memory
from ledger import ident, pack
from newblind import ARMS
from trial import FIT, SOURCES, certificate, commission, summarize

TRAINED = "79bb66d0a3b5fff669e321ba5943721c752c5b802d612a553642910dca902d20"
DEPS = SOURCES+("newblind.py", "relative.py", "relative_fit.json", "relative.holo",
                "decorrelated.holo", "RELATIVE.md", "follow.py")


def fresh_cases():
    return [dict(c, seed=c["seed"]+1000000, stream=c["stream"]+1000) for c in schedule()]


def proposals(episodes, streams):
    core = verify_parent()
    original = verified("fit.json", FIT)
    fits = verified("relative_fit.json", TRAINED)
    check(core == fits["engine"] == original["engine"], "Changed Eigen Buddy")
    obs = export_memory(episodes)
    payload = dict(survey=obs.decode(), pin=digest(obs), streams=streams,
                   reader=(HERE/"student.holo").read_text(), absolute=(ROOT/"editor.holo").read_text(),
                   main=(ROOT/"decorrelated.holo").read_text(), relative=(ROOT/"relative.holo").read_text())
    proc = subprocess.run([sys.executable, "-B", "-s", str(ROOT/"newblind.py")],
                          input=pack(payload), capture_output=True, timeout=360, cwd=ROOT)
    check(proc.returncode == 0, proc.stderr.decode()[-1200:])
    data = decode(proc.stdout)
    tables = data["tables"]
    check(data["reader"] == fits["reader"] == original["reader"] and
          tables["learned"] == fits["decorrelated"]["table"] and
          tables["relative"] == fits["relative"]["table"] and
          tables["absolute"] == original["evaluations"][original["winner"]]["table"],
          "Wrong materialized policy")
    for ep, arms in zip(episodes, data["plans"], strict=True):
        check(set(arms) == set(ARMS), "Missing control")
        for m, info in arms.items():
            if m != "full":
                back = transform(ep["survey"], info["trace"])
                check(ident(back["response"]) == info["frame"], "Changed frame")
            check(len(info["queue"]) <= 8, "Too many trials")
        check([len(a) for a in arms["conjugate"]["trace"]] ==
              [len(a) for a in arms["learned"]["trace"]], "Unmatched sequence")
    return dict(**data, survey=digest(obs))


def run(write):
    sources = pin(*DEPS)
    checked = certificate()
    cases = fresh_cases()
    panels = [device(c) for c in cases]
    initial = [dict(survey=d.survey(), trials=[]) for d in panels]
    data = proposals(initial, [c["stream"] for c in cases])
    record = dict(**data, cases=cases, hashes=sources, change_proof=checked)
    key = keep("follow_proposals.json", record, write)
    print("Relative queues fixed", key, flush=True)
    packets, receipts = commission(panels, initial, data["plans"], ARMS)
    bank = keep("follow_carry.holo", packets["learned"], write)
    evidence = dict(**receipts, hashes={"follow_proposals.json": key, "follow_carry.holo": bank})
    commitment = keep("follow_certificates.json", evidence, write)
    print("Relative banks fixed", commitment, flush=True)
    result = summarize(cases, data, receipts, packets, ARMS)
    check(pin(*DEPS) == sources, "Changed study")
    result["hashes"] = {"follow_certificates.json": commitment}
    print("Relative scores", keep("follow_scores.json", result, write), flush=True)
    for kind, group in result["groups"].items():
        print(kind, {k: v["outcome"]["split"] for k, v in group["open"]["arms"].items()})
    print("Useful", result["useful"], "Selective", result["selective"], flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    if sys.argv[1] == "check":
        subprocess.run([sys.executable, "-B", "relative.py", "check"], cwd=ROOT, check=True)
    run(sys.argv[1] == "record")
    if sys.argv[1] == "check":
        subprocess.run([sys.executable, "-B", "-m", "unittest", "test_relative"], cwd=ROOT, check=True)
