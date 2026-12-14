"""Rebuild the instruction in one process, then replay the frozen tests in another.

FRAME: calibration
CONSTRUCTION INPUTS: committed protocol and historical receipts
VERIFICATION INPUTS: independent graders, withheld families, operation tables, Lean and all packet bytes
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def check():
    subprocess.run([sys.executable, "-B", "-u", "discover38.py", "check"], cwd=ROOT, check=True)
    from test38 import cold, score
    import unfamiliar
    import proof38
    import reuse38
    import rewire
    import repair_eval
    from inherit38 import reopen
    from sensor import require

    score("check")
    pair = cold()
    unfamiliar.score("check", pair[1])
    proof38.certify(pair[1], "check")
    reuse38.score("check", pair)
    rewire.train("check", pair)
    repair_eval.score("check", pair)
    panels = reopen("panels38.holo","b1a5fedc294e9bf6c3da82cda150323fdc4719985fe4a1dc040055cdf17dd823")
    report = panels["trial"]["results"]["all"]["diagnosis"]
    require(report["false_pos"]==report["false_neg"]==report["altered_errors"]==0, "transfer")
    tests = reopen("pairs38.holo","2796a10b2f9178d8ff93d73f6b283cdbcf927805931022ca247b9da6a7631eef")
    require(all(r["expected"]==r["got"] for fam in tests["trial"]["products"].values()
                for r in fam["records"]), "paired controls")
    require(all(v["expected"]==v["got"] for t in tests["trial"]["clocks"] for v in t["pair"]),
            "clock extrapolation")
    rewired = reopen("transfer38.holo","d1af7e2d5ef1b42e0cd617af4d03b2f21d21f4903c8844b46e9d153f8a72f980")
    for result in rewired["results"].values():
        require(result["products"]["errors"]==0 and
                all(p["stats"]["errors"]==0 for p in result["panels"].values()), "repair")
    print("Reader 38 replay OK",flush=True)


if __name__=="__main__":
    if sys.argv[1:]!=["check"] or sys.flags.optimize:
        raise SystemExit("Use python -B run.py check")
    check()
