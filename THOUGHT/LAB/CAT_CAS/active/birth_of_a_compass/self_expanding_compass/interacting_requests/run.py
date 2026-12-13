"""Replay the probes, synthesis, extrapolation and certificate in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PINS = {
    "pilot.json":"e86db13fc9f184cb7d7355859cb449975421ece84f42850786325ed868584745",
    "rule.json":"8c711743e3c5db3152f194a1c966c46b8a4663bf5c2ab94aaa90d236d1b19396",
    "prediction.json":"b35bbe6be6f5e56f6fa69d2031167dd452cef8850f8e73772672cb1c897e3b2d",
    "proof.json":"8cbe3eef26eb6131cab8a932eecc3ec60dc4c379a9f8cfc62df2745f38550610",
}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Altered evidence "+name)
    for step in ("pilot_effects.py","infer_rule.py","test_rule.py","interaction_proof.py"):
        subprocess.run([sys.executable,"-B","-s","-u",step,"check"],cwd=ROOT,check=True)
