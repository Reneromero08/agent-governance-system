"""Verify the conditional Lean statements, exact diagnostic decisions and two peer controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples
"""
from pathlib import Path
import subprocess
import sys

from archive import HERE,check,digest,save
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

LAW = "30feacb7e065268122ea14fd9d6366fb11dc3106517933fd6f9b7140feb726fd"
PINS = {"walls.json":"6adf1a5d885edd78edf723df8033d2f0540192a8796c2cc6880a969423a4148c",
        "decisions.holo":"670936525db5666eb7bbcc0aa0228e7b89e4b4b9a054a6f36213f422d0135de5"}


def certify(mode):
    for name,pin in PINS.items():
        check(digest((HERE/name).read_bytes())==pin,"Changed artifact")
    path = HERE/"Decision.lean"
    text = path.read_text()
    frozen,lock = extract_locked_skeleton(text)
    check(frozen.count("PROOF_SLOT:")==3 and verify_repair_preserves_lock(frozen,text)[0] and
          digest(text.encode())==LAW,"Altered theorem")
    result = proof(path,["Decision.constant","Decision.discarded","Decision.inaccessible"])
    check(result["status"]=="lean_kernel_verified" and result["sha256"]==LAW,"Kernel rejected")
    save("verification.json",mode,dict(inputs=PINS,theorems=result,lock=lock,
                                      verifier=digest(Path(__file__).read_bytes())))


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["seal"]),"Use python -B run.py check")
    if sys.argv[1:]==["check"]:
        for f in ("check_diagnosis.py","replay_walls.py"):
            subprocess.run([sys.executable,"-B","-s","-u",f,"check"],cwd=HERE,check=True)
    certify("record" if sys.argv[1:]==["seal"] else "check")
