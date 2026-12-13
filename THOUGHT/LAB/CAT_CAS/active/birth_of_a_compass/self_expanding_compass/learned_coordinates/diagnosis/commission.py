"""Commission the three locked arms on fresh replicas with the live verification gate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from shared import archive, check, hashes, mode, read, retain
from panels import prepare, public
from propose import ARMS, FORECAST, validate
import trial
import verifier

PROPOSALS = "aedfbf46358e018a5d2312185e5f64081c53a303ffc2389a37c8401f33d9840d"
BANKS = {arm: arm+".holo" for arm in ARMS}


def run(write):
    archive()
    inputs = hashes("commission.py", "proposals.json", "../trial.py", "../../verifier.py",
                    "../../loop.py", "../../geometry.py")
    forecasts = read("forecasts.json", FORECAST)
    frozen = read("proposals.json", PROPOSALS)
    cases, devices, initial = prepare()
    check(cases == forecasts["cases"], "Different cases")
    validate(forecasts, public(cases, initial), frozen["plans"])
    check(frozen["proof"] == trial.certificate(), "Coordinate proof changed")
    packets, receipt = trial.commission(devices, initial, frozen["plans"], ARMS)
    proof = receipt["proof"]
    check(proof["auditor"] == verifier.AUDITOR and proof["batches"] and
          all(b["status"] == "lean_kernel_verified" for b in proof["batches"]),
          "Live verification required")
    check(proof["all_installed"]+receipt["terminal"] ==
          sum(b["claims"] for b in proof["batches"]), "Unaccounted claims")
    for arm in ARMS:
        key = retain(BANKS[arm], packets[arm], write)
        check(receipt["histories"][-1][arm] == key, "Bank changed")
        check(all(r["before"] == r["after"] for r in receipt["tape"][arm]), "Unrestored loan")
    archive()
    check(hashes(*inputs) == inputs, "Changed measurement code")
    receipt["hashes"] = dict(inputs, **hashes(*BANKS.values()))
    print("Frozen certificates", retain("certificates.json", receipt, write), flush=True)


if __name__ == "__main__":
    run(mode())
