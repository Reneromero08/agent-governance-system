"""Commission the learned and control queues on replicas of the same devices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from common import HOME, archive, check, ident, keep, mode, pins, read
from admit import reopen
from cold import PIN
from cohorts import prepare, public
from transfer import ARMS, ADMITTED
import trial
import verifier

PROPOSALS = "4cf844c520833e2e06b618e8b66536cba42324292b3ce711789cb9d007e93068"
PACKETS = {k: k+".holo" for k in ARMS}


def run(write):
    archive()
    inputs = pins("experiment.py", "proposals.json", "../trial.py", "../../Pulses.lean",
                  "../../verifier.py", "../../reframe.py", "../../loop.py", "../../panel.py")
    proposed = read("proposals.json", PROPOSALS)
    approval = read("admission.json", ADMITTED)
    check(reopen((HOME/"aperture.holo").read_bytes(), PIN) == approval["program"],
          "No current admission")
    cases, devices, initial = prepare()
    check(proposed["proof"] == trial.certificate() and cases == proposed["cases"] and
          ident(public(initial)) == proposed["view"], "Unbound trial")
    packets, audit = trial.commission(devices, initial, proposed["plans"], ARMS)
    proof = audit["proof"]
    check(proof["auditor"] == verifier.AUDITOR and proof["batches"] and
          all(b["status"] == "lean_kernel_verified" for b in proof["batches"]),
          "Missing live gate")
    check(sum(b["claims"] for b in proof["batches"]) == proof["all_installed"]+audit["terminal"],
          "Incomplete installations or terminal claims")
    for arm in ARMS:
        key = keep(PACKETS[arm], packets[arm], write)
        check(key == audit["histories"][-1][arm], "Changed instrument memory")
        check(all(r["before"] == r["after"] for r in audit["tape"][arm]), "Unreturned loan")
    check(inputs == pins(*inputs), "Instrument code drift")
    audit["hashes"] = dict(inputs, **pins(*PACKETS.values()))
    print("Measured", proof["all_installed"], audit["terminal"], proof["cases"],
          keep("certificates.json", audit, write), flush=True)


if __name__ == "__main__":
    run(mode())
