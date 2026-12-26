"""Check proof statements and mutations without importing any historical experiment."""
from functools import lru_cache
from pathlib import Path

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.verification import locked, require_checks
from _refactor.evidence_links import coordinates
from _tools.locked_proofs import COMPASS

INDEX = "_tools/compass_locks.json"
PIN = "b73f89821407218c63b3a8d94d47c835101f4e5a45726d3b30e5a7aa207bc5cb"
PARENT = "self_expanding_compass/choosing_which_symmetry_to_keep/Lines.lean"


def manifest():
    return decode(inputs(lab_root(), {INDEX: PIN})[INDEX])


@lru_cache(maxsize=1)
def _routes(pin):
    records = manifest()
    return {str(COMPASS.relative_to(lab_root()) / p): h for p, h in records["pins"].items()}


def covered(path, indexed):
    return (indexed.get(INDEX) == PIN and path.endswith(".py") and path in indexed
            and _routes(PIN).get(path) == indexed[path])


def replay(case, files):
    data = files[case["source"]]
    driver = Path(case["driver"]).name
    cert = None
    if driver == "proof73.py":
        if data.count(b"import Lines") != 1:
            raise ValueError("Expected one Lines import")
        data = data.replace(b"import Lines", files[PARENT])
    elif driver == "recourse_proof.py":
        cert = coordinates(data)["certificate"]
        data = cert["source"].encode()
        if (cert["lock"] != case["lock"] or cert["proof"] != case["compiled"]
                or cert["status"] != "lean_kernel_verified" or cert["mutation"] != "rejected"):
            raise ValueError("Inconsistent Recourse certificate")
    report = locked.verify_bytes(data, case["compiled"], lock=case["lock"], slots=case["slots"],
                                 names=case["names"], edits=case["edits"])
    if cert and report["axioms"] != cert["output"].splitlines():
        raise ValueError("Recourse axiom report changed")
    return report


def verify():
    require_checks()
    index = manifest()
    files = inputs(COMPASS, index["pins"])
    results = [replay(case, files) for case in index["proofs"]]
    if inputs(COMPASS, index["pins"]) != files or manifest() != index:
        raise ValueError("Inputs changed during replay")
    return results


if __name__ == "__main__":
    reports = verify()
    print(f"{len(reports)} proof sets | {sum(len(r['names']) for r in reports)} declaration checks | "
          f"{sum(len(r['rejected']) for r in reports)} rejected mutations")
