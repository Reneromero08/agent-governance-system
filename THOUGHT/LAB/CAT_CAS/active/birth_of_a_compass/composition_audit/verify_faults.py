"""Check the correction theorem in the context of the five-bit proof.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_faults.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
import json
import re
import subprocess

import verify
from verify import lab, certify_lean_source, find_lean_binary

NEW = {"disagreement", "step", "simulate", "eleven"}


def certify():
    prior = json.loads((lab.HERE/"verification.json").read_bytes())
    lab.require(prior["sources"] == lab.sources(prior["sources"]), "Unpinned foundation")
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    lab.require(version == prior["lean"], version)
    base = (lab.HERE/"Composition.lean").read_text(encoding="utf8")
    extension = (lab.HERE/"Correction.lean").read_text(encoding="utf8")
    lab.require(extension.count("import Composition") == 1, "Missing composition import")
    declared = re.findall(r"^theorem (\w+)", extension, re.M)
    lab.require(set(declared) == NEW and len(declared) == len(NEW), declared)
    cert = certify_lean_source(extension.replace("import Composition", base), timeout_seconds=120)
    lab.require(cert.passed and cert.status == "lean_kernel_verified",
                (cert.audit_errors, cert.compiler_output[-1400:]))
    found = {"Composition": {}, "Correction": {}}
    for line in cert.compiler_output.splitlines():
        m = re.fullmatch(r"'(Composition|Correction)\.(\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        lab.require(m and m[2] not in found[m[1]], line)
        deps = m[3].split(", ") if m[3] else []
        lab.require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        found[m[1]][m[2]] = deps
    lab.require(found["Composition"] == prior["dependencies"], "Prior theorem drift")
    lab.require(set(found["Correction"]) == NEW, "Missing correction lemma")
    files = ("Correction.lean", "verify_faults.py", "outliers.json")
    return dict(status=cert.status, lean=version, code=cert.certificate_sha256,
                lock=cert.lock_sha256, dependencies=found, sources=lab.sources(files))


if __name__ == "__main__":
    args = lab.bench.options()
    data = certify()
    lab.save(data, "correction.json", args.write)
    print(data["status"], len(NEW), "new and", len(verify.EXPECTED), "prior declarations")
