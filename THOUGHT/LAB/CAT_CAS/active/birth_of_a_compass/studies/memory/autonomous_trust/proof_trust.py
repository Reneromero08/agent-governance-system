"""Bind source, finite certificates and recorded comparisons before kernel verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from trust_source import HOME, LAB, check, digest, read, rows, seal, source_hashes
from rank_proof import check_source

sys.path.insert(1, str(LAB/"FORMALGEN"))
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary, verify_repair_preserves_lock)

LOCK = {
    "Ranks.lean": "7ad75bd7783063bbc5fb5aa2bfb14173f1ab3c9be475765429c087f582abe717",
    "Trust.lean": "3c5967c322f3d5db9963bcc199e0332ef16328c13f83f678a068acd87996c794",
    "spectrum.json": "41fd13afb43495d807dc6ab6ebe9841e88908f689190dde2b5dc3e24aaf3548f",
    "scores.json": "52dde77870c2d85fb98979001f13a900fdb6a08576364e9ce20e8fe893f4c2c2",
    "pairs.jsonl": "7ce6f5c5442a53ea10b4221317b452be3bd637c742200a1a97c0e5a78f139152",
    "lock.json": "48b297c1efeb2d6cc27de15008b4c60595474cb5a2325dd53acd5aedac4bedf1",
    "handoff.json": "3d42f76cac613baa822b480e9b41369a9003051aeace8fcdb2736b468cf41ea2",
    "rank_proof.py": "112bb520c755349613ee21388c78e86e74c8981b168c4f27c0d6b37b452e40ff",
}
NAMES = {
    "RankStudy": ("room peel lower2 upper2 allShapes contrast2at2 lower4 upper4 "
                  "contrast2at4 contrast4at4 lower6 contrast4at6").split(),
    "TrustStudy": ("commonPrior distinctSuccessors gainContrast primary schedule "
                   "harms charges continuations").split(),
}


def concrete():
    units = rows("pairs.jsonl")
    check([x["pair"] for x in units] == list(range(16)), "Pair indices")
    totals = read("scores.json")["groups"]["all"]
    for name in ("half", "equal"):
        delta = [x["gains"]["online"]-x["gains"][name] for x in units]
        check(sum(delta) == totals["online_minus"][name]["total_numerator"], "Delta")
        yield f"def {name}Delta : List Int := {delta}"
        yield f"def {name}Total : Int := {sum(delta)}"
    for name in ("online", "half", "equal"):
        count = sum(x["harm"][name] for x in units)
        check(count == totals["arms"][name]["harmful"], "Harm")
        yield f"def {name}Harms : Nat := {count}"
    plan = read("lock.json")
    for key in ("trials", "message_bits", "tape_bytes"):
        yield f"def {key} : Nat := {plan[key]}"
    for which in ("switches", "interior"):
        rec = read("handoff.json")[which]
        yield f"def {which}Checks : Nat := {rec['priors_checked']}"


def dependencies(output, namespace):
    deps = {}
    for line in output.splitlines():
        row = re.fullmatch("'"+namespace+r"\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(row and row[1] not in deps, "Unexpected Lean line "+line)
        deps[row[1]] = row[2].split(", ") if row[2] else []
        allow = {"propext", "Quot.sound"}
        if row[1] == "peel":
            allow.add("Classical.choice")
        check(set(deps[row[1]]) <= allow, "Unexpected axiom")
    check(list(deps) == NAMES[namespace], "Missing theorem")
    return deps


def verify_one(compiler, name, namespace, full):
    path = HOME/name
    source = path.read_text()
    check(not audit_lean_certificate(source), "FormalGen static audit")
    _, lock = extract_locked_skeleton(source)
    tampered = source.replace("theorem ", "theorem changed", 1)
    check(not verify_repair_preserves_lock(source, tampered)[0], "Lock allowed mutation")
    direct = subprocess.run([compiler, str(path)], capture_output=True, text=True, timeout=180)
    check(direct.returncode == 0 and not direct.stderr, direct.stdout+direct.stderr)
    deps = dependencies(direct.stdout, namespace)
    if full:
        cert = certify_lean_source(source, timeout_seconds=180)
        check(cert.passed and cert.status == "lean_kernel_verified", str(cert)[:900])
        check((cert.lock_sha256, cert.certificate_sha256) == (lock, LOCK[name]), "Lock mismatch")
        check(dependencies(cert.compiler_output, namespace) == deps, "FormalGen disagreement")
    print(name, len(deps), "kernel checks", flush=True)
    return dict(lock=lock, dependencies=deps)


def run(write=False, full=False):
    check(source_hashes(HOME, LOCK) == LOCK and (full or not write), "Proof inputs or mode")
    check(check_source() == LOCK["Ranks.lean"], "Rank binding")
    source = (HOME/"Trust.lean").read_text()
    check(all(source.count(t+"\n") == 1 for t in concrete()), "Comparison binding")
    check(all(b["starts_swapped"] == bool(b["pair"] % 2) for b in rows("pairs.jsonl")), "Order")
    compiler = find_lean_binary()
    check(compiler, "Need Lean")
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    check("version 4.35.0," in version, "Different compiler")
    if full:
        root = Path(os.environ["TMPDIR"]).resolve()
        fs = subprocess.check_output(["findmnt", "-T", root, "-no", "FSTYPE"], text=True).split()
        check(root.is_dir() and os.access(root, os.W_OK) and fs and
              not {"tmpfs", "ramfs"}.intersection(fs), "Writable managed disk Scratch required")
        tempfile.tempdir = str(root)
    files = {"Trust.lean": "TrustStudy", "Ranks.lean": "RankStudy"}
    certificates = {n: verify_one(compiler, n, ns, full) for n, ns in files.items()}
    check(source_hashes(HOME, LOCK) == LOCK, "Changed while compiling")
    rec = dict(hashes=source_hashes(HOME, [*LOCK, "proof_trust.py"]), version=version,
               certificates=certificates,
               auditor=digest(LAB/"FORMALGEN"/"formalgen"/"lean_certifier.py"),
               generation="FormalGen kernel verification and direct Lean")
    seal("proofs.json", rec, write)
    print("FormalGen", "kernel and audit" if full else "static audit", "and Lean", digest("proofs.json"))
    return rec
