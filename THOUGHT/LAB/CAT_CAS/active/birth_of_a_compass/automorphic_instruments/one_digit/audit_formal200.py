"""Recheck the Lean files through band 200 against every historical certificate and statement lock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_formal200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import re
import subprocess

from digitbase import HERE, check, pins, require
from verify188 import KERNEL, find_lean_binary, kernel
from formalgen import audit_evidence_file
from band200 import finish, options

# Include both records where a later study reused a proof.
RECORDS = {
    "OneDigit": ("proof.json:kernel",),
    "Margin": ("margin.json",),
    "Rival": ("stability.json:proof",),
    "PrimeBudget": ("prime_budget.json:proof",),
    "Doublet": ("t194_theory.json:receipts:Doublet",),
    "LogDisk": ("t194_theory.json:receipts:LogDisk",),
    "Binary": ("t194_bit_audit.json:proof",),
    "Alphabet": ("t196_alphabet_audit.json:theorem",),
    "Mixed": ("t196_verification.json:theorem",),
    "Fold": ("t196_fold.json:proof", "t198_verification.json:fold"),
    "Separation": ("t198_verification.json:proof",),
    "Blend": ("t200_verification.json:proof", "evidence_difference.json:direct:blend"),
    "Contrast": ("evidence_difference.json:direct:contrast",),
}
EVIDENCE = ("evidence_difference.json", "evidence_inversion.json")


def historical(tag):
    path, *keys = tag.split(":")
    obj = check(path)
    for key in keys:
        obj = obj[key]
    return obj


def dependencies(result):
    deps = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'(\w+\.\w+)' (?:depends on axioms: \[(.*)\]|does not depend on any axioms)", line)
        require(m and m[1] not in deps, "Unexpected Lean report "+line)
        used = m[2].split(", ") if m[2] else []
        require(set(used) <= {"propext", "Classical.choice", "Quot.sound"}, "Unexpected dependency")
        deps[m[1]] = used
    return deps


def replay(name, tags):
    source = (HERE/(name+".lean")).read_text(encoding="utf-8")
    # These fixed modules each have exactly one namespace, and unqualified theorem names.
    require(re.findall(r"^namespace (\w+)$", source, re.M) == [name], name)
    found = [name+"."+k for k in re.findall(r"^theorem (\w+)\b", source, re.M)]
    prints = re.findall(r"^#print axioms (\S+)$", source, re.M)
    actual = kernel(source)
    reported = dependencies(actual)
    require(found and len(set(found)) == len(found) and list(reported) == prints
            and set(prints) <= set(found), "Incomplete report")
    for tag in tags:
        row = historical(tag)
        saved = row["dependencies"]
        if isinstance(saved, list):
            require(len(prints) == 1, "Unexpected singleton")
            saved = {prints[0]: saved}
        qualified = {k if "." in k else name+"."+k: v for k, v in saved.items()}
        require(row["status"] == actual.status == KERNEL and row["lock_sha256"] == actual.lock_sha256
                and actual.certificate_sha256 == row["sha256"] and reported == qualified,
                "Historical certificate mismatch "+tag)
    other = [k for k in found if k not in reported]
    if other:
        # Extra queries in memory only, after checking the original bytes and lock.
        probe = source+"\n"+"".join("#print axioms "+k+"\n" for k in other)
        complete = dependencies(kernel(probe))
        require(list(complete) == prints+other and all(complete[k] == v for k,v in reported.items()),
                "Missing helper report")
    else:
        complete = reported
    print(name, len(complete), "theorems", len(tags), "bindings", flush=True)
    return dict(checked=complete, extra=other, records=tags, source=actual.certificate_sha256,
                lock=actual.lock_sha256, status=actual.status)


def run(write):
    refs = sorted({tag.split(":")[0] for values in RECORDS.values() for tag in values})
    src = pins("audit_formal200.py", "verify188.py", "band200.py", *refs, *EVIDENCE,
               *(name+".lean" for name in RECORDS))
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Use Lean 4.35.0")
    for name in EVIDENCE:
        require(not audit_evidence_file(HERE/name), "Invalid evidence "+name)
    rows = {name: replay(name, tags) for name, tags in RECORDS.items()}
    summary = dict(files=len(rows), bindings=sum(len(t) for t in RECORDS.values()),
                   theorems=sum(len(t["checked"]) for t in rows.values()),
                   helpers=sum(len(t["extra"]) for t in rows.values()))
    print(summary)
    finish("locks.json", src, write, rows=rows, summary=summary, lean=version,
           scope="Direct Lean, printed dependencies and historical bindings only. Run certify200.py for the equations.")


if __name__ == "__main__":
    run(options(__doc__).write)
