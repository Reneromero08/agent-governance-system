"""Verify the game law and the rational comparison premises for each measured table.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prove210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
import subprocess

from band210 import check, finish, options, pins, require
from choose210 import LENGTHS
from game210 import K, SITES, read_lower, signature
from witness210 import quarantine
from theory194 import proof
from verify188 import find_lean_binary, kernel

LAWS = ["order","saddle","threshold","lower","sandwich","span","pivot","compress","achieve","radius","stability","regret","sharp"]
SRC = ("prove210.py", "ProbeGame.lean", "game210.py", "choose210.py", "menu210.py",
       "judge210.py", "witness210.py", "theory194.py", "verify188.py", "gas_gap.json",
       "decisions.json", "witnesses.json", "results.json", "extra_results.json")


def lines_for(table, h):
    a, b, s, t = Q(h["a"]), Q(h["b"]), h["s"], h["t"]
    small, large = h["small"], h["large"]
    # Explicit witnesses for all four quantifiers in ProbeGame.Bounds.
    return ([(a, table[s][k]) for k in K]+[(table[j][small[j]], a) for j in SITES]+
            [(table[j][t], b) for j in SITES]+[(b, table[large[k]][k]) for k in K])


def le(a, b, strict=False):
    op = "<" if strict else "\u2264"
    return f"(({a.numerator} : Nat) * {b.denominator} {op} {b.numerator} * {a.denominator})"


def upper(row):
    require(len(row["attempts"]) == len(K), "Missing point tests")
    return [[min(min(Q(v["padded"][j]), Q(v["direct"][j]))
                 for v in row["attempts"][k].values()) for k in K] for j in SITES]


def statements(lower, row):
    higher = upper(row)
    require(row["low"] == signature(lower) and row["upper"] == signature(higher),
            "Extrema or selected witnesses changed")
    comparisons = lines_for(lower, row["low"])+lines_for(higher, row["upper"])
    clauses = [le(a, b) for a, b in comparisons]
    for j in SITES:
        for k in K:
            l, h = lower[j][k], higher[j][k]
            clauses.append(le(l, h))
            for v in (l, h):
                clauses.append(le(Q(1), v) if v >= 1 else le(v, Q(1), True))
    return clauses


def balanced(parts):
    # Keep the conjunction shallow and give instance synthesis enough
    # space for all 128 branches without changing the clauses.
    require(bool(parts), "Empty proof")
    if len(parts) == 1:
        return parts[0]
    m = len(parts)//2
    return "("+balanced(parts[:m])+" \u2227\n   "+balanced(parts[m:])+")"


def verify():
    witnesses = check("witnesses.json")["rows"]
    decisions = check("decisions.json")
    excluded = quarantine(decisions, [check(k) for k in ("results.json", "extra_results.json")])
    require(check("witnesses.json")["excluded"] == excluded, "Quarantine drift")
    prefix = ["import Std", "set_option autoImplicit false", "set_option maxRecDepth 4096",
              "set_option maxHeartbeats 2000000", "set_option synthInstance.maxSize 4096", "namespace Tables"]
    names, data = [], []
    for i, (rec, row, case) in enumerate(zip(check("gas_gap.json")["rows"], witnesses,
                                             decisions["rows"], strict=True)):
        require(i == row["packet"] == case["packet"] and rec["index"] == row["index"] == case["index"]
                and case["game"] == row["low"] and case["valid"] == row["reference_ok"], "Record identity")
        lower = read_lower(rec, LENGTHS)
        clauses = statements(lower, row)
        require(len(clauses) == 128, "Incomplete comparison")
        name = "packet"+str(i)
        names.append(name)
        prefix.extend(["theorem "+name+" :", "  "+balanced(clauses)+" := by",
                       "-- BEGIN_PROOF:"+name, "  decide", "-- END_PROOF:"+name])
        data.append(dict(packet=i, index=row["index"], reference_ok=row["reference_ok"], statements=len(clauses),
                         lower=row["low"], upper=row["upper"], radius_lower=row["radius_lower"]))
    require(len(data) == len({v["index"] for v in data}) == 32, "Coverage")
    prefix.append("end Tables")
    prefix.extend("#print axioms Tables."+name for name in names)
    source = "\n".join(prefix)+"\n"
    out = kernel(source)
    require(out.compiler_output.splitlines() == [
        f"'Tables.{name}' does not depend on any axioms" for name in names], "Unverified comparison")
    return data, dict(status=out.status, sha256=out.certificate_sha256, lock=out.lock_sha256,
                      exact_source=sha256(source.encode()).hexdigest(), axioms=[])


def run(write):
    src = pins(*SRC)
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Lean drift")
    laws = proof("ProbeGame", tuple(LAWS))
    rows, comparisons = verify()
    print("General laws", len(LAWS), "verified comparisons", sum(r["statements"] for r in rows),
          comparisons["status"])
    finish("proof.json", src, write, version=version, laws=laws, arithmetic=comparisons, rows=rows,
           scope="State 17 is excluded from credit. Rational game theorem and final comparisons. Python constructs the intervals "
           "and test assignments. No assumption about integral accuracy proved.")


if __name__ == "__main__":
    run(options(__doc__).write)
