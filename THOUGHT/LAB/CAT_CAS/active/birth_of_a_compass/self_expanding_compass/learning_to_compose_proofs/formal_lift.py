"""Prove the concrete readouts with packed truth vectors and projection.

FRAME: calibration
CONSTRUCTION INPUTS: solved Boolean polynomials and generated columns
VERIFICATION INPUTS: FormalGen locks and live Lean kernel reports
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from pathlib import Path
import sys

from relations import need

ROOT = Path(__file__).resolve().parent


def balanced(op, items):
    need(len(items)>0, "empty monomial or function")
    if len(items)==1:
        return items[0]
    cut = len(items)//2
    return ("("+balanced(op,items[:cut])+" "+op+" "+balanced(op,items[cut:])+")")


def render(cols, polys):
    source = (ROOT/"Columns.lean").read_text()
    out = [source, "set_option maxHeartbeats 8000000", "namespace Thirteen"]
    params = ["r"+str(i) for i in range(13)]
    names = " ".join(params)
    inside = []
    outside = []
    for j,terms in enumerate(polys):
        for packed in (True,False):
            add, mul, typ, which = (("^^^","&&&","Nat","p") if packed
                                     else ("^^","&&","Bool","f"))
            body = balanced(add,[balanced(mul,[params[h] for h in range(13) if t>>h&1])
                                 for t in terms])
            out.append(f"\ndef {which}{j} ({names} : {typ}) : {typ} :=\n  {body}")
            def var(i):
                return f"(Columns.stripe {i} 18)" if packed else f"(i.testBit {i})"
            block = ([0]*5+cols)[j*5:j*5+5]
            args = [balanced(add,[var(h)]+[var(13+k) for k,a in enumerate(block) if a>>h&1])
                    for h in range(13)]
            call = which+str(j)+" "+" ".join(args)
            (inside if packed else outside).append(call)
        bits = " ".join(f"({x}.testBit i)" for x in params)
        out.extend([f"\ntheorem read{j} ({names} i : Nat) :",
                    f"    (p{j} {names}).testBit i = f{j} {bits} := by",
                    f"-- BEGIN_PROOF:read{j}",
                    f"  simp only [p{j}, f{j}, Nat.testBit_xor, Nat.testBit_and]",
                    f"-- END_PROOF:read{j}"])
    lhs = balanced("^^^",inside)
    rhs = balanced("&&&",[f"(Columns.stripe {i} 18)" for i in range(13,18)])
    out.extend(["\ntheorem packed :", "  "+lhs+" =", "  "+rhs+" := by",
                "-- BEGIN_PROOF:packed", "  decide +kernel", "-- END_PROOF:packed"])
    lhs = balanced("^^",outside)
    rhs = balanced("&&",[f"(i.testBit {i})" for i in range(13,18)])
    out.extend(["\n-- Bits 0 to 12 encode the loan and bits 13 to 17 encode the query.",
                "theorem identity (i : Nat) (small : i < 2^18) :",
                "  "+lhs+" =", "  "+rhs+" := by", "-- BEGIN_PROOF:identity",
                "  have h := congrArg (fun n : Nat => n.testBit i) packed"])
    for k in range(18):
        out.extend([f"  have b{k} : (Columns.stripe {k} 18).testBit i = i.testBit {k} := by",
                    f"    rw [Columns.bit {k} 18 i (by decide)]", "    simp [small]"])
    projected = [f"read{k}" for k in range(6)]+[f"b{k}" for k in range(18)]
    out.extend(["  simp only [Nat.testBit_xor, Nat.testBit_and, "+", ".join(projected)+"] at h",
                "  exact h","-- END_PROOF:identity","\nend Thirteen\n"])
    out.extend("#print axioms Thirteen."+name for name in [f"read{k}" for k in range(6)]
               +["packed","identity"])
    return "\n".join(out)+"\n"


def certify(cols,polys,mode):
    sys.path.insert(0,str(ROOT.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (
        certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock)
    text = render(cols,polys)
    guard,pin = extract_locked_skeleton(text)
    need(guard.count("<PROOF_SLOT:")==9 and not verify_repair_preserves_lock(
        guard,text.replace("i < 2^18","i < 2^17"))[0],"lock")
    audit = certify_lean_source(text,original_locked_source=guard,timeout_seconds=180)
    need(audit.passed and audit.status=="lean_kernel_verified" and audit.lock_sha256==pin,
         (audit.audit_errors,audit.compiler_output[:1200]))
    need(audit.compiler_output.count("'Thirteen.")==8 and
         "'Columns.bit'" in audit.compiler_output,"missing results")
    path = ROOT/"Thirteen.lean"
    if mode=="record" and not path.exists():
        with path.open("x") as dest:
            dest.write(text)
    need(path.read_text()==text,"proof changed")
    return dict(status=audit.status, lock=pin, sha256=audit.certificate_sha256,
                declarations=audit.compiler_output.splitlines())
