"""FormalGen P0 recovery certificates. Run from the Lab with
python3 -B -m FORMALGEN.formalgen.recovery --help
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from .recovery_library import DIARY, DIARY_SHA256, HERE, MODULES, RecoveryLibrary
from .theorem_library import hashed, require

# Names and order match FormalGen.Recovery.Bill. All eight caps must be explicit.
RESOURCES = ("sender_h", "sender_two", "receiver_two", "sent_qubits", "bell_pairs",
             "receiver_peak_qubits", "borrowed_qubits", "retired_qubits")
PORTS = {"q0", "q1", "q2", "q3", "ref", "snapshot"}
OPS = {"cx23": "CNOT", "cz23": "CZ"}
LEVELS = ("theoretical", "executable", "bounded")
DEMO = HERE.parent/"recovery_cases.json"


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def load_cases(path):
    raw = sys.stdin.read() if str(path) == "-" else Path(path).read_text(encoding="utf8")
    return json.loads(raw, object_pairs_hook=unique)


def _natural(x):
    return type(x) is int and x >= 0


def _validate(request):
    require(type(request) is dict and set(request) == {"code", "target", "program", "budget"},
            "expected code, target, program, budget")
    require(request["code"] in ("original", "repaired"), "unsupported code")
    f = request["target"]
    require(isinstance(f, str) and re.fullmatch(r"[1-9][0-9]*(/[1-9][0-9]*)?", f),
            "target must be a positive fraction string")
    require(Fraction(f) <= 1, "target exceeds one")
    p, cap = request["program"], request["budget"]
    if p is not None:
        require(type(p) is dict and set(p) == {"inputs", "gates"}, "invalid program")
        for key, choices in (("inputs", PORTS), ("gates", OPS)):
            require(type(p[key]) is list and all(type(x) is str and x in choices for x in p[key]),
                    f"unknown or malformed {key}")
    if cap is not None:
        require(type(cap) is dict and set(cap) == set(RESOURCES)
                and all(_natural(x) for x in cap.values()), "expected eight nonnegative integer caps")


def _ratio(x):
    return f"({x.numerator}/{x.denominator} : Rat)"


def _bill(b):
    return "⟨" + ",".join(str(b[key]) for key in RESOURCES) + "⟩"


def _names(xs):
    return "[" + ",".join("."+x for x in xs) + "]"


def _propose(request, index, diary, audit):
    """Replay a concrete survivor-only program and emit a closed Lean proposition.

    Only values from a finite alphabet and normalized integer literals enter Lean.
    No executable source, supplied fidelity, or claimed cost is accepted.
    """
    _validate(request)
    code, p, cap = request["code"], request["program"], request["budget"]
    target = Fraction(request["target"])
    canonical = audit["rows"]["original" if code == "original" else "repair"]
    ceiling = Fraction(canonical["bell"])
    theory = target <= ceiling
    fee = value = None
    program_term = cap_term = "none"
    if cap is not None:
        cap_term = "(some " + _bill(cap) + ")"
    claims = [f"score .{code} (witness .{code}) = {_ratio(ceiling)}"]
    reasons = []
    if not theory:
        reasons.append("target_above_channel_ceiling")
    if p is None:
        reasons.append("no_receiver")
    else:
        gate_term = _names(p["gates"])
        term = f"(⟨{_names(p['inputs'])}, {gate_term}⟩ : Program)"
        program_term = f"(some {term})"
        if p["inputs"] != ["q2", "q3"]:
            reasons.append("receiver_port_mismatch")
            claims.append(f"permitted {term} = false")
        else:
            # The public sender is simulated outside the decoder. Its partial
            # trace is the only state sent to the independently written receiver.
            sender = audit["preparation"] + audit["scramble"]
            if code == "repaired":
                sender = sender + [("H", 0), ("CNOT", 0, 3)]
            state, divisor = diary.circuit(sender)
            reduced = diary.survivor(state)
            output = diary.receive(reduced, [OPS[op] for op in p["gates"]])
            value = Fraction(sum(int(output[i,j,i,j]) for i in range(2) for j in range(2)),
                             4*divisor)
            h = sum(op[0] == "H" for op in sender)
            fee = dict(zip(RESOURCES, (h, len(sender)-h, len(p["gates"]), 1, 1, 2, 0, 3),
                           strict=True))
            claims += [f"permitted {term} = true",
                       f"squaredNorm (gates .{code}) = {divisor}",
                       f"units .{code} {gate_term} = {output.ravel().tolist()}",
                       f"score .{code} {gate_term} = {_ratio(value)}",
                       f"cost .{code} {term} = {_bill(fee)}"]
            if value < target:
                reasons.append("program_below_target")
    over = [] if cap is None or fee is None else [k for k in RESOURCES if fee[k] > cap[k]]
    if cap is None:
        reasons.append("no_budget")
    if over:
        reasons.append("budget_exceeded")
    executable = theory and value is not None and value >= target
    bounded = executable and cap is not None and not over
    verdict = dict(zip(LEVELS, (theory, executable, bounded), strict=True))
    levels = "⟨" + ",".join(str(x).lower() for x in verdict.values()) + "⟩"
    claims.append(f"assess .{code} {_ratio(target)} {program_term} {cap_term} = {levels}")
    label = f"claim_{index:03d}"
    proposition = " ∧\n    ".join(claims)
    theorem = f"theorem {label} :\n    {proposition} := by decide +kernel\n"
    result = dict(request=request, ceiling=str(ceiling), achieved=None if value is None else str(value),
                  bill=fee, over=over, reasons=reasons, levels=verdict,
                  theorem="FormalGen.Recovery."+label)
    return result, theorem


def assess(requests):
    """Certify independently reproduced channel entries, costs and decisions in one call."""
    require(type(requests) is list and requests, "expected a nonempty list of requests")
    hashed(DIARY, DIARY_SHA256)
    from QCAT_HOLO.q57_recovery.exp32 import diary

    require(Path(diary.__file__).resolve() == DIARY, "unexpected diary implementation")
    audit = diary.audit()
    cases, theorems = zip(*(_propose(r, i, diary, audit) for i, r in enumerate(requests)))
    source = "namespace FormalGen.Recovery\n" + "\n".join(theorems) + "end FormalGen.Recovery\n"
    proof = RecoveryLibrary().certify(["diary"], source)
    require(all(c["theorem"] in proof["public"] for c in cases), "missing claim certificate")
    return dict(kernel=proof, cases=list(cases), source_sha256=sha256(source.encode()).hexdigest(),
                experiment_source=audit["source"], receiver_source=DIARY_SHA256,
                scope="Full survivor port for theory, supplied program for execution and budget.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--list", action="store_true", help="list the four primary statements")
    actions.add_argument("--show", metavar="MODULE.NAME", help="look up a pinned statement")
    actions.add_argument("--verify", action="store_true", help="kernel-check all recovery proofs")
    actions.add_argument("--assess", metavar="PATH", help="verify a JSON batch, or - for stdin")
    actions.add_argument("--demo", action="store_true", help="verify the included boundary cases")
    parser.add_argument("--require", choices=LEVELS, help="exit 2 unless every case meets this level")
    args = parser.parse_args(argv)
    if args.require and not (args.demo or args.assess):
        parser.error("--require needs --assess or --demo")
    try:
        if args.list:
            for module, item in MODULES.items():
                for name in item["named"]:
                    print(module+"."+name)
            return 0
        if args.show:
            out = RecoveryLibrary().lookup(args.show)
        elif args.verify:
            out = RecoveryLibrary().verify()
        else:
            out = assess(load_cases(DEMO if args.demo else args.assess))
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
        if args.require and not all(c["levels"][args.require] for c in out["cases"]):
            return 2
        return 0
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"[formalgen recovery] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
