"""Independent whole-domain tape audit and live, per-program FormalGen Lean gates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from functools import lru_cache
import re
import subprocess

import numpy as np

from ledger import HERE, LAB, check, digest, filehash, ident, legal
from formalgen import (audit_lean_certificate, certify_lean_source, extract_locked_skeleton,
                       find_lean_binary, verify_repair_preserves_lock)

TEMPLATE = (HERE/"Pulses.lean").read_text()
GENERAL = ["foldEffect", "undo", "extract", "restore", "combine", "obstruction"]
AUDITOR = filehash(LAB/"FORMALGEN/formalgen/lean_certifier.py")


def description(device):
    return dict(public=list(device.public), lines=device.size, buttons=list(map(list, device.wires)))


def effect(panel, word):
    legal(word, len(panel["buttons"]))
    signal = noise = 0
    for i in word:
        a, b = panel["buttons"][i]
        signal ^= a
        noise ^= b
    return signal, noise


def masks(panel, bank):
    result = list(panel["public"])
    for word in bank:
        signal, noise = effect(panel, word)
        check(noise == 0, "Loan-dependent program")
        result.append(signal)
    return result


def changes(rows, delta):
    return any((m & delta).bit_count() % 2 for m in rows)


def shifts(panel, bank):
    # Supply witnesses only to the verifier. Choose a loan translation
    # cancelling each still-invisible data translation, if one exists.
    visible = masks(panel, bank)
    out = [0]*panel["lines"]
    for x in range(1, 16):
        if changes(visible, x):
            continue
        for r in range(1 << len(out)):
            if all(((x & u).bit_count()+(r & v).bit_count()) % 2 == 0
                   for u, v in panel["buttons"]):
                for i in range(len(out)):
                    out[i] |= ((r >> i) & 1) << x
                break
        else:
            raise ValueError("A tied pair has no obstruction witness")
    return out


def statement(panel, bank, word):
    return dict(panel=panel, bank=bank, word=word,
                shifts=shifts(panel, bank) if word is None else None)


def source(statements, locked=False):
    # All interpolated fields are unsigned integers or lists of them.
    def n(x):
        check(type(x) is int and 0 <= x <= 65535, "Non-numeric certificate")
        return str(x)

    def seq(xs):
        return "["+",".join(n(i) for i in xs)+"]"

    lines = [TEMPLATE, "namespace Pulse"]
    for i, item in enumerate(statements):
        p = item["panel"]
        wires = "["+",".join("("+n(a)+","+n(b)+")" for a, b in p["buttons"])+"]"
        panel = "("+f"Panel.mk {seq(p['public'])} {n(p['lines'])} {wires}"+")"
        bank = "["+",".join(seq(w) for w in item["bank"])+"]"
        if item["word"] is None:
            claim = f"ceiling {panel} {bank} {seq(item['shifts'])}"
        else:
            claim = f"improves {panel} {bank} {seq(item['word'])}"
        name = f"check_{i}"
        proof = "  decide +kernel" if not locked else "  -- candidate slot"
        lines += [f"theorem {name} : {claim} = true := by",
                  "-- BEGIN_PROOF:"+name, proof, "-- END_PROOF:"+name, "#print axioms "+name]
    return "\n".join(lines+["end Pulse", ""])


def kernel(statements):
    check(statements, "Missing claims")
    code, frozen = source(statements), source(statements, True)
    check(verify_repair_preserves_lock(frozen, code)[0], "Changed certificate statement")
    check(not audit_lean_certificate(code), "Unsafe Lean source")
    cert = certify_lean_source(code, original_locked_source=frozen, timeout_seconds=90)
    check(cert.passed and cert.status == "lean_kernel_verified",
          "Proof rejected "+str(cert.audit_errors)+cert.compiler_output[:460])
    check(cert.certificate_sha256 == digest(code.encode()) and
          cert.lock_sha256 == extract_locked_skeleton(frozen)[1], "Wrong proof bytes")
    expected = GENERAL+[f"check_{i}" for i in range(len(statements))]
    reports = {}
    for line in cert.compiler_output.splitlines():
        match = re.fullmatch(r"'Pulse\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        check(match and match[1] not in reports, "Wrong axiom report "+line)
        deps = match[2].split(", ") if match[2] else []
        check(set(deps) <= {"propext", "Quot.sound"}, "Unapproved axioms")
        reports[match[1]] = deps
    check(list(reports) == expected, "Missing axiom check")
    return dict(kernel=cert.status, source=cert.certificate_sha256, lock=cert.lock_sha256,
                claims=[ident(item) for item in statements], dependencies=reports)


def version():
    v = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    check("version 4.35.0," in v, "Different Lean compiler")
    return v


@lru_cache(maxsize=4)
def cube(lines):
    # Column-oriented implementation independent of the physical shot code.
    k = np.arange(1 << (5+lines), dtype=np.uint32)
    return k % 16, (k >> 4) % (1 << lines), (k >> (4+lines)).astype(np.uint8)


def exhaustive(device, bank, word, bits, omit=False):
    p = description(device)
    before = masks(p, bank)
    target, noise = effect(p, word)
    check(noise == 0 and any(not changes(before, j) and changes([target], j)
                             for j in range(1, 16)), "No stable refinement")
    x, r, original = cube(device.size)
    b = original.copy()
    meter = np.zeros_like(b)
    raw = original.tobytes()+meter.tobytes()+r.tobytes()+x.tobytes()
    pulses = []
    for j in word:
        a, m = device.wires[j]
        phase = np.zeros_like(b)
        for data, mask in ((x, a), (r, m)):
            for bit in range(mask.bit_length()):
                if mask & (1 << bit):
                    phase ^= ((data >> bit) & 1).astype(np.uint8)
        pulses.append(phase)
    count = 0
    for step in range(2):
        meter ^= b
        for pulse in pulses:
            b ^= pulse
        meter ^= b
        count += int((b != original).sum())
        if not omit:
            for pulse in reversed(pulses):
                b ^= pulse
        check(np.array_equal(b, original), "Inverse failed at projection")
        if step == 0:
            result = meter.copy()
    end = b.tobytes()+meter.tobytes()+r.tobytes()+x.tobytes()
    check(raw == end and count > 0, "No restored disturbance")
    expected = np.array([(s & target).bit_count() % 2 for s in range(16)], dtype=np.uint8)
    check((result.reshape(-1, 16) == expected).all(), "Wrong signal for some loan")
    check(bits == sum(int(expected[u]) << i for i, u in enumerate(device.pilots)), "Pilot splice")
    return dict(cases=len(b), disturbed_each_pass=count//2, before=digest(raw), after=digest(end),
                outputs=digest(result.tobytes()))
