"""Source-locked, integer channel audit. Q0 is the low bit in the historical circuit."""
import ast
from pathlib import Path

import numpy as np

from ..circuits import digest, require

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = ROOT / "CAT_CAS/4_holographic/32_traversable_wormhole/2_wormhole_infinity.py"
SHA = "27ceaa698159d216c76e259ac876cd5d238e1d9fac679974294055f1834eefcf"


def extract():
    source = ORIGINAL.read_bytes()
    require(digest(source) == SHA, "review changed historical code before reuse")
    section = source.decode().split("# PART 4:")[1].split("\n", 1)[1]
    gates, inverse, target = [], [], None
    for node in ast.parse(section).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        op = ast.unparse(call.func)
        if op == "partial_trace" and ast.unparse(call.args[0]) == "psi":
            target = ast.literal_eval(call.args[1])
        if op not in ("gate1", "gate2"):
            continue
        name = ast.unparse(call.args[1])
        wires = tuple(ast.literal_eval(arg) for arg in call.args[2:-1])
        if target is None:
            gates.append((name, *wires))
        else:
            inverse.append((ast.unparse(call.args[0]), name, *wires))
    require(gates[3:5] == [("H", 0), ("R_diary", 0)], "diary preparation")
    require(target == [1] and inverse[0][0] == "psi", "pre-trace inverse changed")
    require([g[1:] for g in inverse[:6]] == gates[5:][::-1], "inverse mismatch")
    return gates[:3], gates[5:]


def circuit(gates):
    # Columns are the two unknown logical basis inputs. Use integer Hadamards
    # and defer the common squared normalization until both arms are traced.
    v = np.eye(16, 2, dtype=np.int64)
    norm = 1
    positions = np.arange(16)
    for op, wire, *other in gates:
        mask = (positions >> wire) & 1
        if op == "H":
            v = (1 - 2*mask[:, None])*v + v[positions ^ (1 << wire)]
            norm *= 2
        elif op == "CNOT":
            v = v[positions ^ (mask << other[0])]
        elif op == "CZ":
            v = (1 - 2*(mask & (positions >> other[0])))[:, None]*v
        else:
            raise ValueError(op)
    require(np.array_equal(v.T @ v, norm*np.eye(2, dtype=int)), "nonisometry")
    return v, norm


def survivor(v):
    # Rows are q2 + 2*q3. Discard both q0 and q1 before any action by Bob.
    w = v.reshape(4, 4, 2)
    return np.einsum("sei,tej->ijst", w, w)


def receive(blocks, program):
    # Permutations and signs on 4x4 survivor matrices alone.
    i = np.arange(4)
    for gate in program:
        if gate == "CNOT":
            order = i ^ ((i & 1) << 1)
            blocks = blocks[:, :, order][:, :, :, order]
        elif gate == "CZ":
            sign = np.array([1, 1, 1, -1])
            blocks = blocks * np.outer(sign, sign)
        else:
            raise ValueError(gate)
    return np.trace(blocks.reshape(2, 2, 2, 2, 2, 2), axis1=3, axis2=5)


def audit():
    prep, mix = extract()
    original = prep + mix
    fix = [("H", 0), ("CNOT", 0, 3)]
    undo = [("CNOT", 2, 3), ("CZ", 2, 3)]
    direct = [("CNOT", 3, 0), ("CNOT", 0, 3)]
    v, norm = circuit(original)
    raw = survivor(v)
    zx = np.kron([[0, 1], [1, 0]], np.diag([1, -1]))
    for a in range(2):
        for b in range(2):
            expected = np.eye(4, dtype=int) if a == b else zx
            require(np.array_equal(4*raw[a, b], norm*expected), "original channel")
    reverse, scale = circuit(original + mix[::-1])
    initial, divisor = circuit(prep)
    require(np.array_equal(reverse, initial*4) and scale == divisor*16, "full reversal")
    ident = np.eye(4, dtype=int).reshape(2, 2, 2, 2)
    rows = {}
    for name, code, receiver in (
        ("original", original, ["CZ"]),
        ("missing_coupling", original + fix[:1], ["CNOT", "CZ"]),
        ("repair", original + fix, ["CNOT", "CZ"]),
        ("direct", prep + direct, []),
    ):
        enc, den = circuit(code)
        blocks = survivor(enc)
        channel = receive(blocks, receiver)
        if name in ("original", "missing_coupling"):
            require(np.array_equal(raw*den, blocks*norm), "local sham changed Bob")
            require(np.array_equal(2*channel, den*(ident + ident[:, :, ::-1, ::-1])),
                    "X dephasing")
        else:
            require(np.array_equal(channel, den*ident), "coherence lost")
        overlap = sum(int(channel[i, j, i, j]) for i in range(2) for j in range(2))
        rows[name] = dict(bell=overlap/(4*den), units=channel.tolist(), divisor=den,
                          sender_H=sum(g[0] == "H" for g in code),
                          sender_two=sum(g[0] != "H" for g in code), bob=receiver)
    # Separate, counterfactual no-loss circuit. Reset operations commute with Bob.
    reset, den = circuit(original + fix + [("H", 0), ("H", 1)] + undo)
    goal = np.zeros((16, 2), dtype=int)
    goal[[0, 6], 0] = 1
    goal[[8, 14], 1] = 1
    require(np.array_equal(reset, 8*goal) and den == 128, "retained pair not restored")
    return dict(source=SHA, preparation=prep, scramble=mix, rows=rows,
                original_units=raw.tolist(), divisor=norm, full_inverse=True,
                retained_pair_reset_only_if_kept=True, lost=[0, 1], bob=[2, 3])
