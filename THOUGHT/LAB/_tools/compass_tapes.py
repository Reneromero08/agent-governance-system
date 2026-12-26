"""Verify expected tape digests against pinned packets and saved reports. No guest execution."""
import ast

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.runtime.guest import expected_tape_sha

ROOT = "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/"
INDEX = "_tools/compass_tapes.sha256"
PIN = "0749e0d223195f508b125204bdc57de8b546722ae4c0b8d03a328fb7dd8bce64"


def registry():
    raw = inputs(lab_root(), {INDEX: PIN})[INDEX]
    return {ROOT + name: pin for pin, name in (line.split() for line in raw.decode("ascii").splitlines())}


def pairs():
    for n in range(26, 36):
        stem = ROOT + ("compass_qemu_recursive_score27" if n == 26 else f"compass_qemu_wave{n}_vm")
        yield n, stem + ".py", stem + "_results.json"


def links(files):
    pins = registry()
    for n, src, dst in pairs():
        match = all(files.get(p) == pin for p, pin in ((INDEX, PIN), (src, pins[src]), (dst, pins[dst])))
        yield dict(path=src, target=dst, line=1, sha256=pins[dst],
                   kind=f"Wave {n} tape " + ("pinned" if match else "drift"))


def check(wave, source, data):
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "_wrap_packet"]
    seeds = {}
    for call in calls:
        opcode, seed = map(ast.literal_eval, call.args[:2])
        if type(opcode) is not int or opcode in seeds:
            raise ValueError("Duplicate or invalid packet")
        seeds[opcode] = seed
    expected = {1, 2} if wave == 27 else {1, 2, 3}
    if seeds.keys() != expected:
        raise ValueError("Incomplete packet set")
    for op, seed in seeds.items():
        prefix = f"boot{op}_op{op}_" if wave >= 28 else f"op{op}_"
        row, = (v for k, v in data.items() if k.startswith(prefix))
        if wave >= 28 and (type(row["meta"]["tape_seed"]) is not int or row["meta"]["tape_seed"] != seed):
            raise ValueError("Saved packet seed mismatch")
        record = row["boot"] if wave >= 31 else row
        if record["tape_sha256"] != expected_tape_sha(seed):
            raise ValueError("Saved tape digest mismatch")
        if (wave < 28 or wave >= 31) and record["tape_restored"] is not True:
            raise ValueError("Missing restoration verdict")
    return len(seeds)


def verify():
    pins = registry()
    raw = inputs(lab_root(), pins)
    total = sum(check(n, raw[src], decode(raw[dst])) for n, src, dst in pairs())
    if registry() != pins or inputs(lab_root(), pins) != raw:
        raise ValueError("Tape inputs changed")
    return total


if __name__ == "__main__":
    print(f"{verify()} tape digests matched. No VM or experiment ran.")
