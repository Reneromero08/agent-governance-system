"""Optional NE15 wire binding for the V15.1 modular kernel.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: V15.1 hardening
CORE_TARGET: separately addressed NEO vectors and verified receipts
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: up to 3072 words out of 4096, no bus writes
TAPE-NATIVE LOOP: project, read emitted words, undo and verify closure
REPRO: python -B -W error audit_v15_1/regression.py
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import hashlib
import os
from pathlib import Path
import struct
import subprocess
from types import ModuleType


CORE = Path(__file__).resolve().parent
AGS = CORE.parents[7]
NEO = Path(os.environ.get("NEO_ROOT", AGS.parent / "Neo3000"))
NEO_PIN = "1d9be426b0fd09cad2814a1c1a32d56fa232b0fa"
HELPER_PIN = "46d75a34f2552c53f7ed4d8327ac8edf92df995a"
ROOT = "tools/qwen35-small-probe/qtape/holo/v15"
TRANSPORT = {55: 155, 57: 157, 58: 158}
RECEIPT = {v: k for k, v in TRANSPORT.items()}
NAMES = {155: "NE15_GUARD", 157: "NE15_PROJECT", 158: "NE15_VOTE"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_bytes(repo, revision, path):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", repo,
                                    "show", f"{revision}:{path}"])


def pinned(name, digest):
    raw = git_bytes(NEO, NEO_PIN, f"{ROOT}/{name}")
    if sha(raw) != digest:
        raise ValueError(f"NE15 pin mismatch for {name}")
    return raw


def wire_module():
    raw = pinned("wire.py", "dcf1a7a6855e5516330786391f646df8c03d83717bb61d1fb0c0d6a34245124f")
    module = ModuleType("neo_pinned_wire")
    exec(compile(raw, "neo_pinned_wire.py", "exec"), module.__dict__)
    return module


def build(h, stock):
    """Link into the caller's fresh build directory. No source overlays or checkout."""
    path = stock["elf_path"].parent
    elf, obj = path / "mixed.elf", path / "neo_external.o"
    if elf.exists() or obj.exists():
        raise FileExistsError("Use a fresh managed build directory")
    source = git_bytes(AGS, HELPER_PIN, (CORE / "plugin_taskholo_commonsense.c").relative_to(AGS))
    helper = b"\n".join(source.splitlines()[47:64]) + b"\n"
    if sha(helper) != "7d363e89d46ce956c44783a1a6327add6b79cad6114769c7cdb7459ac3b50091":
        raise ValueError("Vote helper differs")
    vector = pinned("vector.c", "ea3bb2bc7f34b6d56311cc48f7921de11bba4004195af627dd2640a3288eeeac")
    adapter = (CORE / "neo_v15_adapter.h").read_bytes()
    unit = b'#include "holo_v11_abi.h"\n' + helper + vector + b"\n" + adapter
    cc = ["gcc", *h.CFLAGS_V151]
    subprocess.run([*cc, "-I", CORE, "-x", "c", "-c", "-", "-o", obj], input=unit, check=True)
    objects = [path / Path(k).with_suffix(".o") for k in stock["source_sha256"] if k.endswith(".c")]
    subprocess.run([*cc, "-T", path / "link_v151.ld", path / "multiboot_v151.o",
                    *objects, obj, "-o", elf], check=True)
    if subprocess.check_output(["nm", "-u", elf]).strip():
        raise RuntimeError("Unresolved external module symbols")
    h.audit_instructions(elf)
    return {"elf_path": elf, "elf_sha256": sha(elf.read_bytes()), "unit_sha256": sha(unit),
            "neo_revision": NEO_PIN, "helper_revision": HELPER_PIN}


def packet(op, data, seed):
    return struct.pack("<8s4I32s2I", b"HOLO140", 1, TRANSPORT[op], 0, len(data),
                       hashlib.sha256(data).digest(), seed, 0) + data


def connect(h, mixed, native_registry, wire):
    """Adapt transport IDs only. Reuse the pinned row-by-row numerical checks."""
    elf = mixed["elf_path"]
    if sha(elf.read_bytes()) != mixed["elf_sha256"]:
        raise ValueError("Unexpected mixed image")
    reg = h.run_kvm_checked(elf, 42, b"", 17, "ne15_registry")["data"]
    names = {m["op"]: m for m in reg["modules"]}
    if (len(names) != reg["n_registered_modules"] or reg["stage_commit_version"] != 1
            or len(names) != len(native_registry) + len(RECEIPT)
            or reg["modules"][:len(native_registry)] != native_registry):
        raise ValueError("Native registry changed")
    for transport, logical in RECEIPT.items():
        m = names[transport]
        if m != dict(op=transport, name=NAMES[transport], lo=0, hi=3071, sc=3072, br=0, bw=0,
                     cp=0, receipt_op=logical, payload_sha256=True, full_tape=True):
            raise ValueError(f"Transport contract mismatch for {transport}")

    class Transport:
        def __init__(self):
            self.calls = []

        def boot(self, op, data, seed):
            raw = packet(op, data, seed)
            name = f"ne15_{TRANSPORT[op]}_{len(self.calls)}"
            result = h.run_kvm_raw_pkt(elf, raw, name)
            msg = result["data"]
            if (result["stages"] or msg["opcode"] != op or msg["initrd_sha256"] != sha(raw)
                    or not msg["tape_restored_exact"]):
                raise ValueError("Wrong NE15 receipt")
            self.calls.append((TRANSPORT[op], data, seed))
            return (msg,), sha(raw)

    class Link(wire.Link):
        def __init__(self):
            self.rig = Transport()
            self.history = []
            self.registry = reg["initrd_sha256"]

    return Link()
