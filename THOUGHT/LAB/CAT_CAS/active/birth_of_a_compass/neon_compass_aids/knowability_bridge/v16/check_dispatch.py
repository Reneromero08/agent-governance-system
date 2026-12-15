"""Replay the selected arithmetic build and time full verified packets.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve observer-visible behavior and verify diagnostic values
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, 8 bus words, 88 reserved words
TAPE-NATIVE LOOP: restore each child, seal the chain, verify outer state and answers
REPRO: python -B -W error v16/check_dispatch.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import struct
import time

import check_stage as gate
import gram_dispatch as dispatch
from gram_search import bs, CONTROL, h, HERE, jobs, link, PLUGIN, SERIAL, sha, uart, verify_dpr

r = bs.gf.r


def verified_batch(elf, payloads, seed, tag, width=16):
    results = bs.batch(elf, payloads, width, seed, tag)
    for msg, payload in zip(results, payloads, strict=True):
        verify_dpr(payload, msg)
    return results


def faults(mode):
    """Apply the three existing OP57 regression controls to the specialized object."""
    def apply(code):
        if mode == "inverse":
            statement = r.INVERSES[57]
            assert code.count(statement) == 1
            return code.replace(statement, "do { if (0) "+statement+" } while (0);")
        if mode == "contract":
            old, new = r.CONTRACT_CONTROLS[57]
            assert code.count(old) == 2
            return code.replace(old, new)
        assert mode == "suppress"
        pattern = re.compile(r"\btape\[[^\]\n]+\]\s*(?:[+\-^]?=(?!=))[^;\n]+;")
        code, n = pattern.subn(r"do { if (0) { \g<0> } } while (0);", code)
        assert n >= 2
        return code
    return apply


def images(run, base, native, method):
    result = {"native":native}
    obj = run/("stage_"+SERIAL["stage"])/"v11_core_registry.o"
    for name in ("compat", "ne15", "inverse", "suppress", "contract"):
        overrides = native.parent
        if name in ("contract", "inverse", "suppress"):
            overrides = native.parent/name
            overrides.mkdir()
            for p in (run/name).glob("*.o"):
                if p.name != Path(PLUGIN).with_suffix(".o").name:
                    os.link(p, overrides/p.name)
            os.link(native.parent/"v11_legacy_ops.o", overrides/"v11_legacy_ops.o")
            dispatch.object_file(overrides, method, fault=faults(name))
        result[name] = link(run, base["source_sha256"], obj, native.parent/(name+".elf"),
                            overrides=overrides, mixed=name=="ne15", compat=name=="compat")
    return result


def threshold(seed):
    output = []
    for payload, nnz in zip(jobs(seed, "edge", True), (0,1,127,128,129,130,512,1024), strict=True):
        buf = bytearray(payload)
        for off, scale in ((16, 128), (2064, 32767)):
            a = [0]*1024
            for j in range(nnz):
                a[(j*53+13)%1024] = -scale-1 if j%3 else scale
            struct.pack_into("<1024h", buf, off, *a)
        buf[-32:] = bytes.fromhex(sha(buf[16:2064]))
        output.append(bytes(buf))
    return output


def compare(root, parent, native, trial, shape):
    seed = 0xD160C000 + trial + {"sparse":0, "dense":16, "threshold":32}[shape]
    group = threshold(seed) if shape == "threshold" else jobs(seed, shape, True)
    tag = f"paired_{seed}"
    order = ("parent", "candidate") if trial%2==0 else ("candidate", "parent")
    elapsed, serial = {}, set()
    for name in order:
        elf = parent if name == "parent" else native
        h.SCRATCH = root/name
        start = time.perf_counter_ns()
        results = verified_batch(elf, group, seed, tag)
        elapsed[name] = time.perf_counter_ns()-start
        raw = (h.SCRATCH/"boots"/(tag+"_0.serial.txt")).read_bytes()
        serial.add(sha(raw))
        if shape == "threshold":
            for payload, msg in zip(group, results, strict=True):
                for field in ("low_rank_dpr_q8", "full_rank_dpr_q8"):
                    bad = msg["dpr_kernel_recomputed"].copy()
                    bad[field] ^= 1
                    try:
                        verify_dpr(payload, {**msg, "dpr_kernel_recomputed":bad})
                    except ValueError:
                        continue
                    raise AssertionError(f"Undetected corruption in {field}")
    if len(serial) != 1:
        raise ValueError("Unmetered serial output changed")
    return dict(seed=seed, shape=shape, order=order, wall_ns=elapsed, serial_sha256=serial.pop(),
                payload_sha256=sha(b"".join(group)), ratio=elapsed["parent"]/elapsed["candidate"])


def selected(run, base):
    choices = json.loads((HERE/"dispatch_receipt.json").read_text())
    if not choices["accepted"]:
        raise ValueError("Arithmetic selection failed")
    parent = uart.build(run, base, SERIAL["burst"])
    method = choices["winner"]
    elf = dispatch.build(run, base, parent, method)
    if sha(elf.read_bytes()) != choices["guest_sha256"]:
        raise ValueError("Wrong arithmetic build")
    return parent, elf, method


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--reference", type=Path)
    options.add_argument("--build", action="store_true", help="Rebuild verified arithmetic candidate only")
    args = options.parse_args()
    if args.build:
        run = h.prepare_run()
        parent, elf, method = selected(run, h.compile_vm_v151(run))
        pinned = json.loads((HERE/"dispatch_verification.json").read_text())
        if sha(elf.read_bytes()) != pinned["images"]["native"]:
            raise ValueError("Unexpected verified image")
        print("Verified arithmetic build", elf)
        return
    if args.reference:
        ref = args.reference.resolve(strict=True)
        if ref.parent != Path(os.environ["TMPDIR"]).resolve(strict=True):
            raise ValueError("Reference must be in the current managed allocation")
        gate.manifest(ref)
        run = h.prepare_run()
        base = h.compile_vm_v151(run)
        r.neo.build(h, base)
        for key in ("contract", "inverse", "suppress"):
            r.control_image(run, base, key)
    else:
        run, base, _ = r.run_suite()
        ref = run
        gate.manifest(ref)
    print("Arithmetic verification workspace", run, flush=True)
    for name, digest in CONTROL["images"].items():
        if sha((run/name).read_bytes()) != digest:
            raise ValueError(f"Baseline changed at {name}")
    parent, elf, method = selected(run, base)
    variants = images(run, base, elf, method)
    replay = gate.replay(ref, elf.parent/"replay", variants)
    h.SCRATCH = elf.parent/"guard"
    observed = bs.gf.exercise(elf)
    control = json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_text())
    assert all(observed[k] == control[k] for k in observed)
    for name, expected in control["packet_serial"].items():
        assert [sha((h.SCRATCH/"boots"/(name+s)).read_bytes()) for s in
                (".holo.bin", ".serial.txt")] == expected
    print("PASS", replay["matched"], "+", len(control["packet_serial"]), flush=True)
    root = elf.parent/"trials"
    held = [compare(root, parent, elf, i, shape) for i in range(6) for shape in ("sparse","dense")]
    edge = compare(root, parent, elf, 0, "threshold")
    ratios = {shape:statistics.median(v["ratio"] for v in held if v["shape"] == shape)
              for shape in ("sparse", "dense")}
    record = dict(regression=replay, guarded=len(control["packet_serial"]), threshold=edge, held=held,
                  jobs_per_packet=8, median_paired_speedup=ratios, method=method,
                  images={name:sha(path.read_bytes()) for name,path in variants.items()},
                  sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), Path(gate.__file__),
                           Path(dispatch.__file__), HERE/"dispatch_receipt.json", Path(r.__file__)]})
    with (run/"dispatch_verification.json").open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Verified", method, ratios, flush=True)


if __name__ == "__main__":
    main()
