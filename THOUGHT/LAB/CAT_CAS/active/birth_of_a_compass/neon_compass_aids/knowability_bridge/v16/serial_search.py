"""Tune guest COM1 writes on the selected V16 stage implementation.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: lower serial receipt cost without losing a single output byte
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words and the existing guest COM1 FIFO
TAPE-NATIVE LOOP: verify the same sequence, restore and transmit exact receipts
REPRO: python -B -W error v16/serial_search.py with managed TMPDIR
HARDWARE DEPENDENCY: QEMU/KVM with x86 TSC for measurement
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

import stage_search as st
from stage_search import h, HERE, bs, sha

STAGE = json.loads((HERE/"stage_verification.json").read_text())
BURSTS = ("byte", "4", "8", "16")


def compile_uart(dest, burst):
    dest.mkdir()
    obj = dest/"v11_legacy_ops.o"
    subprocess.run(["gcc", *h.CFLAGS_V151, "-I", h.V11_DIR, f"-DV16_BURST={int(burst)}",
                    "-c", HERE/"serial_guest.c", "-o", obj], check=True)
    return obj


def build(run, base, burst):
    """Create the unmetered kernel without touching any V15.1 objects."""
    native = st.build_single(run, base, STAGE["method"])
    if sha(native.read_bytes()) != STAGE["images"]["native"]:
        raise ValueError("Stage baseline changed")
    if burst == "byte":
        return native
    root = run/("burst_"+burst)
    compile_uart(root, burst)
    return st.link(run, base["source_sha256"], native.parent/"v11_core_registry.o",
                   root/"guest.elf", overrides=root)


def compare_wall(images, n):
    """Match even the packet tag and seed. Time packing, boot, collection and verification."""
    seed = 0x16AF0000+n
    jobs = bs.fixtures(seed, True)
    body = bs.pipeline([(57, data) for data in jobs])
    order = ("byte", "burst") if n%2 == 0 else ("burst", "byte")
    times, digests = {}, set()
    for name in order:
        tag = f"wall_{name}_{n}"
        start = time.perf_counter_ns()
        pkt, digest, header = h.pack_holo_pkt(18, body, seed, f"wall_{n}")
        res = h.run_kvm_raw_pkt(images[name], pkt, tag)
        h.verify_receipt(res, pkt, 18, seed, header)
        times[name] = time.perf_counter_ns()-start
        raw = (h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        digests.add(sha(raw))
    if len(digests) != 1:
        raise ValueError("Raw serial output differs on unmetered pass")
    print("wall", n, times, flush=True)
    return dict(seed=seed, order=order, wall_ns=times, serial_bytes=len(raw),
                packet_sha256=digest, serial_sha256=digests.pop(), speedup=times["byte"]/times["burst"])


def search(run, base):
    parent = st.build_single(run, base, STAGE["method"], True)
    expected = json.loads((HERE/"stage_receipt.json").read_text())["metered_sha256"][STAGE["method"]]
    if sha(parent.read_bytes()) != expected:
        raise ValueError("Metered baseline mismatch")
    images = {"byte": parent}
    for name in BURSTS[1:]:
        dest = run/("burst_"+name)
        compile_uart(dest, name)
        images[name] = st.link(run, base["source_sha256"], parent.parent/"v11_core_registry.o",
                               dest/"metered.elf", overrides=dest)
    trials = [st.matched(run, images, 101+i, BURSTS[i:]+BURSTS[:i], False) for i in range(4)]

    def ratios(tests, name):
        pairs = []
        for test in tests:
            a = st.medians(test["samples"]["byte"])
            b = st.medians(test["samples"][name])
            pairs.append(a[2]/b[2])
        return pairs

    scores = {k:statistics.median(ratios(trials, k)) for k in images}
    best = max(scores, key=scores.get)
    with (run/"uart_choice.json").open("x") as f:
        json.dump(dict(scores=scores, best=best), f)
    if best == "byte":
        raise RuntimeError("All bursts lost to original byte output")
    held = [st.matched(run, images, 201+i, ("byte",best) if i%2==0 else (best,"byte"), True)
            for i in range(6)]
    raw = st.build_single(run, base, STAGE["method"])
    if sha(raw.read_bytes()) != STAGE["images"]["native"]:
        raise ValueError("Unmetered baseline mismatch")
    dest = images[best].parent
    elf = st.link(run, base["source_sha256"], raw.parent/"v11_core_registry.o",
                  dest/"guest.elf", overrides=dest)
    wall = [compare_wall({"byte":raw, "burst":elf}, i) for i in range(6)]
    ticks = ratios(held, best)
    gains = [t["speedup"] for t in wall]
    accepted = all(statistics.median(values) > 1.10 and sum(x > 1 for x in values) >= 5
                   for values in (ticks, gains))
    return dict(winner=best, passed_timing=accepted, stage=STAGE["method"], scores=scores,
                measured_stage="8 verified OP57 leaves per boot, TSC ticks including UART",
                measured_wall="16 verified OP57 leaves per boot, host ns including verification",
                tuning=trials, held=held, wall=wall, held_stage_speedups=ticks,
                median_stage_speedup=statistics.median(ticks), median_wall_speedup=statistics.median(gains),
                parent_sha256=sha(raw.read_bytes()), guest_sha256=sha(elf.read_bytes()),
                sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), HERE/"serial_guest.c",
                         Path(st.__file__), HERE/"stage_verification.json", h.V11_DIR/"v11_legacy_ops.c"]})


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--build", action="store_true", help="Build the verified winner for use")
    opt = args.parse_args()
    run = h.prepare_run()
    print("UART workspace", run, flush=True)
    base = h.compile_vm_v151(run)
    if opt.build:
        final = json.loads((HERE/"serial_verification.json").read_text())
        elf = build(run, base, final["burst"])
        if sha(elf.read_bytes()) != final["images"]["native"]:
            raise ValueError("Rebuilt image changed")
        print(f"Verified V16 image {elf}")
        return
    result = search(run, base)
    with (run/"serial_search.json").open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    print("UART winner", result["winner"], result["median_stage_speedup"],
          result["median_wall_speedup"], result["passed_timing"])


if __name__ == "__main__":
    main()
