"""Validate the V16 transport and measure the combined effect on new jobs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: exact replay and paired verification of the selected implementation
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words and one 16 KiB router snapshot
TAPE-NATIVE LOOP: run both paths, compare selected state, undo, check bytes
REPRO: python -B -W error v16/check_serial.py with managed TMPDIR
HARDWARE DEPENDENCY: QEMU/KVM
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import check_stage as gate
import serial_search as uart
from stage_search import bs, CONTROL, h, HERE, link, sha

r = bs.gf.r


def combined(original, winner, trial, width):
    seed = 0xD16E0000+trial
    jobs = bs.fixtures(seed, True)
    variants = {"individual":(original, 1), "combined":(winner, width)}
    order = list(variants)
    if trial%2:
        order.reverse()
    elapsed = {}
    record = None
    for name in order:
        elf, group = variants[name]
        start = time.perf_counter_ns()
        answers = bs.batch(elf, jobs, group, seed, f"combined_{trial}_{name}")
        elapsed[name] = time.perf_counter_ns()-start
        semantic = [{k:v for k, v in msg.items() if k not in bs.ENVELOPE} for msg in answers]
        digest = sha(json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode())
        if record is not None and record != digest:
            raise ValueError("Combined implementation changed results")
        record = digest
    ratio = elapsed["individual"]/elapsed["combined"]
    print("combined", trial, elapsed, ratio, flush=True)
    return dict(seed=seed, order=order, wall_ns=elapsed, answer_sha256=record,
                workload_sha256=sha(b"".join(jobs)), speedup=ratio)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, help="Existing 222-boot control under the same managed TMPDIR")
    old = p.parse_args().reference
    choice = json.loads((HERE/"serial_receipt.json").read_text())
    if not choice["passed_timing"]:
        raise ValueError("Serial change failed selection")
    if old:
        ref = old.resolve(strict=True)
        if ref.parent != Path(os.environ["TMPDIR"]).resolve(strict=True):
            raise ValueError("Reference must be in this allocation")
        gate.manifest(ref)
        run = h.prepare_run()
        base = h.compile_vm_v151(run)
        r.neo.build(h, base)
        for name in ("contract", "inverse", "suppress"):
            r.control_image(run, base, name)
    else:
        run, base, _ = r.run_suite()
        ref = run
        gate.manifest(ref)
    print("Combined verification workspace", run, flush=True)
    for name, expected in CONTROL["images"].items():
        if sha((run/name).read_bytes()) != expected:
            raise ValueError(f"Unexpected control build for {name}")
    elf = uart.build(run, base, choice["winner"])
    if sha(elf.read_bytes()) != choice["guest_sha256"]:
        raise ValueError("Unmetered image differs from selection")
    folder = elf.parent
    obj = run/("stage_"+choice["stage"])/"v11_core_registry.o"
    images = {"native":elf}
    for key in ("compat", "ne15", "inverse", "suppress", "contract"):
        overrides = folder
        if key in {"inverse", "suppress", "contract"}:
            overrides = run/key
            # This links an object inside the fresh build, never a reference input.
            os.link(folder/"v11_legacy_ops.o", overrides/"v11_legacy_ops.o")
        images[key] = link(run, base["source_sha256"], obj, folder/(key+".elf"),
                           compat=key=="compat", mixed=key=="ne15", overrides=overrides)
    replay = gate.replay(ref, folder/"replay", images)
    h.SCRATCH = folder/"guard"
    observed = bs.gf.exercise(elf)
    control = json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_text())
    assert all(observed[k] == control[k] for k in observed)
    for name, expected in control["packet_serial"].items():
        assert [sha((h.SCRATCH/"boots"/(name+s)).read_bytes()) for s in
                (".holo.bin", ".serial.txt")] == expected
    print("PASS", replay["matched"], "+", len(control["packet_serial"]), flush=True)
    h.SCRATCH = folder/"combined"
    width = json.loads((HERE/"batch_receipt.json").read_text())["deployed_width"]
    held = [combined(base["elf_path"], elf, i, width) for i in range(6)]
    ratio = statistics.median(row["speedup"] for row in held)
    report = dict(regression=replay, guarded=len(control["packet_serial"]), held=held,
                  baseline=CONTROL["build"], burst=choice["winner"], stage=choice["stage"],
                  width=width, jobs_per_trial=16, median_paired_speedup=ratio,
                  images={k:sha(p.read_bytes()) for k,p in images.items()},
                  sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), Path(uart.__file__),
                           Path(gate.__file__), HERE/"serial_receipt.json", HERE/"batch_receipt.json"]})
    with (run/"serial_verification.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Combined median paired speedup", ratio, flush=True)


if __name__ == "__main__":
    main()
