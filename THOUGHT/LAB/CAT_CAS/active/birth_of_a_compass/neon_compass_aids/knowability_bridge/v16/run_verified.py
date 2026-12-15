"""Run independent N571 jobs through an unmetered, verified V16 image.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: deliver all checked answers only when the complete batch succeeds
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words, 4000 work words inside OP18
TAPE-NATIVE LOOP: select, recover, undo, verify the chain and independently check diagnostics
REPRO: python -B -W error v16/run_verified.py --demo with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import argparse
import json
import os
from pathlib import Path
import time

import frontier
from check_dispatch import selected, verified_batch
from gram_search import bs, h, HERE, SERIAL, sha, uart


def load_jobs(paths, demo):
    if demo:
        d = bs.gf.diag
        return [d.fixture(d.B, d.A, expose=True), bs.gf.coupled(),
                *bs.fixtures(0xB57C1000, True)[:15]]
    out = []
    for path in paths:
        if not path.is_file() or path.stat().st_size != 5984:
            raise ValueError(f"Expected one 5984-byte N571 payload at {path}")
        data = path.read_bytes()
        if len(data) != 5984 or data[:4] != b"N571":
            raise ValueError(f"Wrong N571 header or payload length at {path}")
        out.append(data)
    return out


def image(run, method, existing):
    if existing is not None:
        elf = existing.resolve(strict=True)
        if not elf.is_file() or not elf.is_relative_to(run.parent):
            raise ValueError("A reused image must be in the same managed Scratch allocation")
    else:
        base = h.compile_vm_v151(run)
        if method == "serial":
            elf = uart.build(run, base, SERIAL["burst"])
        else:
            _, elf, _ = selected(run, base)
    receipt = json.loads((HERE/(method+"_verification.json")).read_text())
    if sha(elf.read_bytes()) != receipt["images"]["native"]:
        raise ValueError(f"Unverified {method} build")
    return elf


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inputs", nargs="*", type=Path, help="One 5984-byte N571 payload per file")
    p.add_argument("--demo", action="store_true", help="Exercise a full group and a singleton")
    p.add_argument("--method", choices=("serial","dispatch"), default="serial")
    p.add_argument("--elf", type=Path, help="Reuse a verified image in this allocation")
    p.add_argument("--seed", type=lambda s:int(s,0), default=0xB57C1000)
    args = p.parse_args()
    if args.demo == bool(args.inputs):
        p.error("Supply N571 files or choose --demo")
    if not 0 <= args.seed < 2**32:
        p.error("Expected a 32-bit unsigned seed")
    if frontier.report() != json.loads((HERE/"frontier.json").read_text()):
        raise ValueError("Evidence changed, revalidate first")
    payloads = load_jobs(args.inputs, args.demo)
    run = h.prepare_run()
    start = time.perf_counter_ns()
    elf = image(run, args.method, args.elf)
    ready = time.perf_counter_ns()
    replies = verified_batch(elf, payloads, args.seed, "v16", SERIAL["width"])
    done = time.perf_counter_ns()
    if args.demo:
        controls = json.loads((frontier.AUDIT/"guarded_feedback_receipt.json").read_text())["tests"]
        for i, case in enumerate(("B_True", "coupled")):
            if replies[i]["guarded_feedback"] != controls[case]["guard"]:
                raise ValueError(f"Demo disagrees with {case}")
    boots = sorted((run/"boots").glob("*.holo.bin"))
    if len(boots) != (len(payloads)+SERIAL["width"]-1)//SERIAL["width"]:
        raise ValueError("Unexpected number of packets")
    report = dict(method=args.method, seed=args.seed, elf_sha256=sha(elf.read_bytes()),
                  input_sha256=[sha(data) for data in payloads], results=replies,
                  build_or_reuse_ns=ready-start, run_and_check_ns=done-ready,
                  packet_serial={path.name:[sha(path.read_bytes()),sha(path.with_suffix("").with_suffix(
                      ".serial.txt").read_bytes())] for path in boots})
    # Keep partial output private under a different name until serialization completes.
    pending = run/"pending.json"
    with pending.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.rename(pending, run/"verified.json")
    print(f"PASS {len(replies)} verified jobs in {len(boots)} boot(s)", run/"verified.json")


if __name__ == "__main__":
    main()
