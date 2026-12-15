"""Select an OP18 width for independent, bus-free N571 requests.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verified end-to-end throughput with unmodified guest checks
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 dirty words including the eight-slot bus
TAPE-NATIVE LOOP: perturb, read, undo, check stage and outer restoration
REPRO: python -B -W error v16/batch_search.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

from pathlib import Path
import json
import random
import statistics
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audit_v15_1"))
import guarded_feedback as gf
from regression import h, pipeline, sha

WIDTHS = (1, 2, 4, 8, 16)
# Packet, stage and tape bindings are checked by verify_receipt. These vary
# by construction between full 4096-word calls and 4000-word inner calls.
ENVELOPE = {"initrd_bytes", "initrd_sha256", "holo_json_sha256", "tape_bytes",
            "sha_tape_before", "sha_tape_after"}


def batch(elf, jobs, width, seed, name, core_id=0):
    """Verify every invocation. Commit a result list only after all groups pass."""
    if width not in WIDTHS or not jobs:
        raise ValueError("Choose a supported width and at least one job")
    answers = []
    for offset in range(0, len(jobs), width):
        group = jobs[offset:offset+width]
        tag = f"{name}_{offset}"
        if len(group) == 1:
            record = h.run_kvm_checked(elf, 57, group[0], seed, tag, core_id)
            answers.append(record["data"])
        else:
            body = pipeline([(57, data) for data in group])
            record = h.run_kvm_checked(elf, 18, body, seed, tag, core_id)
            if any(bus != [0]*8 for bus in record["data"]["stage_bus_snapshots"]):
                raise ValueError("Unexpected bus effect")
            answers.extend(record["stages"])
    if len(answers) != len(jobs):
        raise ValueError("Incomplete batch")
    return answers


def fixtures(seed, held_out):
    """Tuning uses diagonal inputs. Validation uses new coupled, signed maps."""
    rng = random.Random(seed)
    cases = []
    for j in range(16):
        if held_out:
            p = bytearray(gf.coupled())
            # Route a different omitted input to a retained direction. The
            # matching factor map remains the same fixed rank-six projection.
            struct.pack_into("<h", p, 16+2*(32*7+8+j), rng.choice([-2048, -1500, 780, 1068]))
            struct.pack_into("<h", p, 16+2*(32*3+2), rng.randint(-4080, 4080))
            p[-32:] = bytes.fromhex(sha(p[16:2064]))
        else:
            p = bytearray(gf.diag.fixture(rng.choice([gf.diag.A, gf.diag.B, gf.diag.C]), gf.diag.A))
        struct.pack_into("<128h", p, 4880, *(rng.randint(-4096, 4096) for _ in range(128)))
        cases.append(bytes(p))
    assert len(set(cases)) == len(cases)
    return cases


def compare(elf, n, held_out, widths):
    seed = 0x57BF0000 + (0x1000 if held_out else 0) + n
    jobs = fixtures(seed, held_out)
    rows = []
    for width in widths:
        tag = f"{'held' if held_out else 'tune'}_{n}_{width}"
        start = time.perf_counter_ns()
        replies = batch(elf, jobs, width, seed, tag)
        elapsed = time.perf_counter_ns() - start
        semantic = [{k:v for k, v in msg.items() if k not in ENVELOPE} for msg in replies]
        digest = sha(json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode())
        files = list((h.SCRATCH/"boots").glob(tag+"_*.serial.txt"))
        assert len(files) == len(jobs)//width
        rows.append(dict(width=width, boots=len(files), wall_ns=elapsed, jobs=len(jobs),
                         receipt_bytes=sum(f.stat().st_size for f in files), answer_sha256=digest))
    if len({row["answer_sha256"] for row in rows}) != 1:
        raise ValueError("Batched output differs from independent calls")
    print("held" if held_out else "tune", n, [(v["width"], round(v["wall_ns"]/1e9, 3)) for v in rows],
          flush=True)
    return dict(seed=seed, workload_sha256=sha(b"".join(jobs)), rows=rows)


def timings(trial):
    return {row["width"]:row["wall_ns"] for row in trial["rows"]}


def main():
    run = h.prepare_run()
    print(f"Search workspace {run}", flush=True)
    build = h.compile_vm_v151(run)
    elf = build["elf_path"]
    reference = json.loads((HERE.parent/"audit_v15_1/guarded_regression_receipt.json").read_text())
    if build["elf_sha256"] != reference["build"]:
        raise ValueError("Revalidate the guest on the regression suite before timing")
    # Rotate the first width and reverse the middle pass. Do not select on held-out times.
    trials = [compare(elf, 0, False, WIDTHS), compare(elf, 1, False, WIDTHS[::-1]),
              compare(elf, 2, False, WIDTHS[2:]+WIDTHS[:2])]
    med = {w:statistics.median(timings(t)[w] for t in trials) for w in WIDTHS}
    winner = min(w for w in WIDTHS if med[w] <= 1.05*min(med.values()))
    with (run/"selection.json").open("x") as f:
        json.dump(dict(medians=med, width=winner), f)
    held = [compare(elf, i, True, ((winner, 1) if i%2 else (1, winner)) if winner!=1 else (1,))
            for i in range(6)]
    ratios = [timings(t)[1]/timings(t)[winner] for t in held]
    speedup = statistics.median(ratios)
    accepted = speedup >= 1.10 and sum(ratio > 1 for ratio in ratios) >= 5
    report = dict(metric="16 verified jobs, serial wall time including boot, transport and host checks",
                  parent="guarded OP57, same guest and CPU, width 1", guest_sha256=build["elf_sha256"],
                  script_sha256=sha(Path(__file__).read_bytes()), cpu=0, train=trials, held=held,
                  selected_width=winner, median_paired_speedup=speedup, individual_ratios=ratios,
                  accepted=accepted, deployed_width=winner if accepted else 1,
                  total_boots=sum(v["boots"] for t in trials+held for v in t["rows"]))
    dest = run/"batch_search.json"
    with dest.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("PASS", report["total_boots"], "boots", winner, speedup, accepted, dest)


if __name__ == "__main__":
    main()
