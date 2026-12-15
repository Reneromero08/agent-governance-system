"""Check stage-local restoration and router behavior in test-only guest images.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: independently verify the exact surviving words and the decision to stop in both routers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_moment_guest.py --live
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import tempfile
from pathlib import Path

import moment_probe as probe
import release_ref
from moment_guest import gate, h, images, policy, save, pins, digest, require, POLICIES
from moment_probe import cases


def match(raw, expected):
    lines = [s for s in raw.splitlines() if s.startswith(b"V16_MR ")]
    require(len(lines) == raw.count(b"V16_MR ") == 1, "Recovery observation count")
    fields = list(map(int, lines[0].split()[1:]))
    require(len(fields) == 15 and fields[:7] == expected, f"Observer {fields[:7]} expected {expected}")
    require(all(0 <= n < 2**32 for n in fields[7:]), "Timestamp words")
    times = [(fields[i] << 32) + fields[i+1] for i in range(7, 15, 2)]
    require(min(times) > 0 and sum(times[:3]) < times[-1], "Stage tick intervals")
    return times


def observe(index, trial, elfs, bodies):
    name, op, kind, case = trial
    part = list(cases.PARTS).index(kind)
    seed = 0x61770000 + 256 * part + case
    tag = f"observe_{index}"
    pkt, pin, header = h.pack_holo_pkt(op, bodies[op], seed, f"test_{op}_{part}_{case}")
    start = cases.begin(policy.stage.cb.op.tapes(seed)[0], kind)
    end, flags = cases.expected(start, case, name, kind)
    changed = sum(start[i:i+4] != end[i:i+4] for i in range(0, len(start), 4))
    regen = name == "hybrid" and kind == "generator" and case in cases.LOST
    result = h.run_kvm_raw_pkt(elfs[name], pkt, tag, core_id=index % 4)
    raw = (h.SCRATCH / "boots" / (tag + ".serial.txt")).read_bytes()
    ticks = match(raw, [case, part, flags, changed, 0, int(name != "snapshot"), int(regen)])
    msg = result["data"]
    require(result["rc"] == 1 and [r["opcode"] for r in result["stages"]] == [55, 22]
            and msg["opcode"] == op and msg["preflight_ok"] and msg["mb_magic_ok"]
            and msg["initrd_sha256"] == pin and msg["holo_json_sha256"] == header
            and not msg["completed"] and msg["failed_opcode"] == 22
            and msg["leaf_refused"] is bool(flags & 2)
            and msg["bus_mask_violation"] is bool(flags & 8)
            and msg["stopped_on_dirty_stage" if op == 18 else "stopped_on_dirty_node"] is bool(flags & 4)
            and msg["stages_ok" if op == 18 else "nodes_executed"] == 1, "Unexpected route " + tag)
    require(msg["sha_tape_before"] == digest(start) and msg["sha_tape_after"] == digest(end)
            and msg["tape_restored_exact"] is (start == end), "Whole tape mismatch " + tag)
    bus = msg["final_bus"]
    require(bus == [0x53544552, 0, 0, 0, 0, 0, 0xf11c0001, 11]
            and msg["stage_bus_snapshots" if op == 18 else "step_bus_snapshots"] == [bus], "Bus changed")
    probe.guest.refused(result, pkt, op, seed)
    return dict(policy=name, router=op, start=kind, case=case, packet=pin, flags=flags,
                before=digest(start), after=digest(end), changed=changed, regeneration=regen,
                serial=digest(raw), ticks=ticks)


def live():
    p, run, base = release_ref.load()
    folder = p / "stage_replay"
    if not (folder / "moment_images.json").is_file():
        folder.mkdir(exist_ok=True)
        probe.guest.compile_all(folder, run, base)
    images(folder)
    out = Path(tempfile.mkdtemp(dir=folder, prefix="observed_"))
    h.SCRATCH = out
    elfs, info = probe.compile_probes(folder, run, base, out)
    steps = [(55, h.build_op55_blind_mode0_payload()[0]),
             (22, policy.stage.cs.stage.packet(22, 20).pkt[64:]), (42, b"")]
    bodies = {18: gate.r.pipeline(steps), 44: gate.r.route(steps)}
    trials = list(product(POLICIES, bodies, cases.PARTS, cases.CASES))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda item: observe(*item, elfs, bodies), enumerate(trials)))
    counts = {name: sum(r["changed"] == 0 for r in rows if r["policy"] == name) for name in POLICIES}
    require(len(rows) == 234 and counts == dict(snapshot=78, bounded=36, hybrid=48)
            and sum(r["regeneration"] for r in rows) == 14, "Incomplete panel")
    files = ("check_moment_guest.py", "moment_cases.py", "moment_probe.py", "moment_guest.py",
             "release_ref.py", "moment_restore.h", "moment_policy.py", "seed_restore.h", "meter.h")
    record = dict(scope="Instrumented OP22 after a live OP55, with OP42 as the unexecuted successor",
                  stopped=len(rows), restored=counts, bus_differences=0, host_accepted=0,
                  intervals=["entry", "check", "recovery", "stage including callback"],
                  sources=pins(files), images=info, rows=rows)
    save(out / "moment_observed.json", record)
    print("PASS", len(rows), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    live()
