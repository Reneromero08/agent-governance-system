"""Verify the integrated fixed-model queue and exact refusal positions on the wire.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test every guard mask and replay the maximum queue against independent fixed-point arithmetic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_queue.py --build FOLDER
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
import struct
from time import perf_counter_ns as now

import v16_build as v
from v16_build import fixed as f, h, require, digest, guest, read


def check(folder, paths, data):
    require(data["profile"] == "standard", "The maximum queue requires the standard memory layout")
    dest = v.new_folder(folder, "queue")
    elf = paths["native"]
    launch = f.byte_launcher(h, dest)
    cases, refused = [], {}

    def boot(pkt, name):
        require(len(pkt) + 1048576 < data["images"]["native"]["to_tape"], "Input overlaps tape")
        start = now()
        rc, raw = launch(elf, pkt, name, timeout_s=180)
        middle = now()
        require(rc == 1, "Queue exit " + name)
        answer = f.fixed_oracle.verify(pkt, raw, f.ORACLE["block"])
        end = now()
        cases.append(dict(name=name, packet=digest(pkt), frame=digest(raw), guest_wall_ns=middle-start,
                          verify_ns=end-middle, **answer))
        return cases[-1]

    for mask in range(16):
        name = f"mask_{mask}"
        result = boot(f.patterned(mask, 0xffff0000+mask), name)
        require(result["masks"][mask] == 8 and result["frame"] == read("check_fixed")["positive"][name]["frame"],
                "Guard mask result " + name)
    boot(f.raw_overflow(), "mixed_range")
    main = f.pivoted(0x618bc, 4)
    for name, bad, done in f.malformed(main):
        if len(bad) != len(main):
            bad = bad[:20] + struct.pack("<I", len(bad)-64) + bad[24:]
        rc, answer = launch(elf, bad, "invalid_" + name)
        require(rc == 1 and len(answer) == 8+49*done and answer[:4] == b"C611" and answer[-4:] == b"FAIL",
                "Wrong refusal position " + name)
        refused[name] = dict(done=done, reason=f.expect_refusal(f.fixed_oracle.verify, bad, answer),
                             packet=digest(bad), frame=digest(answer))
    rc, raw = launch(elf, main[:16]+bytes(4)+main[20:], "flags0")
    require(rc == 3 and b'"tape_initialized":false' in raw, "Invalid flags accepted")
    for outer, encode in ((18, guest.gate.r.pipeline), (44, guest.gate.r.route)):
        pkt = f.op.packet(outer, encode([(61, main[64:]), (42, b"")]), 0x618bc, "nested")
        rc, raw = launch(elf, pkt, f"nested_{outer}")
        require(rc == 1 and b"standalone_only" in raw and b'"leaf_refused":true' in raw
                and b'"opcode":42,' not in raw and b"C611" not in raw, "Nested OP61")
    for i in range(6):
        boot(f.pivoted(0x61aa00+i, 256), f"pivot_{i}")
    print("PASS guard masks, pivot checks and refusals", flush=True)
    model = f.SEARCH["scale"]
    result = boot(f.fixed_wire.fixture(model["seed"], f.fixed_wire.MAX_JOBS), "maximum")
    require(result["frame"] == model["wire"] and result["count"] == 16384, "Maximum queue mismatch")
    require(len(cases) == 24 and len(refused) == 15, "Queue coverage")
    report = dict(image=data["images"]["native"]["sha256"], positive=cases, rejected=refused,
                  invalid_header=1, nested=2, boots=len(cases)+len(refused)+3)
    guest.save(dest / "queue.json", report)
    print("PASS", result["count"], "fixed-model jobs", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    check(*v.open_build(v.release_ref.workspace(), parser.parse_args().build))
