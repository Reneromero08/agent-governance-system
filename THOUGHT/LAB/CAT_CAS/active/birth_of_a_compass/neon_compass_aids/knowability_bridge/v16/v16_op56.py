"""Pair the guarded V15.1 control with the V16 release. Only sibling images contain timers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure OP56 guest computation and complete host-verified runs separately
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_op56.py --build FOLDER
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
import os
from statistics import median
from time import perf_counter_ns as now

import check_live_flip as flip
import v16_build as v
from v16_build import h, require, digest, build, read, live, guest


def check(run, base, folder, paths, data):
    require(data["profile"] == "standard" and data["rollback"] == "snapshot", "Expected standard build")
    dest = v.new_folder(folder, "op56")
    pre = read("flip_preflight")
    require(pre["selected"] == flip.CHOICE == "wide_blocks", "OP56 choice changed")
    require(guest.CONTROL["full_source_sha256"][v.flip_build.NAME] == v.flip_build.R2,
            "Different OP56 baseline")

    def sibling(name, text, control=False):
        require(digest(text.encode()) == pre["inputs"][name], "OP56 input drift")
        out = dest / name
        out.mkdir()
        build.compile_unit(text, out / "plugin_wall4_gf2_probsat.o")
        if not control:
            os.link(folder / "v11_legacy_ops.o", out / "v11_legacy_ops.o")
        registry = (run if control else folder) / "v11_core_registry.o"
        return live.link(run, base["source_sha256"], registry, out / "guest.elf", overrides=out)

    h.SCRATCH = dest / "checks"
    payload = flip.fixture(0x56faca, "parity")
    failures = {}
    for name in flip.FAULTS:
        image = sibling(name, flip.plugin(flip.CHOICE, name))
        packet, _, _ = h.pack_holo_pkt(56, payload, 151, name)
        answer = h.run_kvm_raw_pkt(image, packet, name)
        msg = answer["data"]
        require(answer["rc"] == 1 and msg.get("rejected") is True
                and msg["reject_reason"] == "transition_check_failed"
                and msg["sha_tape_before"] == msg["sha_tape_after"] == h.expected_tape_sha(151), name)
        for outer, encode in ((18, guest.gate.r.pipeline), (44, guest.gate.r.route)):
            outer_reply, leaves = guest.gate.r.refused(image, outer, encode([(56, payload), (42, b"")]),
                                                       f"{name}_{outer}")
            require(outer_reply["failed_opcode"] == 56 and outer_reply["leaf_refused"]
                    and not outer_reply["completed"] and len(leaves) == 1
                    and leaves[0]["reject_reason"] == "transition_check_failed", "OP56 late completion")
        failures[name] = digest(image.read_bytes())

    builds = dict(control=base["elf_path"], release=paths["native"],
                  timed_control=sibling("timed_r2", flip.meter("r2"), True),
                  timed_release=sibling("timed_" + flip.CHOICE, flip.meter(flip.CHOICE)))
    rows = []
    for i, kind in enumerate(flip.search.MAIN):
        seed = 0x56b06200 + i
        payload = flip.fixture(seed, kind)
        order = list(builds)
        if (i // 4) % 2:
            order = order[2:] + order[:2]
        if (i // 2) % 2:
            order.reverse()
        times = {}
        reply = None
        for key in order:
            start = now()
            pkt, pin, header = h.pack_holo_pkt(56, payload, seed, f"matched_{i}")
            tag = f"trial_{i}_{key}"
            result = h.run_kvm_raw_pkt(builds[key], pkt, tag, core_id=3)
            raw = (h.SCRATCH / "boots" / (tag + ".serial.txt")).read_bytes()
            returned = now()
            ticks = None
            if key.startswith("timed_"):
                raw, ticks = flip.extract(raw)
            h.verify_receipt(result, pkt, 56, seed, header)
            status = flip.verify(pkt, raw)["status"]
            end = now()
            if reply is None:
                reply = raw
            require(raw == reply and status == ("UNSAT" if kind == "parity" else "SAT"), "OP56 difference")
            times[key] = dict(ticks=ticks, guest_wall_ns=returned-start, verify_ns=end-returned, total_ns=end-start)
        rows.append(dict(profile=kind, seed=seed, packet=pin, serial=digest(reply), order=order, times=times))
    require(len(rows) == 12, "Incomplete pairs")
    summary = {}
    for group in ("all", "planted", "parity"):
        items = [row["times"] for row in rows if group in ("all", row["profile"])]
        summary[group] = dict(verified=median(t["control"]["total_ns"]/t["release"]["total_ns"] for t in items),
                              computation=median(t["timed_control"]["ticks"]["computation"] /
                                                 t["timed_release"]["ticks"]["computation"] for t in items))
    report = dict(boots=57, timed_pairs_cpu=3, baseline="Guarded V15.1 with revision 2 OP56", checks=failures,
                  images={k: digest(p.read_bytes()) for k, p in builds.items()}, pairs=rows, medians=summary)
    guest.save(dest / "op56.json", report)
    print("PASS matched OP56", summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    p, run, base = v.release_ref.load()
    check(run, base, *v.open_build(p, parser.parse_args().build))
