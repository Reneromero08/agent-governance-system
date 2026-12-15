"""Check reversible and permission-aware sequences against independent arithmetic and route traces.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify four continuous million-stage sequences, small controls, and cross-module routing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_chains.py --build FOLDER
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
from time import perf_counter_ns as now

import check_occupied as occupied
import run_reversible as rev
import v16_build as v
from v16_build import h, require, read, guest, digest, verify_chain as vc


def program(code, seed, steps):
    if code == 60:
        return rev.payload(seed, 33, steps)
    return occupied.search.make(seed, 64, steps, "two")


def rotated(elf, outer, encode, stop):
    """Test common live bus, two different leaves, and no execution after refusal."""
    seed = 0x60a62
    label = f"chain_{outer}_{stop}"
    leaves = [(55, h.build_op55_blind_mode0_payload()[0])]
    for code in (60, 62):
        blob = program(code, seed + code, 2051)
        leaves.append((code, blob[:-1] if code == stop else blob))
    leaves.append((42, b""))
    packet, pin, header = h.pack_holo_pkt(outer, encode(leaves), seed, label)
    result = h.run_kvm_raw_pkt(elf, packet, label)
    data = result["data"]
    expected = [55, 60, 62, 42] if not stop else ([55, 60] if stop == 60 else [55, 60, 62])
    require(result["rc"] == 1 and [r["opcode"] for r in result["stages"]] == expected
            and data["initrd_sha256"] == pin and data["holo_json_sha256"] == header
            and data["preflight_ok"] and data["tape_restored_exact"]
            and data["sha_tape_before"] == data["sha_tape_after"] == h.expected_tape_sha(seed),
            "Router envelope " + label)
    for index, code in enumerate(expected[1:], 1):
        if code != 42:
            want = rev.want if code == 60 else occupied.want
            vc.check(result["stages"][index], want(packet, leaves[index][1], code != stop, True))
    trace = data["stage_bus_snapshots" if outer == 18 else "step_bus_snapshots"]
    require(len(trace) == len(expected) - int(bool(stop)) and trace[0][6] == 0xf11c0001
            and all(bus == trace[0] for bus in trace) and data["final_bus"] == trace[0], "Bus drift")
    if stop:
        require(not data["completed"] and data["leaf_refused"] and data["failed_opcode"] == stop,
                "Incomplete refusal")
        guest.refused(result, packet, outer, seed)
    else:
        h.verify_receipt(result, packet, outer, seed, header)
    return [label, pin, digest((h.SCRATCH / "boots" / (label + ".serial.txt")).read_bytes())]


def routing(elf, name, blob, ok, model=None):
    start = now()
    pkt, pin, header = h.pack_holo_pkt(62, blob, 847, name)
    result = h.run_kvm_raw_pkt(elf, pkt, name)
    returned = now()
    expected = occupied.want(pkt, blob, ok)
    vc.check(result["data"], expected)
    raw = (h.SCRATCH / "boots" / (name + ".serial.txt")).read_bytes()
    require(result["rc"] == 1 and not result["stages"] and raw == occupied.frame(expected),
            "Standalone OP62 reply")
    if ok:
        h.verify_receipt(result, pkt, 62, 847, header)
    else:
        guest.refused(result, pkt, 62, 847)
    if model:
        require(expected["steps"] == 1_000_000 and expected["trace_sha256"] == model["numerical"]
                and expected["route_sha256"] == model["physical"], "Full trace mismatch")
    else:
        require(digest(raw) == read("occupied_preflight")["transport"]["frames"][name], "Callback drift")
    return dict(packet=pin, serial=digest(raw), guest_wall_ns=returned-start, verify_ns=now()-returned,
                reply=expected)


def check(folder, paths, data):
    rev.pins()
    h.SCRATCH = target = v.new_folder(folder, "chains")
    elf = paths["native"]
    routes = [rotated(elf, op, encode, stop)
              for op, encode in ((18, guest.gate.r.pipeline), (44, guest.gate.r.route))
              for stop in (0, 60, 62)]
    small = {f"op60_{name}": rev.single(elf, name, blob, ok, 0x601) for name, blob, ok in vc.cases()}
    small.update({f"op62_{name}": routing(elf, name, blob, ok) for name, blob, ok in occupied.inputs()})
    require(len(routes) == 6 and len(small) == 31, "Missing controls")
    print("PASS mixed routes and", len(small), "small cases", flush=True)
    long = {}
    for name, seed, length in (("original", rev.MODEL["seed"], rev.MODEL["length"]),
                               ("fresh", 0xb6d7290d, 127)):
        record = rev.single(elf, name, rev.payload(seed, length, 1_000_000), True, seed)
        require(record["reply"]["steps"] == 1_000_000, "Short sequence")
        if name == "original":
            require(record["reply"]["trace_sha256"] == rev.MODEL["stage_trace_sha256"], "Original trace")
        long["op60_" + name] = record
        print("PASS OP60", name, flush=True)
    for study in (occupied.FIXED, occupied.ADAPT):
        job = study["continuous"]
        name = "million_" + job["shape"]
        blob = occupied.search.make(job["seed"], job["length"], job["steps"], job["shape"])
        long["op62_" + name] = routing(elf, name, blob, True, job)
        print("PASS OP62", name, flush=True)
    require(len(long) == 4, "Incomplete long cases")
    report = dict(image=data["images"]["native"]["sha256"], boots=41, mixed=routes,
                  controls=small, continuous=long)
    guest.save(target / "chains.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    check(*v.open_build(v.release_ref.workspace(), parser.parse_args().build))
