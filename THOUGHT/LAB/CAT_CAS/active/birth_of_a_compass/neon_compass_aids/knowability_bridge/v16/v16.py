"""Use the integrated V16 lab kernel. With no arguments, check the saved record offline.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: run the standard and wide numerical profiles with full stage recovery and checked answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16.py --full
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
import json
from pathlib import Path
import struct

from v16_verify import verify, require, source_pins

MAX_BYTES = 64 + 4908 + 1084 * 16384
OPS = (42, 56, 57, 60, 61, 62, 64)


def packet_header(pkt):
    require(64 <= len(pkt) <= MAX_BYTES, "Invalid packet length")
    magic, version, code, flags, size, tag, seed, reserved = struct.unpack_from("<8s4I32s2I", pkt)
    require(magic == b"HOLO140\0" and version == flags == 1 and reserved == 0 and size == len(pkt)-64,
            "Invalid HOLO 1.4 header")
    require(code in OPS, "The packet runner supports OP42, OP56, OP57, OP60, OP61, OP62 and OP64")
    if code == 42:
        require(size == 0, "Registry request takes no body")
    if code == 57:
        require(size == 5984, "Invalid OP57 payload size")
    return code, seed, tag.hex()


def read_packet(path):
    require(path.is_file(), "A regular packet file is required")
    with path.open("rb") as stream:
        pkt = stream.read(MAX_BYTES+1)
    packet_header(pkt)
    return pkt


def run_packet(v, image, pkt):
    import check_occupied
    import flip_cases
    import run_reversible

    folder, paths, build = image
    code, seed, header = packet_header(pkt)
    require(build["rollback"] == "snapshot" and (code != 64 or build["profile"] == "wide")
            and len(pkt)+1048576 < build["images"]["native"]["to_tape"], "Packet and image mismatch")
    host, elf = v.h, paths["native"]
    if code == 60:
        expected = run_reversible.want(pkt, pkt[64:], True)
    if code == 62:
        expected = check_occupied.want(pkt, pkt[64:], True)
    if code == 64:
        v.wide.proof.problem(pkt)
    if code == 61:
        v.fixed.fixed_wire.parse(pkt)
    host.SCRATCH = dest = v.new_folder(folder, "packet")
    serial = dest / "boots" / "reply.serial.txt"
    if code == 61:
        rc, raw = v.fixed.byte_launcher(host, dest)(elf, pkt, "reply", timeout_s=180)
        require(rc == 1, "Queue did not complete")
        answer = v.fixed.fixed_oracle.verify(pkt, raw, v.fixed.ORACLE["block"])
    else:
        response = host.run_kvm_raw_pkt(elf, pkt, "reply", timeout_s=240, expect_exit_ok=False)
        host.verify_receipt(response, pkt, code, seed, header)
        raw = serial.read_bytes()
        answer = response["data"]
        if code == 42:
            ids = [item["op"] for item in answer["modules"]]
            require(len(set(ids)) == len(ids) == answer["n_registered_modules"] == 57+len(build["modules"])
                    and ids[57:] == list(build["modules"]), "Registration error")
        if code == 56:
            flip_cases.verify(pkt, raw)
        if code in (60, 62):
            v.verify_chain.check(answer, expected)
            require(raw == check_occupied.frame(expected), "Noncanonical result")
        if code == 64:
            answer = v.wide.proof.verify(pkt, raw)
    return dict(opcode=code, image=build["images"]["native"]["sha256"], packet=v.digest(pkt),
                wire=v.digest(raw), serial=str(serial), answer=answer)


def full(v, p, run, base):
    import check_moment_guest
    import v16_chains
    import v16_op56
    import v16_queue
    import v16_replay
    import v16_scale
    import v16_solver

    pins = source_pins()
    images = {key: v.generate(p, run, base, key) for key in v.PROFILES}
    regressions = {key: v16_replay.check(run, base, *image) for key, image in images.items()}
    std = images["standard"]
    panels = dict(op56=v16_op56.check(run, base, *std),
                  chains=v16_chains.check(*std), queue=v16_queue.check(*std),
                  solver=v16_solver.check(base, *std), scale=v16_scale.check(*images["wide"]))
    observations = p / "stage_replay"
    existing = set(observations.glob("observed_*/moment_observed.json"))
    check_moment_guest.live()
    observed, = set(observations.glob("observed_*/moment_observed.json")) - existing
    require(pins == source_pins(), "Files changed during testing")
    result = dict(schema="V16.0", sources=pins, reference=v.guest.CONTROL["packet_serial_sha256"],
                  builds={k: item[2] for k, item in images.items()}, regressions=regressions,
                  panels=panels, recovery=json.loads(observed.read_bytes()))
    print(json.dumps(verify(json.loads(json.dumps(result))), indent=2))
    v.guest.save(v.new_folder(p, "release") / "v16_release.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify saved evidence without a guest")
    mode.add_argument("--build", choices=("standard", "wide"))
    mode.add_argument("--packet", type=Path, help="Run one supported HOLO 1.4 packet")
    mode.add_argument("--demo", action="store_true", help="Run guarded OP57 and both reversible operators")
    mode.add_argument("--full", action="store_true", help="Build and check both profiles in QEMU")
    parser.add_argument("--reuse", help="Previously verified build directory name under this turn's TMPDIR")
    args = parser.parse_args()
    if args.reuse and not (args.packet or args.demo):
        parser.error("--reuse requires --packet or --demo")
    if not (args.build or args.demo or args.packet or args.full):
        print(json.dumps(verify(), indent=2))
        return
    pkt = read_packet(args.packet) if args.packet else None
    profile = args.build or ("wide" if pkt and packet_header(pkt)[0] == 64 else "standard")
    import v16_build as v
    p = v.release_ref.workspace()
    if args.reuse:
        # Verify independently of the cached build metadata before a cached image is run.
        verify()
        image = v.open_build(p, args.reuse)
        saved = json.loads((Path(__file__).parent / "v16_release.json").read_bytes())
        require(image[2] == saved["builds"][profile], "Cached build differs from the checked release")
        require(image[2]["profile"] == profile, "Use the profile selected for this packet")
    else:
        if not (p / "release_reference.json").exists():
            v.release_ref.prepare()
        p, run, base = v.release_ref.load()
        if args.full:
            full(v, p, run, base)
            return
        image = v.generate(p, run, base, profile)
    if args.build:
        print(image[1]["native"])
    elif args.demo:
        import v16_chains as chains
        diag = v.live.bs.gf.diag
        payload = diag.fixture(diag.B, diag.A, expose=True)
        packet = v.h.pack_holo_pkt(57, payload, 0xacced, "B_True")[0]
        response = run_packet(v, image, packet)
        check = v.live.bs.gf.validate(response["answer"], payload, 15)
        require(check["selected_coordinate_7"] == [790, 152, 29, 6]
                and check["raw_coordinate_7"] == [0]*4, "Feedback mismatch")
        print("OP57 raw", check["raw_coordinate_7"], "guarded", check["selected_coordinate_7"])
        for code in (60, 62):
            body = chains.program(code, 0xcafe + code, 4096)
            packet = v.h.pack_holo_pkt(code, body, 615, "demo")[0]
            answer = run_packet(v, image, packet)["answer"]
            print("OP", code, "verified stages", answer["steps"], "trace", answer["trace_sha256"])
    else:
        print(json.dumps(run_packet(v, image, pkt), allow_nan=False))


if __name__ == "__main__":
    main()
