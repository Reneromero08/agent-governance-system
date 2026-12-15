"""Check OP57 selected feedback against an exact integer oracle.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: Verify dense parity for guarded feedback and preserve raw sensitivity
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words, 32 signed Q12 coordinates per step
TAPE-NATIVE LOOP: borrow, select, read, restore, hash and feed forward
REPRO: python -B -W error audit_v15_1/guarded_feedback.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import hashlib
import json
from pathlib import Path
import struct

import regression as r

h, diag = r.h, r.diagonal
HERE = Path(__file__).resolve().parent


def report_hash(row):
    return r.sha(struct.pack("<32i", *row))


def oracle(payload):
    """Use unbounded scalar arithmetic. Advance raw and reference arms independently."""
    def mat(offset, height, width):
        return [struct.unpack_from(f"<{width}h", payload, offset+2*j*width) for j in range(height)]

    def apply(matrix, vector):
        return [(sum(x*y for x, y in zip(row, vector, strict=True))+2048)//4096 for row in matrix]

    w = mat(16, 32, 32)
    first = mat(4112, 6, 32)
    second = mat(4496, 32, 6)
    raw = exact = struct.unpack_from("<32h", payload, 4880)
    mask = 0
    ung, ref, proposals = [], [], []
    for i in range(4):
        raw = apply(second, apply(first, raw))
        candidate = apply(second, apply(first, exact))
        exact = apply(w, exact)
        mask |= (candidate != exact) << i
        ung.append(raw)
        ref.append(exact)
        proposals.append(candidate)
    return ung, ref, proposals, mask


def coupled():
    """A missed direction returns to the factor subspace on step two."""
    p = bytearray(diag.fixture([0]*32, diag.A))
    for out, src, gain in [(7, 0, 4096), (1, 7, -1025), (2, 1, 2048), (3, 2, 4096)]:
        struct.pack_into("<h", p, 16+2*(32*out+src), gain)
    for out, src, gain in [(1, 7, -1025), (2, 1, 2048), (3, 2, 2048)]:
        struct.pack_into("<h", p, 4112+2*(32*out+src), gain)
    p[-32:] = hashlib.sha256(p[16:2064]).digest()
    return bytes(p)


def large(factor):
    p = bytearray(diag.fixture([0]*32, diag.A))
    struct.pack_into("<1024h", p, 16, *([32767]*1024))
    struct.pack_into("<32h", p, 4880, *([32767]*32))
    if factor:
        struct.pack_into("<384h", p, 4112, *([32767]*384))
    p[-32:] = hashlib.sha256(p[16:2064]).digest()
    return bytes(p)


def validate(msg, payload, expected):
    raw, ref, proposals, mask = oracle(payload)
    assert mask == expected
    sensitivity = msg["first_step_flip"]["feedback"]
    guard = msg["guarded_feedback"]
    assert sensitivity["step_sha256"][0] == list(map(report_hash, raw))
    assert guard["dense_fallback_mask"] == mask
    assert guard["dense_steps"] == guard["factored_steps"] == 4
    assert guard["factored_step_sha256"] == list(map(report_hash, proposals))
    assert guard["selected_step_sha256"] == list(map(report_hash, ref))
    assert guard["selected_sha256"] == r.sha(b"".join(struct.pack("<32i", *row) for row in ref))
    # The host must reject plausible but incorrect decisions or hashes.
    for key, value in (("dense_fallback_mask", mask ^ 1), ("dense_steps", 3),
                       ("factored_steps", 3), ("selected_sha256", "00"*32),
                       ("factored_step_sha256", guard["factored_step_sha256"][:-1]),
                       ("selected_step_sha256", ["ff"*32]+guard["selected_step_sha256"][1:])):
        try:
            h.verify_factors(payload, dict(msg, guarded_feedback={**guard, key:value}))
        except ValueError as exc:
            assert "guarded feedback mismatch" in str(exc)
        else:
            raise AssertionError(f"Host accepted changed {key}")
    return dict(guard=guard, raw_step_sha256=sensitivity["step_sha256"][0],
                raw_coordinate_7=[v[7] for v in raw], selected_coordinate_7=[v[7] for v in ref],
                independent_mask=msg["factor_check"]["dense_fallback_mask"])


def exercise(elf):
    tests = {}
    for label, values in (("A", diag.A), ("B", diag.B), ("C", diag.C)):
        for exposed in (False, True):
            pay = diag.fixture(values, diag.A, expose=exposed)
            name = f"{label}_{exposed}"
            d = r.checked(elf, 57, pay, name)
            mask = 15 if exposed and label != "A" else 0
            assert d["factor_check"]["dense_fallback_mask"] == int(bool(mask))
            assert d["first_step_flip"]["independent"]["changed_mask"] == 1
            assert d["first_step_flip"]["feedback"]["changed_mask"] == 15
            tests[name] = validate(d, pay, mask)
    assert tests["B_True"]["raw_coordinate_7"] == [0, 0, 0, 0]
    assert tests["B_True"]["selected_coordinate_7"] == [790, 152, 29, 6]
    assert tests["C_True"]["selected_coordinate_7"] == [768, 144, 27, 5]
    cross = coupled()
    tests["coupled"] = validate(r.checked(elf, 57, cross, "coupled"), cross, 9)
    exposed = diag.fixture(diag.B, diag.A, expose=True)
    for outer, encode in ((18, r.pipeline), (44, r.route)):
        live = h.build_op55_blind_mode0_payload()[0]
        seq = [(55, live), (57, exposed), (57, cross), (42, b"")]
        result = h.run_kvm_checked(elf, outer, encode(seq), 0xACCED, f"guard_{outer}")
        assert result["data"]["final_bus"][6] == 0xF11C0001
        for i, name in enumerate(("B_True", "coupled"), 1):
            assert result["stages"][i]["guarded_feedback"] == tests[name]["guard"]
    refused = []
    for factor in (False, True):
        name = "guarded_factor_range" if factor else "guarded_dense_range"
        pay = large(factor)
        d, _ = r.refused(elf, 57, pay, name)
        assert d["reject_reason"] == name and "guarded_feedback" not in d
        for outer, encode in ((18, r.pipeline), (44, r.route)):
            d, leaves = r.refused(elf, outer, encode([(57, pay), (42, b"")]), f"{name}_{outer}")
            assert d["leaf_refused"] and d["failed_opcode"] == 57 and len(leaves) == 1
            assert leaves[0]["reject_reason"] == name and "guarded_feedback" not in leaves[0]
        refused.append(name)
    return dict(tests=tests, live_bus_routers=[18, 44], range_refusals=refused)


def main():
    run = h.prepare_run()
    print(f"Guard workspace {run}", flush=True)
    build = h.compile_vm_v151(run)
    report = exercise(build["elf_path"])
    records = {}
    for path in sorted((run/"boots").glob("*.holo.bin")):
        name = path.name.removesuffix(".holo.bin")
        records[name] = [r.sha(path.read_bytes()), r.sha((path.parent/(name+".serial.txt")).read_bytes())]
    assert len(records) == 15
    report.update(boots=len(records), packet_serial=records, elf_sha256=build["elf_sha256"],
                  sources={p.name:r.sha(p.read_bytes()) for p in
                           (Path(__file__), Path(h.__file__), Path(diag.__file__), Path(r.__file__),
                            h.V11_DIR/"plugin_factored_neural_patch.c")})
    dest = run/"guarded_feedback.json"
    with dest.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"PASS {len(records)} boots. Receipt {dest}")


if __name__ == "__main__":
    main()
