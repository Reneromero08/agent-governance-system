"""Reproduce V15.1 and check its scientific and composition contracts.

FRAME: readout (OFF-FRAME, independent audit)
MOONSHOT_BRANCH: V15.1 audit
CORE_TARGET: modular kernel correctness
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 dirty words, including an eight-word routing bus
TAPE-NATIVE LOOP: initialize, perturb, read, undo, compare with the host hash
REPRO: python -B -W error audit_v15_1/replay.py (see README for Scratch setup)
HARDWARE DEPENDENCY: none beyond the local QEMU/KVM runtime
"""

import ast
from collections import Counter, defaultdict
from functools import reduce
import hashlib
import inspect
from itertools import product
import json
from operator import xor
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


BRIDGE = Path(__file__).resolve().parents[1]


def setup():
    if not __debug__ or not sys.dont_write_bytecode:
        raise SystemExit("Use python -B with assertions enabled")
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if scratch.name != "payload" or "Scratch" not in scratch.parts:
        raise SystemExit("Set TMPDIR to a new managed Scratch payload")
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", scratch], text=True)
    if fs.strip() in ("tmpfs", "ramfs", ""):
        raise SystemExit("Disk-backed Scratch is required")
    # A new directory prevents the original runner's serial-file replacement path.
    run = scratch / "audit_v15_1"
    run.mkdir()
    os.environ.update(TEMP=str(scratch), TMP=str(scratch), XDG_CACHE_HOME=str(scratch / "cache"),
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.nice(15)
    subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=True)
    sys.path.insert(0, str(BRIDGE))
    import unite_4pillars_grand_v15_1 as h

    h.SCRATCH = run / "stock"
    h.OUT_JSON = run / "stock.json"
    return h, run


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packet(boots, name):
    return (boots / (name + ".holo.bin")).read_bytes()


def serial(boots, name):
    raw = (boots / (name + ".serial.txt")).read_text("ascii")
    assert raw.count("QEMU_JSON_BEGIN") == raw.count("QEMU_JSON_END") == 1
    return json.loads(raw.split("QEMU_JSON_BEGIN")[1].split("QEMU_JSON_END")[0])


def check_boot_receipts(boots):
    counts, missing, by_name = Counter(), {}, {}
    for path in sorted(boots.glob("*.serial.txt")):
        name = path.name.removesuffix(".serial.txt")
        pkt, out = packet(boots, name), serial(boots, name)
        by_name[name] = (sha(pkt), sha(path.read_bytes()))
        negative = name.startswith("chaos_")
        rejected = "error" in out or out.get("rejected") is True or out.get("preflight_ok") is False
        assert negative == rejected, name
        if "sha_tape_before" not in out:
            missing[name] = out.get("error", "unspecified")
            continue
        # Generate the little-endian byte stream independently of the producer.
        state = int.from_bytes(pkt[56:60], "little")
        digest = hashlib.sha256()
        for _ in range(4096):
            state = (1664525 * state + 1013904223) % (1 << 32)
            digest.update(state.to_bytes(4, "little"))
        assert out["sha_tape_before"] == out["sha_tape_after"] == digest.hexdigest(), name
        assert out["tape_restored_exact"] and out["initrd_sha256"] == sha(pkt), name
        counts["negative" if negative else "positive"] += 1
    assert len(by_name) == 89
    return dict(boots=len(by_name), verified=dict(counts), missing=missing,
                packet_serial_manifest_sha256=sha(json.dumps(by_name, sort_keys=True).encode()))


def stable_fields(obj):
    ignored = {"total_wall_s", "full_build_s", "incremental_plugin_rebuild_s", "elf_path",
               "wall_s", "sum_vm_s", "parallel_speedup_x", "vm_s", "kvm_unsat_s",
               "kvm_sat_s", "z3_ms"}
    if isinstance(obj, dict):
        return {k: stable_fields(v) for k, v in obj.items() if k not in ignored}
    if isinstance(obj, list):
        return [stable_fields(v) for v in obj]
    return obj


def clauses(payload):
    magic, _, nvars, count, _ = struct.unpack_from("<5I", payload)
    rows = list(struct.iter_unpack("4B", payload[20:]))
    assert magic == 0x31363557 and len(rows) == count
    return nvars, rows


def satisfies(x, rows):
    return all(any(((x >> v) ^ (neg >> k)) & 1 for k, v in enumerate((a, b, c)))
               for a, b, c, neg in rows)


def check_original_cnf(payload, guest):
    """Derive parity from the truth table on each triple, then check the raw clauses."""
    n, rows = clauses(payload)
    groups = defaultdict(list)
    for row in rows:
        key = tuple(sorted(row[:3]))
        assert len(set(key)) == 3
        groups[key].append(row)
    equations = []
    for key, group in groups.items():
        if len(group) < 4:
            continue
        masks = [sum(1 << i for i, bit in zip(key, bits) if bit)
                 for bits in product((0, 1), repeat=3)]
        allowed = {x.bit_count() % 2 for x in masks if satisfies(x, group)}
        if len(allowed) == 1:
            equations.append(sum(1 << i for i in key) | (allowed.pop() << n))
    # The XOR of all the UNSAT fixture's equations cancels each variable exactly twice.
    folded = reduce(xor, equations, 0)
    pivots = {}
    for row in equations:
        while row & ((1 << n) - 1):
            p = (row & -row).bit_length() - 1
            if p not in pivots:
                pivots[p] = row
                break
            row ^= pivots[p]
    info = dict(n=n, raw_clauses=len(rows), equations=len(equations), rank=len(pivots))
    if folded == (1 << n):
        return dict(info, xor_of_all_rows="0 = 1")
    free = sorted(set(range(n)) - set(pivots))
    assert len(free) <= 12
    witnesses = []
    for bits in product((0, 1), repeat=len(free)):
        x = (1 << n) | sum(1 << i for i, bit in zip(free, bits) if bit)
        for p in sorted(pivots, reverse=True):
            x |= ((x & pivots[p]).bit_count() % 2) << p
        x ^= 1 << n
        if satisfies(x, rows):
            witnesses.append(x)
    assert witnesses
    return dict(info, assignments_checked=1 << len(free), satisfying=len(witnesses),
                witness_hex=hex(witnesses[0]), guest_low_word_matches=any(
                    (x & 0xffffffff) == guest["hybrid_gf2_probsat"]["sol_w0"] for x in witnesses))


def more_cases(h, stock, run):
    from catalytic_ir_compiler import IrNodeSpec, compile_catalytic_ir

    h.SCRATCH = run / "checks"
    boots = stock / "boots"
    elf = stock / "holo_vm_v15_1_modular.elf"
    cases = {}

    def check(op, payload, tag):
        return h.run_kvm_checked(elf, op, payload, 151, tag)

    small = [(a, b, c, m) for a, b, c in [(0, 0, 1), (1, 1, 2), (0, 0, 2)]
             for m in (0, 3, 5, 6)]
    pay = struct.pack("<5I", 0x31363557, 1, 3, len(small), 100) + b"".join(map(bytes, small))
    d = check(56, pay, "parity")["data"]
    cases["op56_repeats"] = dict(solutions_xyz=[f"{x:03b}"[::-1] for x in range(8)
                                               if satisfies(x, small)],
                                  z3=h.benchmark_z3_cdcl(3, small)["z3_status"],
                                  pure=d["pure_probsat"], hybrid=d["hybrid_gf2_probsat"])
    for kind in ("sat", "unsat_A"):
        name = "v151_op56_" + kind
        cases["op56_" + kind] = check_original_cnf(packet(boots, name)[64:], serial(boots, name))

    # Exercise the same OP 57 fault injection as stock at coordinate zero, the one it emits.
    pay = bytearray(packet(boots, "v151_op57_clean")[64:])
    struct.pack_into("<I", pay, 12, 0)
    expected = struct.unpack_from("<8H", pay, len(pay) - 48)
    matrix = struct.unpack_from("<64H", pay, len(pay) - 192)
    rhs = struct.unpack_from("<8H", pay, len(pay) - 64)
    assert all(sum(matrix[8*r+c] * expected[c] for c in range(8)) % 65521 == rhs[r]
               for r in range(8))
    observed = check(57, bytes(pay), "poison0")["data"]["primon_receiver_solve"]
    cases["op57_poison0"] = dict(expected_p0=expected[0], **observed)

    # Replay a stock refused leaf as the first stage using both composition APIs.
    reg = serial(boots, "v151_op42_registry")["modules"]
    sample = packet(boots, "chaos_70_op59_unknown_submode")[64:]
    pipeline = struct.pack("<III", 2, 59, len(sample)) + sample + struct.pack("<II", 42, 0)
    router, _ = compile_catalytic_ir([IrNodeSpec(59, sample, next_true=1), IrNodeSpec(42, b"")], reg)
    for op, payload in [(18, pipeline), (44, router)]:
        r = check(op, payload, f"decline{op}")
        cases[f"op{op}_decline"] = dict(
            first_refusal=r["stages"][0].get("reject_reason"),
            executed=[s["opcode"] for s in r["stages"]],
            wrapper_returned=True, **{k: r["data"][k] for k in (
                "preflight_ok", "stages_ok", "nodes_restored", "tape_restored_exact"
            ) if k in r["data"]})

    no_alert, _ = h.build_op55_blind_mode0_payload(trigger_tick=16)
    ir = h.build_self_healing_op44_ir(no_alert)
    r = check(44, ir, "no_alert")
    on = serial(boots, "v151_op44_self_heal")
    cases["op44_branch"] = dict(same_destination_instructions=ir[48:80] == ir[80:112],
                                on_nodes=on["executed_nodes"], on_ops=on["executed_opcodes"],
                                off_nodes=r["data"]["executed_nodes"], off_ops=r["data"]["executed_opcodes"],
                                off_triggered=r["stages"][0]["cybernetic_flinch"]["triggered"])

    # Zero mass, exact shift, but a one-tick asymmetric pair (midpoint 1/2, base 0).
    pay = struct.pack("<6I10q", 0x31393546, 1, 2, 1, 5, 3, 1, -1, 0, 0, 1, 1, 1, 0, 0, 0)
    d = check(59, pay, "midpoint")["data"]
    cases["op59_midpoint"] = dict(dots=[0, 0, 1, 0], cheb_mid_ok=d["cheb_mid_ok"])

    # A polygon with the origin on an edge and three masses with an exact gap closing.
    pay = struct.pack("<7I", 0x31343554, 1, 1, 0, 3, 1, 1)
    pay += struct.pack("<I6h", 3, 2048, -2048, 0, 0, 0, 2048)
    pay += struct.pack("<7i", -8192, 0, 8192, 2400, 800, 400, 100)
    pay += packet(boots, "v151_op54_physics")[-64:]
    d = check(54, pay, "singular")["data"]
    cases["op54_singular"] = dict(edge=d["winding"][0], masses=[-2, 0, 2], output=d["qwz_chern"])

    compat = h.run_kvm_checked(stock / "v11_4tu_backcompat.elf", 42, b"", 151, "compat")
    cases["compat_registry_size"] = compat["data"]["n_registered_modules"]
    return cases


def legacy_cases(h, stock, run):
    """Run existing V7/V8 producers and consumers in the V15.1 dispatcher."""
    import unite_4pillars_grand_v7 as v7
    import unite_4pillars_grand_v8 as v8
    from catalytic_ir_compiler import IrNodeSpec, compile_catalytic_ir

    h.SCRATCH = run / "legacy"
    reg = serial(stock / "boots", "v151_op42_registry")["modules"]
    packets = {
        26: v7.build_op26_mdl_em_zero_leak_payload()[0],
        27: v7.build_op27_bitplane5_zero_leak_payload()[0],
        28: v7.build_op28_jg_ring_zero_leak_payload(list(range(20)))[0],
        31: v7.build_op31_twotape_payload(flags_mode=1)[0],
        32: v8.build_op32_cold48_zero_leak_payload(list(range(16)), flags_mode=1)[0],
        42: b"",
        55: h.build_op55_blind_mode0_payload()[0],
    }
    checks = {}
    for op in (26, 27, 28, 31, 32):
        # OP 55 supplies the bus magic required by consumers. OP 42 marks completion.
        sequence = ([55] if op in (26, 27, 31) else []) + [op, 42]
        stages = [IrNodeSpec(n, packets[n], next_true=i+1 if n != 42 else None)
                  for i, n in enumerate(sequence)]
        body, _ = compile_catalytic_ir(stages, reg)
        r = h.run_kvm_checked(stock / "holo_vm_v15_1_modular.elf", 44, body, 151, f"legacy{op}")
        d = r["data"]
        snapshots = [[0]*8] + d["step_bus_snapshots"]
        i = sequence.index(op)
        changed = [k for k in range(8) if snapshots[i][k] != snapshots[i+1][k]]
        mask = next(m["bw"] for m in reg if m["op"] == op)
        checks[op] = dict(mask=hex(mask), changed=changed,
                          outside_mask=[k for k in changed if not (mask >> k) & 1],
                          executed=d["executed_opcodes"], violation=d["bus_mask_violation"],
                          restored=d["tape_restored_exact"], leaf_restored=r["stages"][i].get("tape_restored_exact"))
    # Exercise the same valid OP 32 packet with the sequential pipeline.
    body = struct.pack("<3I", 2, 32, len(packets[32])) + packets[32]
    body += bytes(-len(body) % 4) + struct.pack("<2I", 42, 0)
    d = h.run_kvm_checked(stock / "holo_vm_v15_1_modular.elf", 18, body, 151, "pipeline32")["data"]
    checks[32]["op18"] = {k: d[k] for k in ("stages_ok", "bus_mask_violation", "stopped_on_dirty_stage",
                                           "tape_restored_exact", "final_bus")}
    return checks


def control_build(h, stock, run):
    """Skip work-tape stores in OP 52..59 only. Keep the bus and kill tape unchanged."""
    # Reuse the exact link order and stock objects outside those eight plugins.
    tree = ast.parse(inspect.getsource(h.compile_vm_v151))
    files = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "c_files")
    assert len(files) == 20 and files[12] == "plugin_codebook_head2head.c"
    objects = [stock / Path(name).with_suffix(".o") for name in files]
    link = ["gcc", *h.CFLAGS_V151, "-T", stock / "link_v151.ld", stock / "multiboot_v151.o"]
    baseline = run / "relinked.elf"
    subprocess.run([*link, *objects, "-o", baseline], check=True)
    assert baseline.read_bytes() == (stock / "holo_vm_v15_1_modular.elf").read_bytes()
    pattern = re.compile(r"\btape\[[^]\n]+\]\s*(?:[+\-^]?=(?!=))[^;\n]+;")
    counts = {}
    store_counts = [4, 4, 12, 21, 4, 8, 2, 13]
    for i, name in enumerate(files[12:], 12):
        src = (h.V11_DIR / name).read_text("ascii")
        # Preserve statement scope, type checking and all reads outside the store.
        test_src, count = pattern.subn(r"do { if (0) { \g<0> } } while (0);", src)
        assert count == store_counts[i - 12], name
        counts[name] = count
        objects[i] = run / objects[i].name
        subprocess.run(["gcc", *h.CFLAGS_V151, "-I", h.V11_DIR, "-x", "c", "-c", "-",
                        "-o", objects[i]], input=test_src, text=True, check=True)
    elf = run / "suppressed.elf"
    subprocess.run([*link, *objects, "-o", elf], check=True)
    return elf, counts


def compare_controls(h, stock, run):
    elf, counts = control_build(h, stock, run)
    boots = stock / "boots"
    h.SCRATCH = run / "suppressed"
    changed = {}
    reference = json.loads(h.OUT_JSON.read_text())["pillar3_self_healing_compass"]
    inner = reference["op55_inner_flinch"]
    for path in sorted(boots.glob("v151_op*.holo.bin")):
        tag = path.name.removesuffix(".holo.bin")
        if tag == "v151_op42_registry":
            continue
        before = serial(boots, tag)
        result = h.run_kvm_raw_pkt(elf, path.read_bytes(), tag)
        after = result["data"]
        assert after["tape_restored_exact"] and after["initrd_sha256"] == sha(path.read_bytes())
        assert after["sha_tape_after"] == before["sha_tape_before"]
        assert (result["stages"] or [after])[0]["nk_skip_uncompute_detected"] is True
        changed[tag] = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        if result["stages"]:
            assert tag == "v151_op44_self_heal"
            changed[tag + "_inner"] = sorted(
                k for k, v in result["stages"][0].items()
                if v != inner.get(k))
        if not changed[tag] and not result["stages"]:
            assert (h.SCRATCH / "boots" / (tag + ".serial.txt")).read_bytes() == (
                boots / (tag + ".serial.txt")).read_bytes()
    assert len(changed) == 17  # 16 boots, plus the first nested OP 55 result.
    def result(name):
        return serial(h.SCRATCH / "boots", "v151_op" + name)

    return dict(elf_sha256=sha(elf.read_bytes()), stores_skipped=counts, changed_fields=changed,
                kill_flag_true=16, w411_correct=result("59_w411")["states_exact"],
                op53_total_signal_peaks=sum(c["n_peaks"] for c in result("53_24sig")["cases"]),
                op56_sat=result("56_sat")["hybrid_gf2_probsat"],
                op56_unsat=result("56_unsat_A")["hybrid_gf2_probsat"],
                op57=result("57_clean")["factored_causal"], op58=result("58_blind")["four_snapshot"])


def main():
    h, run = setup()
    stock = h.SCRATCH
    original = BRIDGE / "unite_4pillars_grand_v15_1_results.json"
    record = json.loads(original.read_bytes())
    print("Running original suite. The independent checks follow the stock summary.")
    if h.main() != 0:
        raise RuntimeError("Stock replay failed")
    fresh = json.loads(h.OUT_JSON.read_bytes())
    assert stable_fields(record) == stable_fields(fresh)
    build = fresh["build"]
    assert sha((stock / "holo_vm_v15_1_modular.elf").read_bytes()) == record["build"]["elf_sha256"]
    audit = {
        "version": "V15.1",
        "runner_sha256": sha(Path(h.__file__).read_bytes()),
        "reference_results_sha256": sha(original.read_bytes()),
        "replay_sha256": sha(Path(__file__).read_bytes()),
        "stock_elf_sha256": build["elf_sha256"],
        "stock_non_timing_fields_match_excluding_path": True,
        "stock": check_boot_receipts(stock / "boots"),
        "checks": more_cases(h, stock, run),
        "legacy": legacy_cases(h, stock, run),
        "suppressed": compare_controls(h, stock, run),
    }
    cases = audit["checks"]
    repeat = cases["op56_repeats"]
    fb = cases["op57_poison0"]
    failures = {
        "OP 56 false parity UNSAT": bool(repeat["solutions_xyz"] and repeat["hybrid"]["parity_unsat"]),
        "OP 57 incorrect result after fallback": fb["solved"] and fb["p0"] != fb["expected_p0"],
        "OP 18/44 continued after refusal": any(cases[f"op{i}_decline"]["executed"] == [59, 42]
                                                for i in (18, 44)),
        "Legacy bus contract mismatch": any(c["violation"] for c in audit["legacy"].values()),
        "OP 54 accepted a contour through the origin": cases["op54_singular"]["edge"]["ok"],
        "OP 59 accepted a half-tick mismatch": bool(cases["op59_midpoint"]["cheb_mid_ok"]),
    }
    audit["failed_checks"] = [name for name, failed in failures.items() if failed]
    receipt = run / "receipt.json"
    receipt.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("Audit observations saved to", receipt)
    for failure in audit["failed_checks"]:
        print("FAIL", failure)
    return int(bool(audit["failed_checks"]))


if __name__ == "__main__":
    sys.exit(main())
