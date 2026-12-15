"""Regression checks for the two V15.1 audits. No model, network or viewer.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: V15.1 hardening
CORE_TARGET: scientific correctness and atomic stage completion
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words with an eight-word routing bus
TAPE-NATIVE LOOP: initialize, compute, undo, compare to an independent reference
REPRO: python -B -W error audit_v15_1/regression.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import neo_replay as diagonal
from replay import legacy_cases, packet, serial, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import unite_4pillars_grand_v15_1 as h
import neo_v15_link as neo


def pipeline(steps):
    out = bytearray(struct.pack("<I", len(steps)))
    for op, data in steps:
        out.extend(struct.pack("<II", op, len(data)) + data)
        out.extend(bytes(-len(data) % 4))
    return bytes(out)


def route(steps, loop=False):
    n = len(steps)
    buf = bytearray(struct.pack("<IIHHHH", 0x52493434, 1, n, n, 0, 0))
    body = bytearray()
    for i, (op, data) in enumerate(steps):
        nxt = i+1 if i+1 < n else (0 if loop else 255)
        buf.extend(struct.pack("<5I5B7x", op, len(body), len(data), 0, 0, 0, 0, 0, nxt, nxt))
        body.extend(data)
        body.extend(bytes(-len(data) % 4))
    return bytes(buf + body)


def checked(elf, op, payload, tag, seed=151):
    return h.run_kvm_checked(elf, op, payload, seed, tag)["data"]


def refused(elf, op, data, name, *, preinit=False, seed=151):
    pkt, digest, tag = h.pack_holo_pkt(op, data, seed, name)
    r = h.run_kvm_raw_pkt(elf, pkt, name, expect_exit_ok=not preinit)
    msg = r["data"]
    if preinit:
        assert r["rc"] == 3 and "error" in msg and msg["tape_initialized"] is False
    else:
        assert (msg.get("rejected") or msg.get("preflight_ok") is False or
                msg.get("completed") is False)
        assert msg["initrd_sha256"] == digest and msg["tape_restored_exact"]
        assert msg["sha_tape_before"] == msg["sha_tape_after"] == h.expected_tape_sha(seed)
    try:
        h.verify_receipt(r, pkt, op, seed, tag, neo.RECEIPT)
    except ValueError:
        return msg, r["stages"]
    raise AssertionError(f"Host accepted {name}")


def native_checks(elf, source):
    out = {}
    bad = struct.pack("<2I", 0x31393546, 99)
    for op, encode in ((18, pipeline), (44, route)):
        msg, leaves = refused(elf, op, encode([(59, bad), (42, b"")]), f"refuse{op}")
        assert msg["leaf_refused"] and msg["failed_opcode"] == 59
        assert msg.get("stages_ok", msg.get("nodes_restored")) == 0
        assert len(leaves) == 1 and leaves[0]["rejected"]
        out[f"refusal_{op}"] = dict(completed=msg["completed"], successful=0, later_executed=False)
        malformed = bytearray(240)
        malformed[16:24] = b"HOLOCP10"
        malformed[96] = 3
        msg, leaves = refused(elf, op, encode([(42, b""), (39, malformed)]), f"bad_cap{op}")
        assert msg["preflight_ok"] is False and not leaves
        msg, leaves = refused(elf, op, encode([(42, b""), (40, bytes(8)+malformed)]), f"cap40_{op}")
        assert msg["preflight_ok"] is False and not leaves
    refused(elf, 39, malformed, "direct_bad_cap", preinit=True)
    refused(elf, 40, bytes(8)+malformed, "direct_bad_cap40", preinit=True)
    out["rejected_capsules"] = {"direct": [39, 40], "op18": [39, 40], "op44": [39, 40]}
    # A pure branch has a trace entry but no child receipt.
    path = route([(0xfffffffe, b""), (42, b"")])
    raw, _, stamp = h.pack_holo_pkt(44, path, 151, "pure_branch")
    result = h.run_kvm_raw_pkt(elf, raw, "pure_branch")
    h.verify_receipt(result, raw, 44, 151, stamp)
    assert len(result["stages"]) == 1
    for field, value in (("in_guest_ir_trace_sha256", "00"*32), ("branch_decisions", [0, 1]),
                         ("tape_restored_exact", False), ("completed", False)):
        altered = dict(result, data=dict(result["data"], **{field:value}))
        try:
            h.verify_receipt(altered, raw, 44, 151, stamp)
        except ValueError:
            continue
        raise AssertionError(f"Accepted altered {field}")
    out["altered_receipts_refused"] = 4
    stopped, _ = refused(elf, 44, route([(42, b"")], loop=True), "step_limit")
    assert stopped["step_cap_hit"] and not stopped["completed"]
    no_alert = h.build_op55_blind_mode0_payload(trigger_tick=16)[0]
    normal = checked(elf, 44, h.build_self_healing_op44_ir(no_alert), "no_alert")
    assert normal["executed_opcodes"] == [55, 42] and normal["executed_nodes"] == [0, 1]
    out["flinch"] = dict(normal=normal["executed_opcodes"], alert=[55, 55], recovered_prefix=11)

    repeated = [(a, b, c, m) for a, b, c in ((0, 0, 1), (1, 1, 2), (0, 0, 2))
                for m in (0, 3, 5, 6)]
    cnf = struct.pack("<5I", 0x31363557, 1, 3, len(repeated), 100) + b"".join(map(bytes, repeated))
    sols = [x for x in range(8) if all(any(((x >> v) ^ (m >> j)) & 1
            for j, v in enumerate((a, b, c))) for a, b, c, m in repeated)]
    d = checked(elf, 56, cnf, "repeated")
    assert sols == [6, 7] and d["residual_clauses"] == 12 and not d["xor_auto_extracted"]
    assert d["hybrid_gf2_probsat"]["verdict"] == "SAT"
    assert d["hybrid_gf2_probsat"]["witness_words"][0] & 7 in sols
    out["repeated"] = dict(solutions_xyz=["011", "111"], verdict="SAT", residual=12)
    # No parity certificate exists for conflicting repeated literals.
    unknown = struct.pack("<5I8B", 0x31363557, 5, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 7)
    d = checked(elf, 56, unknown, "no_proof")["hybrid_gf2_probsat"]
    assert d["verdict"] == "UNKNOWN" and not d["witness_words"] and not d["contradiction_rows"]
    out["uncertified_verdict"] = d["verdict"]
    sat = serial(source, "v151_op56_sat")["hybrid_gf2_probsat"]
    unsat = serial(source, "v151_op56_unsat_A")["hybrid_gf2_probsat"]
    out["published_cnf"] = dict(verified_sat_words=sat["witness_words"],
                                 verified_contradiction_rows=len(unsat["contradiction_rows"]))

    prefixes = {}
    for tick in (0, 1, 15):
        pay = h.build_op55_blind_mode0_payload(trigger_tick=tick)[0]
        result = h.run_kvm_checked(elf, 44, h.build_self_healing_op44_ir(pay), 151, f"alert_{tick}")
        reply = result["stages"][1]
        assert reply["prefix"] == list(struct.unpack_from(f"<{tick}I", pay, 544))
        assert reply["prefix_sha256"] == sha(pay[544:544+tick*4])
        prefixes[tick] = reply["prefix_length"]
    out["recovered"] = prefixes
    restore = struct.pack("<4I", 0x31353546, 2, 0, 0) + pay[544:608]
    changed = bytearray(restore)
    changed[16] ^= 1
    for outer, encode in ((18, pipeline), (44, route)):
        for tag, attempts, reason in [
                ("changed", [changed], "recovery_prefix_mismatch"),
                ("again", [restore, restore], "missing_recovery_context")]:
            steps = [(55, pay)] + [(55, data) for data in attempts] + [(42, b"")]
            msg, leaves = refused(elf, outer, encode(steps), f"recovery_{tag}_{outer}")
            assert msg["leaf_refused"] and msg["failed_opcode"] == 55
            assert len(leaves) == len(steps)-1 and leaves[-1]["reject_reason"] == reason
            assert msg["final_bus"][6:8] == [0xF11C0001, 15]
    out["refused_recovery"] = ["changed prefix", "second use"]

    pay = struct.pack("<7I", 0x31343554, 1, 1, 0, 3, 1, 1)
    pay += struct.pack("<I6h", 3, 2048, -2048, 0, 0, 0, 2048)
    pay += struct.pack("<7i", -8192, 0, 8192, 2400, 800, 400, 100)
    pay += packet(source, "v151_op54_physics")[-64:]
    d = checked(elf, 54, pay, "gap")
    assert not d["winding"][0]["ok"]
    assert all(not q["valid"] and q["C"] is None for q in d["qwz_chern"])
    out["singular"] = dict(edge_ok=False, chern=d["qwz_chern"])

    def ticks(base, a, b, weight=1, radius=3):
        return struct.pack("<6I10q", 0x31393546, 1, 2, 1, 5, radius,
                           weight, -weight, base, 0, base, 0, a, 0, b, 0)

    for j, (x, y, z, expected) in enumerate([(0, 1, 0, 0), (-1, -1, 0, 0),
            (-1, -3, 1, 1), (0, -2, 2, 1), (2**63-2, 2**63-3, 2**63-1, 1),
            (-2**63+1, -2**63, -2**63+2, 1)]):
        d = checked(elf, 59, ticks(x, y, z), f"midpoint{j}")
        assert d["cheb_mid_ok"] == expected
    refused(elf, 59, ticks(2**62, 0, 0, 4), "product_range")
    refused(elf, 59, ticks(0, 0, 0, radius=2479700525), "radius_range")
    out["midpoint"] = dict(validated=6, half_ticks_rejected=2, overflow_refusals=2)

    vote = bytearray(packet(source, "v151_op58_blind")[64:])
    refused(elf, 58, b"T581" + vote[4:], "no_legacy_vote")
    struct.pack_into("<I", vote, 36, 2)
    d = checked(elf, 58, vote, "changed_invariant")
    assert d["consensus_rounds"] == [0]*4 and d["identity_authenticated"] is False
    struct.pack_into("<I", vote, 4, 202)
    refused(elf, 58, vote, "duplicate_roster")
    out["votes"] = dict(changed_invariant_accepted=False, duplicate_roster_refused=True)
    return out


def check_attestation(elf, source):
    """Disposable participants in memory. Never persist keys, signatures or challenges."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    data = packet(source, "v151_op58_blind")[64:]
    roster = {node: Ed25519PrivateKey.generate() for node in (101, 202, 303)}
    keys = {node: k.public_key().public_bytes_raw() for node, k in roster.items()}
    challenge = os.urandom(32)

    def signatures(index):
        return {node: k.sign(b"T582/attest/v1" + challenge + struct.pack("<II", index, node) + data)
                for node, k in roster.items()}

    args = dict(keys=keys, signatures=signatures(0), epoch=7, round_index=0, challenge=challenge)
    got = h.run_attested_vote(elf, data, 151, "signed", **args)
    assert got["verified_signers"] == sorted(roster) and got["claim"] == data[40:56].hex()
    # A changed invariant with a recomputed public hash passes plain consistency.
    # It must still be rejected by the independent signature check.
    modified = bytearray(data)
    modified[36] = 2
    modified[56:88] = hashlib.sha256(data[:28] + bytes(4) + modified[28:56]).digest()
    assert checked(elf, 58, modified, "recomputed")["consensus_rounds"][0] == 1
    rejected = []
    for name, pay, updates, error in [
            ("modified", modified, {}, InvalidSignature),
            ("challenge", data, dict(challenge=bytes(b ^ 1 for b in challenge)), InvalidSignature),
            ("round", data, dict(round_index=1), InvalidSignature),
            ("epoch", data, dict(epoch=8), ValueError),
            ("enrollment", data, dict(keys={**keys, 303:keys[101]}), ValueError),
            ("missing", data, dict(signatures={}), ValueError),
            ("invalid_consensus", data, dict(round_index=1, signatures=signatures(1)), ValueError)]:
        try:
            h.run_attested_vote(elf, pay, 151, name, **(args | updates))
        except error as exc:
            if name == "invalid_consensus":
                assert "guest consistency" in str(exc)
            rejected.append(name)
        else:
            raise AssertionError(f"Should refuse {name}")
    return dict(**got, refused=rejected, public_checksum_only=True)


def factor_checks(elf, source):
    pay = bytearray(packet(source, "v151_op57_clean")[64:])
    expected = list(struct.unpack_from("<8H", pay, len(pay)-48))
    for i in range(8):
        struct.pack_into("<I", pay, 12, i)
        recovery = checked(elf, 57, pay, f"coordinate{i}")["primon_receiver_solve"]
        assert recovery["solution"] == expected and recovery["fallback_applied"]
    damaged = pay.copy()
    damaged[-48] ^= 1
    refused(elf, 57, damaged, "invalid_fallback")
    pay[-192:-176] = bytes(16)
    refused(elf, 57, pay, "nonunique")
    measurements = {}
    for label, low in zip("ABC", (diagonal.A, diagonal.B, diagonal.C), strict=True):
        for probe in (False, True):
            fixture = diagonal.fixture(low, diagonal.A, expose=probe)
            d = checked(elf, 57, fixture, f"fixture_{label}_{probe}")
            q = d["dpr_kernel_recomputed"]
            f = d["factor_check"]
            assert q["low_rank_dpr_q8"] == 1024 and q["diagnostic_only"]
            assert f["rounded_weight_sse_q24"] == sum(x*x for x in low[6:])
            assert f["rounded_weights_exact"] == (label == "A")
            assert f["probe_outputs_exact"] == (not probe or label == "A")
            assert f["dense_fallback_mask"] == int(probe and label != "A")
            assert d["first_step_flip"]["feedback"]["changed_mask"] == 15
            assert d["first_step_flip"]["independent"]["changed_mask"] == 1
            measurements[f"{label}_{probe}"] = f
    d = serial(source, "v151_op57_clean")
    return dict(recovered_all=8, correct_p0=expected[0], rejected=["invalid fallback", "singular"],
                synthetic=d["factor_check"], diagonal=measurements,
                change_masks={k:v["changed_mask"] for k, v in d["first_step_flip"].items()})


def mixed_checks(run, build, source):
    reg = serial(source, "v151_op42_registry")["modules"]
    mixed = neo.build(h, build)
    elf = mixed["elf_path"]
    wire = neo.wire_module()
    link = neo.connect(h, mixed, reg, wire)
    np = wire.np
    first = np.array([[1, -1], [2, 3]])
    second = np.array([[2, 1], [-1, 1]])
    x = np.array([[4, -2], [1, 3]])
    base = np.ones((2, 1), dtype="<f4")
    draft = base.copy()
    draft.view("<u4")[1, 0] += 1
    votes = np.array([[1, 1, 1], [-1, -1, -1], [1, 1, -1]])
    for seed in (17, 0xACCE5515):
        guarded, rolled = link.guard(base, draft, seed=seed)
        assert rolled.tolist() == [False, True] and guarded.tobytes() == base.tobytes()
        y = link.multiply(x, first, second, seed=seed)
        assert np.array_equal(y, x @ first @ second)
        assert not link.multiply(x, first, second, seed=seed, off=True).any()
        assert link.vote(votes, seed=seed).tolist() == [1, -1, 0]
        assert not link.vote(votes, control="stale", seed=seed).any()
    # Seal unguarded output before comparing the native and extended images.
    digest = sha(json.dumps(link.history, sort_keys=True, separators=(",", ":")).encode())
    (run / "external_sha256").write_text(digest + "\n")
    steps = [(op, data) for op, data, _ in link.rig.calls[:5]]
    good, projection = steps[1]
    inside = {}
    for op, encode in ((18, pipeline), (44, route)):
        for live in (False, True):
            before = [(55, h.build_op55_blind_mode0_payload()[0])] if live else []
            sequence = before + steps + [(42, b"")]
            tag = f"bound_{op}_{live}"
            raw, _, header = h.pack_holo_pkt(op, encode(sequence), 17, tag)
            r = h.run_kvm_raw_pkt(elf, raw, tag)
            h.verify_receipt(r, raw, op, 17, header, neo.RECEIPT)
            nested = r["stages"][len(before):-1]
            for got, saved in zip(nested, link.history[:5], strict=True):
                for row, ref in zip(got["rows"], saved["receipt"]["rows"], strict=True):
                    assert row["vector"] == ref["vector"]
                    if not live:
                        assert row == ref
            inside[tag] = sum(len(m["rows"]) for m in nested)
        msg, leaves = refused(elf, op, encode([(good, projection[:-4]), (42, b"")]), f"bad_neo_{op}")
        assert msg["leaf_refused"] and msg["failed_opcode"] == good and len(leaves) == 1
        assert leaves[0]["accepted"] is False and not leaves[0]["rows"]
    direct = bytearray(neo.packet(57, projection, 17))
    direct[24] ^= 1
    wrong = h.run_kvm_raw_pkt(elf, bytes(direct), "wrong_digest")["data"]
    assert wrong["accepted"] is False and not wrong["rows"] and wrong["tape_restored_exact"]
    pairs = 0
    for path in sorted(source.glob("v151_op*.holo.bin")):
        name = path.name.removesuffix(".holo.bin")
        if name == "v151_op42_registry":
            continue  # Extra private descriptors are checked separately.
        tag = "paired_" + name
        h.run_kvm_raw_pkt(elf, path.read_bytes(), tag)
        assert (source / (name+".serial.txt")).read_bytes() == (
            h.SCRATCH / "boots" / (tag+".serial.txt")).read_bytes(), name
        pairs += 1
    return dict(image=mixed["elf_sha256"], external_unit=mixed["unit_sha256"],
                source=neo.NEO_PIN, standalone_sha256=digest, projection=y.tolist(),
                standalone_calls=len(link.history), standalone_rows=sum(len(r["receipt"]["rows"]) for r in link.history),
                nested_rows=inside, native_pairs=pairs, registry=[len(reg), len(reg)+3])


# Statement selectors are intentionally version-specific. Omit one real
# inverse loop per module in a separate test image, with no production hook.
INVERSES = {
    52: "tape[(uint32_t)d] = tape[(uint32_t)d] - (uint32_t)(int32_t)g_p52_jx[b][(uint32_t)d];",
    53: "tape[2U * (uint32_t)n]      -= (uint32_t)(int32_t)xr_in[(uint32_t)n];",
    54: "tape[cell] -= (uint32_t)g_p54_qwz_d[p / L][p % L][c];",
    55: "tape[(uint32_t)i] -= (uint32_t)ph_sig[(uint32_t)i];",
    56: "tape[idx + (uint32_t)w] ^= g_p56_xor_raw[r][(uint32_t)w];",
    57: "tape[(uint32_t)i] -= (uint32_t)(int32_t)g_p57_x[s][(uint32_t)i];",
    58: "tape[64U + (uint32_t)i] -= (uint32_t)(int32_t)dv[(uint32_t)i];",
    59: "tape[ci] ^= sig;",
}


CONTRACT_CONTROLS = {
    52: ("v11_leaf_complete();", "(void)0;"),
    55: ("0xC1U, 0xC1U,", "0xC1U, 0x01U,"),
    57: ("tape[128U+i] ^= g_p57_mtp_draft[i];", "(void)0;"),
    58: ("v11_leaf_complete();", "v11_leaf_complete(); v11_leaf_complete();"),
    59: ("v11_leaf_complete();", "tape[4008U] ^= 1U; v11_leaf_complete();"),
}


def control_image(run, build, mode):
    assert mode in {"contract", "inverse", "suppress"}
    dest = run / mode
    dest.mkdir()
    files = [n for n in build["source_sha256"] if n.endswith(".c")]
    assert len(files) == 20 and files[12] == "plugin_codebook_head2head.c"
    objects = [run / Path(name).with_suffix(".o") for name in files]
    pattern = re.compile(r"\btape\[[^\]\n]+\]\s*(?:[+\-^]?=(?!=))[^;\n]+;")
    mutations = {}
    for i in range(12, 20):
        source = (h.V11_DIR / files[i]).read_text()
        op = 40+i
        if mode == "contract":
            if op not in CONTRACT_CONTROLS:
                continue
            old, new = CONTRACT_CONTROLS[op]
            assert source.count(old) == {57:2, 59:3}.get(op, 1), (files[i], old)
            count = 2 if op == 57 else 1
            source = source.replace(old, new, count)
        elif mode == "inverse":
            select = INVERSES[op]
            assert source.count(select) == (2 if op == 59 else 1)
            pos = source.rindex(select)
            source = source[:pos] + "do { if (0) " + select + " } while (0);" + source[pos+len(select):]
            count = 1
        else:
            source, count = pattern.subn(r"do { if (0) { \g<0> } } while (0);", source)
            assert count >= 2
        mutations[op] = count
        objects[i] = dest / objects[i].name
        subprocess.run(["gcc", *h.CFLAGS_V151, "-I", h.V11_DIR, "-x", "c", "-c", "-",
                        "-o", objects[i]], text=True, input=source, check=True)
    elf = dest / "control.elf"
    subprocess.run(["gcc", *h.CFLAGS_V151, "-T", run / "link_v151.ld", run / "multiboot_v151.o",
                    *objects, "-o", elf], check=True)
    return elf, mutations


def tape_controls(run, build):
    source = run / "boots"
    baseline = lambda tag: serial(source, "v151_op" + tag)
    elf, counts = control_image(run, build, "suppress")
    h.SCRATCH = elf.parent
    suppressed = {}
    for path in sorted(source.glob("v151_op*.holo.bin")):
        tag = path.name[7:].removesuffix(".holo.bin")
        if tag == "42_registry":
            continue
        raw = path.read_bytes()
        result = h.run_kvm_raw_pkt(elf, raw, "suppressed_" + tag)
        d = result["data"]
        assert d["tape_restored_exact"] and d["sha_tape_before"] == d["sha_tape_after"]
        assert d["initrd_sha256"] == sha(raw)
        suppressed[tag] = d
    assert len(suppressed) == 16
    # Check application answers, independently of diagnostic markers and hashes.
    for op, field in [("52_blind", "jspace_blind"), ("53_24sig", "cases"),
                      ("54_physics", "rmt"), ("55_compass_ord", "compass_escape"),
                      ("55_compass_swp", "compass_escape"), ("56_unsat_A", "hybrid_gf2_probsat"),
                      ("56_sat", "hybrid_gf2_probsat"), ("58_blind", "consensus_rounds"),
                      ("59_b16", "sign_graphs_exact"), ("59_primon92", "trans_inv_ok"),
                      ("59_w411", "states_exact"), ("44_self_heal", "final_bus")]:
        assert suppressed[op].get(field) != baseline(op)[field], (op, field)
    assert suppressed["57_clean"]["reject_reason"] == "invalid_primon_fallback"
    assert suppressed["57_poison"]["reject_reason"] == "invalid_primon_fallback"
    assert suppressed["58_blind"]["four_snapshot"]["t2_clean_score"] == 0
    print("Checking omitted inverses and rollback", flush=True)
    elf, _ = control_image(run, build, "inverse")
    h.SCRATCH = elf.parent
    cases = ["52_blind", "53_24sig", "54_physics", "55_compass_ord",
             "56_unsat_A", "57_clean", "58_blind", "59_b16"]
    rolled_back = {}
    for tag in cases:
        op = int(tag[:2])
        data = packet(source, "v151_op" + tag)[64:]
        if op == 55:
            data = h.build_op55_blind_mode0_payload()[0]
        steps = [(op, data), (42, b"")]
        for outer, encode in ((18, pipeline), (44, route)):
            msg, leaves = refused(elf, outer, encode(steps), f"dirty_{outer}_{op}")
            assert len(leaves) == 1 and not leaves[0]["tape_restored_exact"]
            assert msg["failed_opcode"] == op and msg["final_bus"] == [0]*8
            assert msg.get("stopped_on_dirty_stage", msg.get("stopped_on_dirty_node"))
            assert not msg["completed"]
        rolled_back[op] = [18, 44]
    print("Checking completion signals, bus masks and reserved tape", flush=True)
    elf, _ = control_image(run, build, "contract")
    h.SCRATCH = elf.parent
    # Omit just the readback pair here. Suppressing every OP57 store at
    # once also disables the modular solve, which would mask this effect.
    control = packet(source, "v151_op57_clean")
    changed = h.run_kvm_raw_pkt(elf, control, "prefix_only")["data"]
    assert changed["tape_restored_exact"] and changed["initrd_sha256"] == sha(control)
    assert changed["primon_receiver_solve"] == baseline("57_clean")["primon_receiver_solve"]
    assert changed["mtp_partial_rollback"]["accepted_prefix"] == 0
    contract = {52:"missing completion", 55:"undeclared bus change",
                58:"duplicate completion", 59:"reserved word changed"}
    for op in contract:
        tag = {52:"52_blind", 58:"58_blind", 59:"59_b16"}.get(op)
        data = packet(source, "v151_op"+tag)[64:] if tag else h.build_op55_blind_mode0_payload()[0]
        for outer, encode in ((18, pipeline), (44, route)):
            sequence = [(op, data), (42, b"")]
            msg, leaves = refused(elf, outer, encode(sequence), f"contract_{outer}_{op}")
            assert len(leaves) == 1 and leaves[0]["tape_restored_exact"]
            assert msg["failed_opcode"] == op and msg["final_bus"] == [0]*8
            assert msg.get("stages_ok", msg.get("nodes_executed")) == 0
            assert msg["bus_mask_violation"] == (op == 55)
            assert msg["leaf_refused"] == (op in (52, 58))
            assert msg.get("stopped_on_dirty_stage", msg.get("stopped_on_dirty_node")) == (op == 59)
    return dict(denied_in_both_routers=contract, suppressed_store_sites=counts,
                suppressed_programs=len(suppressed),
                omitted_inverse_rolled_back=rolled_back,
                suppressed_geometry=dict(b16=suppressed["59_b16"]["sign_graphs_exact"],
                                         translations=suppressed["59_primon92"]["trans_inv_ok"]),
                mtp_prefix_without_readback=changed["mtp_partial_rollback"]["accepted_prefix"],
                independent_diagnostic_only=True)


def run_suite():
    run = h.prepare_run()
    print(f"Regression workspace {run}", flush=True)
    build = h.compile_vm_v151(run)
    if h.main(build) != 0:
        raise RuntimeError("Native checks did not complete")
    source = run / "boots"
    stock = json.loads(h.OUT_JSON.read_text())
    chaos = stock["pillar1_12core_chaos_torture"]
    assert (chaos["verified_restorations"], chaos["rejected_before_init"], chaos["unverified"]) == (60, 12, 0)
    assert len(list(source.glob("*.serial.txt"))) == 89
    elf = build["elf_path"]
    h.SCRATCH = run / "regression"
    report = dict(build=build["elf_sha256"], sources=build["source_sha256"],
                  runner_sha256=stock["runner_sha256"], verified_negative=60, preinit=12, positive=17)
    print("Checking routing, numerical boundaries and fallback", flush=True)
    report["measurements"] = dict(physics=stock["pillar5_blind_physics"],
                                  readers=stock["pillar4_neo_primon_wave36"]["op52_matched_readers"])
    report["native"] = native_checks(elf, source)
    report["op57"] = factor_checks(elf, source)
    report["full_source_sha256"] = {name:sha((h.V11_DIR/name).read_bytes()) for name in report.pop("sources")}
    report["full_source_sha256"][h.V10_C_SRC.name] = sha(h.V10_C_SRC.read_bytes())
    report["attested_vote"] = check_attestation(elf, source)
    compat = checked(run / "v11_4tu_backcompat.elf", 42, b"", "compat")
    assert compat["n_registered_modules"] == 41
    print("Checking V7/V8 bus producers and consumers", flush=True)
    report["legacy"] = legacy_cases(h, run, run)
    for op, result in report["legacy"].items():
        assert not result["violation"] and not result["outside_mask"] and result["restored"]
        assert result["executed"][-1] == 42 and result["leaf_restored"]
    assert report["legacy"][32]["op18"]["stages_ok"] == 2
    if "--native-only" not in sys.argv:
        print("Checking NE15 standalone and both routers", flush=True)
        h.SCRATCH = run / "ne15"
        report["neo"] = mixed_checks(run, build, source)
    print("Checking application answers with work stores suppressed", flush=True)
    report["tape"] = tape_controls(run, build)
    return run, build, report


if __name__ == "__main__":
    run, build, report = run_suite()
    report["checks_sha256"] = sha(Path(__file__).read_bytes())
    packets = {str(p.relative_to(run)).removesuffix(".holo.bin"): sha(p.read_bytes())
               for p in run.rglob("*.holo.bin")}
    replies = {str(p.relative_to(run)).removesuffix(".serial.txt"): sha(p.read_bytes())
               for p in run.rglob("*.serial.txt")}
    assert packets.keys() == replies.keys()
    assert len(packets) == (222 if "neo" in report else 188), len(packets)
    report["boots"] = len(packets)
    report["packet_serial_sha256"] = sha(json.dumps(
        [(name, packets[name], replies[name]) for name in sorted(packets)],
        separators=(",", ":")).encode())
    report["images"] = {str(p.relative_to(run)): sha(p.read_bytes()) for p in run.rglob("*.elf")}
    report["host_sources"] = {p.name: sha(p.read_bytes()) for p in
                              (HERE / "replay.py", HERE / "neo_replay.py", Path(neo.__file__),
                               h.V11_DIR / "neo_v15_adapter.h")}
    dest = run / "regression.json"
    dest.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(f"PASS {report['boots']} boots. Receipt {dest}")
