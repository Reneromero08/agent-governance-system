"""Independent replay of NEO-20261215133743. No model or network needed.

FRAME: readout (OFF-FRAME, independent audit)
MOONSHOT_BRANCH: V15.1 audit
CORE_TARGET: OP57 rank-six diagnostics and external dispatch
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 dirty words per boot, 32 by 32 Q12 diagonals
TAPE-NATIVE LOOP: initialize, add inputs, recover outputs, undo, verify SHA-256
REPRO: python -B -W error audit_v15_1/neo_replay.py (see NEO_133743.md)
HARDWARE DEPENDENCY: none beyond local QEMU/KVM
"""

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import ModuleType


HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent
LAB = BRIDGE.parents[4]
AGS = LAB.parents[1]
NEO = Path(os.environ.get("NEO_ROOT", AGS.parent / "Neo3000"))
V151 = "9e0092a3ee72e94ba55e7fd58d99a32acea482ca"
V15 = "46d75a34f2552c53f7ed4d8327ac8edf92df995a"
NEO_PIN = "1d9be426b0fd09cad2814a1c1a32d56fa232b0fa"
CARD_PIN = "897cf009b7ea0cfc35254a5d9fcd28570f77e080"
NEO_DIR = "tools/qwen35-small-probe/qtape/holo/v15/"
BETA = "lab/neo-v15-j-20261215-beta.json"
IDS = {55: 155, 57: 157, 58: 158}  # Audit-only transport IDs, no reservation.
A = [4096] * 4 + [0] * 28
B = [4096] + [790] * 28 + [0] * 3
C = [3840] + [768] * 25 + [384] * 4 + [0] * 2


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(repo, rev, path):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", repo,
                                    "show", rev + ":" + str(path)])


def neo(name):
    return read(NEO, NEO_PIN, NEO_DIR + name)


def inputs():
    assert (LAB / ".agent-root").read_text().strip() == "ags-lab-root-v1"
    assert LAB.relative_to(AGS).as_posix() == "THOUGHT/LAB"
    card = LAB / "_refactor/handoffs/NEO-20261215133743.md"
    assert card.read_bytes() == read(AGS, CARD_PIN, card.relative_to(AGS))
    pins = re.findall(r"^\*\*Artifact\*\* (\w+) (.+)$", card.read_text(), re.M)
    assert len(pins) == 4
    for blob, path in pins:
        actual = subprocess.check_output(["git", "hash-object", LAB / path], text=True)
        assert actual.strip() == blob, path
    host = BRIDGE / "unite_4pillars_grand_v15_1.py"
    result = host.with_name(host.stem + "_results.json")
    manifest = json.loads(read(AGS, V151, result.relative_to(AGS)))["build"]
    assert len(manifest["source_sha256"]) == 21
    for path in [host, BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c",
                 *(BRIDGE / "v11_modular_core" / name for name in manifest["source_sha256"])]:
        assert path.read_bytes() == read(AGS, V151, path.relative_to(AGS)), path
    return manifest, dict(ags=V151, vote_helper=V15, neo=NEO_PIN, handoff=CARD_PIN,
                          handoff_sha256=sha(card.read_bytes()), artifacts_verified=len(pins),
                          source_entries_verified=21, verifier_sha256=sha(Path(__file__).read_bytes()))


def setup():
    if not sys.dont_write_bytecode or not __debug__:
        raise SystemExit("Use python -B without -O")
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", scratch], text=True)
    if scratch.name != "payload" or "Scratch" not in scratch.parts or fs.strip() in ("tmpfs", "ramfs", ""):
        raise SystemExit("Use a fresh disk-backed managed Scratch allocation")
    run = Path(tempfile.mkdtemp(prefix="neo_133743_", dir=scratch))
    os.environ.update(TEMP=str(scratch), TMP=str(scratch), XDG_CACHE_HOME=str(scratch / "cache"),
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.nice(15)
    subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=True)
    sys.path.insert(0, str(BRIDGE))
    import unite_4pillars_grand_v15_1 as h

    h.SCRATCH = run
    h.OUT_JSON = run / "unused.json"
    return h, run


def spectrum(d):
    assert len(d) == 32 and d == sorted(d, reverse=True) and min(d) >= 0
    power = sum(s*s for s in d)
    ratio = Fraction(power**2, sum(s**4 for s in d))
    loss = Fraction(sum(s*s for s in d[6:]), power)
    g = [s*s >> 12 for s in d]
    num, den = sum(g)**2, sum(v*v for v in g)
    gram = Fraction(num, den)
    while num > 0xffffff or den > 0xffffffff:
        num, den = num >> 1, den >> 1
    return dict(rank=sum(bool(s) for s in d), real_pr=float(ratio), ratio=str(ratio),
                gram_pr=float(gram), predicted_q8=(num*256)//den,
                discarded_fraction=str(loss), relative_error=math.sqrt(loss))


def beta():
    raw = read(NEO, NEO_PIN, BETA)
    assert raw == read(NEO, "cd9fb73a259aa2d28d01b415c44697e39c6c2c05", BETA)
    b = json.loads(raw)
    s = b["spectrum"]
    assert len(s) == 16 and sorted(s, reverse=True) == s
    mass = math.fsum(q*q for q in s)
    pr = mass**2 / math.fsum(q**4 for q in s)
    discarded = math.fsum(q*q for q in s[6:]) / mass
    arm = b["arms"]["rank6"]
    assert abs(discarded-arm["discarded"]) < 1e-14 and round(pr, 4) == 4.5813
    assert arm["hidden"]["equal_rows"] == 0 and round(arm["hidden"]["relative"], 5) == 0.48165
    assert arm["hidden_guard"]["rolled"] == arm["guarded"]["equal_rows"] == 32
    return dict(source=BETA, sha256=sha(raw), recomputed_pr=pr, discarded_mass=discarded,
                relative_matrix_error=math.sqrt(discarded), saved_gate_relative=arm["gate"]["relative"],
                saved_final_relative=arm["hidden"]["relative"], saved_exact_rows=arm["hidden"]["equal_rows"],
                saved_changed_words=arm["hidden"]["changed_words"], saved_guarded_exact=32,
                model_rerun=False)


def external_unit(core):
    # Rebuild the compatibility experiment independently. No AGS or NEO source edits.
    v15 = read(AGS, V15, (core / "plugin_taskholo_commonsense.c").relative_to(AGS))
    vote = b"\n".join(v15.splitlines()[47:64])
    assert vote.startswith(b"typedef struct {") and vote.endswith(b"\n}")
    unit = b'#include "holo_v11_abi.h"\n' + vote + b"\n" + neo("vector.c") + b"\n"
    registrations = []
    for op, private in IDS.items():
        unit += f"""
static void ext_{op}(volatile uint32_t *t, volatile uint32_t *kill,
    const uint8_t *pay, uint32_t n, const uint8_t before[32], const uint8_t initrd[32],
    const uint8_t tag[32], uint32_t bytes, const uint8_t abc[32]) {{
    (void)kill; (void)bytes; (void)abc;
    neo_vector({op}U,t,pay,n,before,initrd,tag);
}}
""".encode()
        registrations.append(f"""
    HoloModuleDesc d{op} = {{{private}U,"NEO_AUDIT_{op}",0U,3071U,3072U,0U,0U,
        HOLO_RET_EXACT_SHA256,HOLO_CAP_POLICY_NONE,0U,0U,ext_{op}}};
    (void)v11_register_module(&d{op});
""")
    return unit + ("void v11_register_external_modules(void) {" +
                   "".join(registrations) + "}\n").encode()


def build(h, run, manifest):
    stock = h.compile_vm_v151(run)
    assert stock["source_sha256"] == manifest["source_sha256"]
    assert stock["elf_sha256"] == manifest["elf_sha256"]
    obj, mixed = run / "neo_external.o", run / "mixed.elf"
    unit = external_unit(h.V11_DIR)
    gcc = ["gcc", *h.CFLAGS_V151]
    subprocess.run([*gcc, f"-I{h.V11_DIR}", "-x", "c", "-c", "-", "-o", obj],
                   input=unit, check=True)
    objs = [run / Path(k).with_suffix(".o") for k in stock["source_sha256"] if k.endswith(".c")]
    subprocess.run([*gcc, "-T", run / "link_v151.ld", run / "multiboot_v151.o",
                    *objs, obj, "-o", mixed], check=True)
    assert not subprocess.check_output(["nm", "-u", mixed]).strip()
    symbols = subprocess.check_output(["nm", mixed], text=True)
    checked = ["run_op_factored_neural_patch", "run_op_taskholo_commonsense",
               "run_op_frontier_unify", "neo_vector", "v11_register_external_modules"]
    for k in checked:
        assert re.search(r" [tT] " + k + "$", symbols, re.M), k
    assert " T v11_register_external_modules\n" in symbols
    old = neo("build_guest.py")
    anchor = b"64U + hdr.payload_bytes > pkt_len"
    assert anchor in old and anchor not in (h.V11_DIR / "v11_core_registry.c").read_bytes()
    assert b"pay_len!=1160U" in old and b'n_registered_modules"]==56' in neo("wire.py")
    info = dict(stock_sha256=stock["elf_sha256"], mixed_sha256=sha(mixed.read_bytes()),
                extra_unit_sha256=sha(unit), neo_vector_sha256=sha(neo("vector.c")),
                wire_sha256=sha(neo("wire.py")), checked_symbols=checked, undefined_symbols=0)
    return stock["elf_path"], mixed, info


def fixture(diag, other, active=4, expose=False):
    """Top-six diagonal truncation, with explicit probes of retained and omitted axes."""
    p = bytearray(5984)
    struct.pack_into("<4I", p, 0, 0x3137354E, 4, 800, 255)
    for i in range(32):
        struct.pack_into("<h", p, 16 + 66*i, diag[i])
        struct.pack_into("<h", p, 2064 + 66*i, other[i])
    for i in range(6):
        struct.pack_into("<h", p, 4112 + 66*i, diag[i])   # SVh
        struct.pack_into("<h", p, 4496 + 14*i, 4096)      # U
    for row in range(4):
        # Four distinct inputs. Only coordinate 0 affects the bit-6 perturbation.
        off = 4880 + 64*row
        if row < active:
            struct.pack_into("<h", p, off, 4096)
        if row:
            struct.pack_into("<h", p, off + 2*row, 4096)
        elif not active:
            struct.pack_into("<h", p, off + 2, -4096)
    if expose:
        struct.pack_into("<h", p, 4880 + 2*7, 4096)
    # Use a nonsingular identity for the unrelated GF(65521) block.
    for i in range(8):
        struct.pack_into("<H", p, 5792 + 18*i, 1)
    p[-32:] = hashlib.sha256(p[16:2064]).digest()
    return bytes(p)


def boot(h, elf, pkt, name, log, stages=None):
    for suffix in (".serial.txt", ".holo.bin"):
        assert not (h.SCRATCH / "boots" / (name + suffix)).exists()
    res = h.run_kvm_raw_pkt(elf, pkt, name)
    assert len(res["all_json"]) == 1
    if stages is None:
        assert not res["stages"]
    else:
        stages.extend(res["stages"])
    msg = res["data"]
    assert msg.get("rejected") is not True and msg["initrd_sha256"] == sha(pkt), name
    s = int.from_bytes(pkt[56:60], "little")
    digest = hashlib.sha256()
    for _ in range(4096):
        s = (s * 1664525 + 1013904223) % (1 << 32)
        digest.update(s.to_bytes(4, "little"))
    assert msg["sha_tape_before"] == msg["sha_tape_after"] == digest.hexdigest()
    assert msg["tape_restored_exact"] is True
    log[name] = [sha(pkt), sha((h.SCRATCH / "boots" / (name + ".serial.txt")).read_bytes())]
    return msg


def native(h, elf, op, data, name, log, suffix):
    pkt, _, tag = h.pack_holo_pkt(op, data, 0x15100000 + op, name)
    msg = boot(h, elf, pkt, name + suffix, log)
    assert msg["mb_magic_ok"] and msg["holo_json_sha256"] == tag and msg["opcode"] == op
    return msg


def private(h, mixed, log):
    # Keep NEO's logical Link.run and numerical checkers. Map the transport only.
    wire = ModuleType("pinned_wire")
    exec(compile(neo("wire.py"), "pinned_wire.py", "exec"), wire.__dict__)
    assert wire.ELF != sha(mixed.read_bytes())
    seen = []

    class Transport:
        def boot(self, op, data, seed):
            outer = IDS[op]
            pkt = struct.pack("<8sIIII32sII", b"HOLO140\0", 1, outer, 0, len(data),
                              hashlib.sha256(data).digest(), seed, 0) + data
            name = f"neo_{outer}_{len(seen)}"
            msg = boot(h, mixed, pkt, name, log)
            assert msg["accepted"] and msg["opcode"] == op != outer
            seen.append(dict(request_id=outer, reported_opcode=msg["opcode"], seed=seed,
                             rows=len(msg["rows"]), packet_sha256=sha(pkt)))
            return (msg,), sha(pkt)

    class AuditLink(wire.Link):
        # OP42 and image are checked here against the new build, outside the V15 initializer.
        def __init__(self):
            self.rig = Transport()
            self.history = []

    np = wire.np
    link = AuditLink()
    first = np.array([[1, -1], [2, 3]])
    second = np.array([[2, 1], [-1, 1]])
    x = np.array([[4, -2], [1, 3]])
    base = np.array([[1.], [1.]], dtype="<f4")
    draft = base.copy()
    draft.view("<u4")[1, 0] += 1
    votes = np.array([[1, 1, 1], [-1, -1, -1], [1, 1, -1]])
    for seed in [17, 0xACCE5515]:
        out, rolled = link.guard(base, draft, seed=seed)
        assert rolled.tolist() == [False, True] and out.tobytes() == base.tobytes()
        y = link.multiply(x, first, second, seed=seed)
        assert np.array_equal(y, x @ first @ second)
        assert not link.multiply(x, first, second, seed=seed, off=True).any()
        assert link.vote(votes, seed=seed).tolist() == [1, -1, 0]
        assert not link.vote(votes, control="stale", seed=seed).any()
    digest = sha(json.dumps(link.history, sort_keys=True, separators=(",", ":")).encode())
    return dict(calls=seen, private_receipt_sha256=digest, total_rows=sum(d["rows"] for d in seen),
                guard_rolled=rolled.tolist(), projection=y.tolist(), suppression_zero=True,
                votes=[1, -1, 0], stale_votes=[0]*3, outer_equals_reported=0,
                wire_v15_guest_pin=wire.ELF, wire_v15_constructor_compatible=False)


def composition(h, mixed, log):
    """Use the ordinary AGS OP18 envelope on the same standalone operands."""
    results = {}
    for op, src in [(57, "native_57_mixed"), (IDS[57], "neo_157_1")]:
        standalone = (h.SCRATCH / "boots" / (src + ".holo.bin")).read_bytes()
        data = standalone[64:]
        assert struct.unpack_from("<I", standalone, 12)[0] == op and len(data) % 4 == 0
        seed, = struct.unpack_from("<I", standalone, 56)
        body = struct.pack("<3I", 1, op, len(data)) + data
        name = f"pipeline_{op}"
        packet, _, tag = h.pack_holo_pkt(18, body, seed, name)
        stages = []
        parent = boot(h, mixed, packet, name, log, stages)
        child, = stages
        assert parent["opcode"] == 18 and parent["preflight_ok"] and parent["mb_magic_ok"]
        assert parent["stage_opcodes"] == [op] and parent["stages_ok"] == 1
        assert parent["sha_work_before"] == h.expected_tape_sha(seed, 4000)
        assert child["sha_tape_before"] == parent["sha_work_before"]
        if op == 57:
            assert child["tape_restored_exact"] and child["factored_causal"]["steps_same_tape"] == 4
            assert child["sha_tape_after"] == parent["sha_work_before"]
        else:
            assert tag != sha(data) and standalone[24:56].hex() == sha(data)
            assert child["accepted"] is False and child["rows"] == []
            assert child["sha_tape_after"] == parent["sha_tape_after"]
            assert child["tape_restored_exact"] is False
        results[str(op)] = dict(outer_stages_ok=parent["stages_ok"], outer_restored=True,
                                inner_restored=child["tape_restored_exact"], inner_op=child["opcode"],
                                inner_accepted=child.get("accepted"), input_sha256=sha(data),
                                rows=len(child["rows"]) if "rows" in child else None,
                                tag_is_payload_sha256=tag == sha(data))
    return results


def main():
    manifest, pins = inputs()
    spec = {name: spectrum(d) for name, d in zip("ABC", [A, B, C])}
    assert spec["A"]["ratio"] == spec["C"]["ratio"] == "4"
    assert spec["C"]["discarded_fraction"] == "7/17"
    assert round(100*spec["B"]["relative_error"], 4) == 64.7363
    assert all(d["predicted_q8"] == 1024 for d in spec.values())
    measured = beta()
    h, run = setup()
    stock, mixed, compiled = build(h, run, manifest)
    log = {}
    regs = [native(h, elf, 42, b"", "registry", log, suffix)
            for elf, suffix in [(stock, "_stock"), (mixed, "_mixed")]]
    assert [r["n_registered_modules"] for r in regs] == [57, 60]
    assert regs[0]["modules"] == regs[1]["modules"][:57]
    added = regs[1]["modules"][57:]
    assert [d["op"] for d in added] == list(IDS.values())
    assert len(set(d["op"] for d in regs[1]["modules"])) == 60
    ext = private(h, mixed, log)
    # Record the standalone vector receipts before comparing native outputs.
    (run / "external_digest.txt").write_text(ext["private_receipt_sha256"] + "\n")
    probes = {
        "A_B": (fixture(A, B), 4, 0),
        "B_A": (fixture(B, A), 4, 0),
        "B_tail": (fixture(B, A, expose=True), 4, 790),
        "C_A": (fixture(C, A), 4, 0),
        "C_tail": (fixture(C, A, expose=True), 4, 768),
        "A_first": (fixture(A, B, active=1), 1, 0),
        "A_none": (fixture(A, B, active=0), 0, 0),
    }
    cases = {k: (57, p[0]) for k, p in probes.items()}
    weights, _ = h.u3.train_eigen_buddy_log1p()
    cases.update(native_55=(55, h.build_op55_blind_mode0_payload()[0]),
                 native_57=(57, h.build_op57_blind_payload(weights)[0]),
                 native_58=(58, h.build_op58_blind_payload()[0]))
    cases.update({f"native_59_{i}": (59, p) for i, p in enumerate(h.build_op59_payloads())})
    checks = {}
    for name, (op, data) in cases.items():
        left = native(h, stock, op, data, name, log, "_stock")
        right = native(h, mixed, op, data, name, log, "_mixed")
        assert left == right and log[name + "_stock"] == log[name + "_mixed"], name
        if name in probes:
            _, changed, err = probes[name]
            dpr, causal = left["dpr_kernel_recomputed"], left["factored_causal"]
            assert dpr == dict(low_rank_dpr_q8=1024, full_rank_dpr_q8=1024,
                               low_accepted=True, full_rejected=False)
            assert causal["single_limb_kill_steps_changed"] == changed
            assert causal["max_dense_err_q12"] == err
            checks[name] = dict(q8=[dpr["low_rank_dpr_q8"], dpr["full_rank_dpr_q8"]],
                                low_accepted=dpr["low_accepted"], changed_steps=changed, max_err_q12=err)
    pipeline = composition(h, mixed, log)
    assert pins == inputs()[1] and len(log) == 40
    receipt = dict(pins=pins, build=compiled, spectrum=spec, qwen_beta=measured,
                   registry=dict(stock=57, mixed=60, added=added), external=ext, op57=checks,
                   pipeline=pipeline,
                   identical_native_serial=list(cases), verified_boots=len(log),
                   packet_serial_manifest_sha256=sha(json.dumps(log, sort_keys=True).encode()))
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
