"""Offline exact-byte test of the prospective guest seal on pinned QEMU records.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: quantify side information and test transcript reconstruction before guest deployment
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: full 4096-word state and 4000-word work prefix inside OP18
TAPE-NATIVE LOOP: verify each committed result, reconstruct and check closure evidence
REPRO: python -B -W error v16/check_seal.py --help
HARDWARE DEPENDENCY: none beyond the recorded QEMU receipts
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import seal

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent/"audit_v15_1"


def sha(data):
    return seal.digest(data).hex()


def read(root, name):
    return tuple((root/(name+ext)).read_bytes() for ext in (".holo.bin",".serial.txt"))


def regression(root):
    manifest = []
    for path in sorted(root.rglob("*.holo.bin")):
        name = str(path.relative_to(root)).removesuffix(".holo.bin")
        manifest.append((name, *map(sha, read(root,name))))
    checksum = sha(json.dumps(sorted(manifest), separators=(",",":")).encode())
    control = json.loads((AUDIT/"guarded_regression_receipt.json").read_text())
    seal.require(len(manifest)==222 and checksum == control["packet_serial_sha256"],
                 "Wrong 222-packet control")
    return {name:(p,r) for name,p,r in manifest}


def bad(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Accepted altered receipt")


def change(data, byte, bit=0):
    out = bytearray(data)
    out[byte] ^= 1 << bit
    return bytes(out)


def fault_checks(single, batch):
    packet,raw,wire = single
    for i in range(8*len(wire)):
        bad(seal.decode, packet, change(wire,i//8,i%8))
    for i in range(len(wire)):
        bad(seal.decode, packet, wire[:i])
    bad(seal.decode, packet, wire+b"\0")
    for idx in (0, 12, 20, 24, 56, 60, 64, 80, 64+4112, 64+4880, 64+5712, len(packet)-1):
        bad(seal.decode, change(packet, idx), wire)
    # Even with a fresh seal over edited raw bytes, the delivered results
    # must still describe the actual packet and every verified value.
    edits = [b"disp_clean_q12", b"l1_after", b"single_limb_kill_steps_changed",
             b"low_rank_dpr_q8", b"accepted_prefix", b"semantic_sha256",
             b"sha_tape_after", b"dense_fallback_mask", b"weight_energy_q24",
             b"selected_sha256", b"verified_rows", b"p0"]
    for key in edits:
        marker = b'"'+key+b'":'
        pos = raw.index(marker)+len(marker)
        if raw[pos:pos+1] == b'"':
            pos += 1
        edited = raw[:pos]+(b"2" if raw[pos:pos+1] == b"1" else b"1")+raw[pos+1:]
        bad(seal.verify_raw, packet, edited)
    packet,raw,wire = batch
    n = seal.RESULT.size
    swapped = wire[:4]+wire[4+n:4+2*n]+wire[4:4+n]+wire[4+2*n:]
    seal.require(swapped != wire, "Need different first two results")
    bad(seal.decode, packet, swapped)
    bad(seal.decode, packet, wire[:-32-n]+wire[-32:])
    bad(seal.decode, packet, wire[:-32]+wire[4:4+n]+wire[-32:])
    bad(seal.verify_raw, packet, raw+raw)
    bad(seal.verify_raw, packet, raw.replace(b'"completed":true', b'"completed":false'))
    # Move whole valid payloads without changing the packet digest in the answer.
    step = 8+seal.PAYLOAD
    moved = packet[:68]+packet[68+step:68+2*step]+packet[68:68+step]+packet[68+2*step:]
    bad(seal.decode, moved, wire)
    return dict(single_bit_flips=8*len(single[2]), truncated_frames=len(single[2]),
                extended_frames=1, packet_edits=12, recomputed_seal_edits=len(edits), batch_edits=6)


def experiment(original, focused, comparison):
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    pins = regression(original)
    direct = json.loads((AUDIT/"guarded_feedback_receipt.json").read_text())
    extra = {"boots/"+name:tuple(digests) for name,digests in direct["packet_serial"].items()}
    matches, refusals, unrelated = [], [], 0
    for root, files in ((original,pins),(focused,extra)):
        for name, checks in files.items():
            packet,raw = read(root,name)
            seal.require((sha(packet),sha(raw))==checks,"Packet or response drift")
            try:
                seal.parse(packet)
            except ValueError:
                unrelated += 1
                continue
            # This known fault build suppresses the tentative token prefix.
            if name == "contract/boots/prefix_only" or b'"rejected":true' in raw:
                bad(seal.verify_raw, packet, raw)
                refusals.append(name)
                continue
            seal.verify_raw(packet,raw)
            matches.append(name)
            if name == "boots/v151_op57_clean":
                single = (packet,raw,seal.wire_from_transcript(packet,raw))
    seal.require(len(matches) == 25 and len(refusals) == 8 and unrelated == 204,
                 "The scope of the eligible subset changed")
    pairs = json.loads((HERE/"revision_comparison.json").read_text())["trials"]
    rows = []
    for trial in pairs:
        name = f'v16/boots/comparison_{trial["seed"]}'
        packet,raw = read(comparison,name)
        row = trial["rows"]["v16"]
        seal.require([sha(packet)] == row["packet_sha256"] and [sha(raw)] == row["serial_sha256"],
                     "Unmatched direct-comparison replay")
        wire = seal.wire_from_transcript(packet,raw)
        timings = []
        for _ in range(7):
            start = time.perf_counter_ns()
            answer = seal.decode(packet, wire)
            timings.append(time.perf_counter_ns()-start)
            seal.require(answer == raw, "Wrong decoded bytes")
        rows.append(dict(seed=trial["seed"], raw_bytes=len(raw), frame_bytes=len(wire),
                         wire_sha256=sha(wire), packet_sha256=sha(packet), serial_sha256=sha(raw),
                         decode_ns=timings, ratio=len(raw)/len(wire)))
        if len(rows)==1:
            first = packet,raw,wire
    changes = fault_checks(single,first)
    files = [Path(__file__),Path(seal.__file__), HERE/"revision_comparison.json",
             AUDIT/"guarded_regression_receipt.json", AUDIT/"guarded_feedback_receipt.json"]
    return dict(scope="Offline reconstruction from original QEMU records. No guest execution timed.",
                sources={p.name:sha(p.read_bytes()) for p in files},
                inspected=237, unrelated=unrelated, successful=matches, negative=refusals,
                direct_bytes=len(single[1]), direct_frame_bytes=len(single[2]),
                faults=changes, paired=rows, median_byte_ratio=statistics.median(row["ratio"] for row in rows),
                median_decode_ns=statistics.median(statistics.median(row["decode_ns"]) for row in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("regression","focused","comparison"):
        p.add_argument("--"+name, type=Path, required=True, help="Root of an existing verified run")
    paths = p.parse_args()
    result = experiment(paths.regression, paths.focused, paths.comparison)
    print(json.dumps(result, sort_keys=True, indent=2))
