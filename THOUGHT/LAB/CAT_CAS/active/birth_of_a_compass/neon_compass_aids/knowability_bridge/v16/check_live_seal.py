"""Replay the complete sealed image, including negative and full-text cases.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: require integrity and paired wall-time evidence before selecting a transport
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words plus one streamed digest, no receipt cache in guest
TAPE-NATIVE LOOP: execute, uncompute, seal, reconstruct and check every byte before acceptance
REPRO: python -B -W error v16/check_live_seal.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import struct
import time

import seal
import seal_build as build
from seal import require
from seal_build import CONTROL, HERE, PLUGIN, SERIAL

AUDIT = HERE.parent/"audit_v15_1"
FOCUSED = json.loads((AUDIT/"guarded_feedback_receipt.json").read_text())


def sha(data):
    return seal.digest(data).hex()


def byte_launcher(h, dest):
    """Reuse the exact pinned launch prefix, stopping before its ASCII decoder."""
    text = build.pin(Path(h.__file__),CONTROL["runner_sha256"])
    start = text.index("def run_kvm_raw_pkt(")
    stop = text.index('    raw = serial.read_text(encoding="ascii"', start)
    body = text[start:stop]+"    return proc.returncode, serial.read_bytes()\n"
    namespace = dict(vars(h), SCRATCH=dest)
    exec(compile(body, "<pinned V15.1 launcher>", "exec"), namespace)
    return namespace["run_kvm_raw_pkt"]


def expected_wire(packet, raw):
    """Eligibility depends on the complete, ordered input and a successful OP57."""
    try:
        seal.parse(packet)
    except ValueError:
        return raw
    if b'"guarded_feedback"' not in raw:
        return raw
    return seal.wire_from_transcript(packet, raw)


def compare_reference(name, packet, raw, rc, wire):
    expect = expected_wire(packet, raw)
    require(rc == (3 if b'"tape_initialized":false' in raw else 1), "Unexpected exit at "+name)
    require(wire == expect, "Wire mismatch at "+name)
    if expect == raw:
        return "original"
    if name == "contract/boots/prefix_only":
        try:
            seal.decode(packet, wire)
        except ValueError as exc:
            require(str(exc)=="Guest transcript mismatch", "Unexpected control failure")
            return "controlled_mismatch"
        raise ValueError("Tentative-prefix omission was accepted")
    require(seal.decode(packet,wire)==raw,"Reconstruction diverged at "+name)
    return "sealed"


def make_images(run, base, elf):
    from check_dispatch import faults
    from stage_search import link
    dest = elf.parent
    imgs = {"native":elf}
    for name in ("ne15","compat","suppress","inverse","contract"):
        folder = dest
        if name in ("suppress","inverse","contract"):
            folder = dest/name
            folder.mkdir()
            op57 = Path(PLUGIN).with_suffix(".o").name
            for p in (run/name).glob("*.o"):
                if p.name != op57:
                    os.link(p,folder/p.name)
            os.link(dest/"v11_legacy_ops.o",folder/"v11_legacy_ops.o")
            build.compile_unit(build.plugin(faults(name)),folder/op57)
        imgs[name] = link(run,base["source_sha256"],dest/"v11_core_registry.o",dest/(name+".elf"),
                          overrides=folder,compat=name=="compat",mixed=name=="ne15")
    return imgs


def fixture(seed):
    """New signed weights, PLV trials, token prefixes, invertible systems and poisoned solves."""
    rng = random.Random(seed)
    for j in range(16):
        b = bytearray(5984)
        struct.pack_into("<4I", b, 0, 0x3137354E, 1+j%4, rng.randrange(4097), j if j<8 else 255)
        for offset, count, limit in ((16,1024,800), (2064,1024,32767), (4112,384,950),
                                     (4880,128,4096), (5136,288,3000), (5728,16,32767)):
            values = [rng.randint(-limit-1,limit) for _ in range(count)]
            if offset == 16 and j%2:
                values = [v if rng.randrange(16)==0 else 0 for v in values]
            struct.pack_into(f"<{count}h", b, offset, *values)
        struct.pack_into("<4i", b, 5712, *(rng.randint(-2**31,2**31-1) for _ in range(4)))
        draft = [rng.getrandbits(32) for _ in range(4)]
        target = draft.copy()
        if j%5 < 4:
            target[j%5] ^= 1
        struct.pack_into("<8I", b, 5760, *draft, *target)
        # Unit lower triangular followed by a row permutation is invertible.
        a = [[rng.randrange(seal.PRIME) if c<r else int(c==r) for c in range(8)] for r in range(8)]
        rng.shuffle(a)
        x = [rng.randrange(seal.PRIME) for _ in a]
        y = [sum(u*v for u,v in zip(row,x))%seal.PRIME for row in a]
        struct.pack_into("<80H",b,5792,*itertools.chain.from_iterable(a),*y,*x)
        b[-32:] = seal.digest(b[16:2064])
        yield bytes(b)


def parsed(tag, rc, raw):
    lines = raw.splitlines()
    require(rc==1 and len(lines)==51,"Expected 16 successful stages and the outer receipt")
    messages = [json.loads(lines[i]) for i in range(1,len(lines),3)]
    require(b"".join(seal.frame(m,i<16) for i,m in enumerate(messages))==raw,
            "Unexpected serial framing")
    return dict(tag=tag,rc=rc,stages=messages[:-1],data=messages[-1],all_json=messages[-1:])


def pair(i, order, launch, images, h, ancestor):
    from batch_search import pipeline
    seed = 0xDB570000+i
    jobs = list(fixture(seed))
    results, common, guarded = {},set(),set()
    for name in order:
        host = ancestor if name=="r2" else h
        start = time.perf_counter_ns()
        body = pipeline([(57,data) for data in jobs])
        packet,checksum,header = host.pack_holo_pkt(18,body,seed,f"sealed_{i}")
        rc, wire = launch(images[name],packet,f"{name}_{i}")
        arrived = time.perf_counter_ns()
        raw = seal.decode(packet,wire) if name=="seal" else wire
        decoded = time.perf_counter_ns()
        obs = parsed(name,rc,raw)
        host.verify_receipt(obs,packet,18,seed,header)
        normal = time.perf_counter_ns()
        if name=="serial":
            seal.verify_raw(packet,raw)
        strict = time.perf_counter_ns()
        results[name] = dict(wall_ns=normal-start, strict_ns=strict-start if name!="r2" else None,
                             launch_collect_ns=arrived-start, decode_ns=decoded-arrived,
                             packet_sha256=checksum,wire_sha256=sha(wire),serial_sha256=sha(raw),
                             wire_bytes=len(wire),serial_bytes=len(raw))
        if name!="r2":
            guarded.add(sha(raw))
        shared = [{k:v for k,v in m.items() if k!="guarded_feedback"} for m in obs["stages"]]
        common.add(sha(json.dumps([obs["data"],shared],sort_keys=True).encode()))
    require(len(guarded)==1 and len(common)==1,"Shared fields changed")
    require(len({v["packet_sha256"] for v in results.values()})==1,"Input packet changed")
    print("Pair",i,{k:round(v["wall_ns"]/1e6,2) for k,v in results.items()},flush=True)
    return dict(seed=seed, order=order, rows=results, common_sha256=common.pop())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, help="Existing verified 222-boot run in this TMPDIR")
    opt = p.parse_args()
    import check_stage as gate
    import compare_revision
    import serial_search as uart
    from stage_search import bs,h
    r = bs.gf.r
    if opt.reference:
        ref = opt.reference.resolve(strict=True)
        require(ref.parent == Path(os.environ["TMPDIR"]).resolve(strict=True), "Wrong allocation")
        gate.manifest(ref)
        run = h.prepare_run()
        base = h.compile_vm_v151(run)
        r.neo.build(h,base)
        for mode in ("inverse","suppress","contract"):
            r.control_image(run,base,mode)
    else:
        run,base,_ = r.run_suite()
        ref = run
    print("Seal verification workspace",run,flush=True)
    rows,manifest = gate.manifest(ref)
    for name,digest in CONTROL["images"].items():
        require(sha((run/name).read_bytes())==digest,"Wrong control image "+name)
    parent = uart.build(run,base,SERIAL["burst"])
    elf = build.build(run,base,parent)
    imgs = make_images(run,base,elf)
    launch = byte_launcher(h,elf.parent/"replayed")

    def replay(item):
        i,(name,pin,answer) = item
        key = "compat" if name=="regression/boots/compat" else name.split("/")[0]
        packet = (ref/(name+".holo.bin")).read_bytes()
        plain = (ref/(name+".serial.txt")).read_bytes()
        require((sha(packet),sha(plain))==(pin,answer),"Reference changed at "+name)
        rc,wire = launch(imgs.get(key,elf),packet,f"replay_{i}",core_id=i%4)
        return compare_reference(name,packet,plain,rc,wire),sha(wire)

    with ThreadPoolExecutor(max_workers=4) as workers:
        replayed = list(workers.map(replay,enumerate(rows)))
    h.SCRATCH = elf.parent/"focused"
    bs.gf.exercise(parent)
    for name, expected in FOCUSED["packet_serial"].items():
        packet,plain = [(h.SCRATCH/"boots"/(name+ext)).read_bytes() for ext in (".holo.bin",".serial.txt")]
        require([sha(packet),sha(plain)]==expected,"Focused control changed at "+name)
        rc,wire = launch(elf,packet,"focused_"+name)
        replayed.append((compare_reference(name,packet,plain,rc,wire),sha(wire)))
    counts = {k:sum(x==k for x,_ in replayed) for k in ("original","sealed","controlled_mismatch")}
    require(counts==dict(original=211,sealed=25,controlled_mismatch=1),"Unexpected replay coverage")
    print("PASS 222 + 15",counts,flush=True)
    original,r2 = compare_revision.ancestor(run,base)
    images = {"r2":r2,"serial":parent,"seal":elf}
    measured = [pair(i,order,launch,images,h,original) for i,order in enumerate(itertools.permutations(images))]
    broken = list(fixture(0xDB57FF00))
    broken[-1] = broken[-1][:-1]+bytes([broken[-1][-1]^1])
    pkt,_,_ = h.pack_holo_pkt(18,bs.pipeline([(57,p) for p in broken]),3,"bad_last")
    rc,wire = launch(elf,pkt,"bad_last")
    require(rc==1 and wire.startswith(seal.MAGIC) and len(wire)==36+15*seal.RESULT.size,
            "Unexpected fault path")
    try:
        seal.decode(pkt,wire)
    except ValueError as err:
        require(str(err)=="Invalid sealed frame","Wrong failure reason")
    else:
        raise AssertionError("Accepted a partial group")
    ratios = {key:[p["rows"][key]["wall_ns"]/p["rows"]["seal"]["wall_ns"] for p in measured]
              for key in ("r2","serial")}
    ratios["strict"] = [p["rows"]["serial"]["strict_ns"]/p["rows"]["seal"]["strict_ns"] for p in measured]
    gains = {k:statistics.median(v) for k,v in ratios.items()}
    report = dict(regression_manifest=manifest, counts=counts, bad_final_stage_rejected=True,
                  wire_manifest=sha(json.dumps(replayed).encode()), trials=measured, ratios=ratios,
                  median_paired_speedup=gains, images={k:sha(v.read_bytes()) for k,v in imgs.items()},
                  accepted=all(gains[k]>1.1 and sum(v>1 for v in ratios[k])>=5 for k in gains),
                  sources={p.name:sha(p.read_bytes()) for p in [Path(__file__),Path(seal.__file__),
                           Path(build.__file__), HERE/"seal_calls.h", HERE/"seal_stream.h",
                           HERE/"seal_guest.c", HERE/"frontier.json"]})
    with (run/"live_seal.json").open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print("Transport ratios",gains,report["accepted"])


if __name__=="__main__":
    main()
