"""Link the uninstrumented V16 candidate and compare every regression byte.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve completion, restoration and application results
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words and 16384 bytes of rollback storage
TAPE-NATIVE LOOP: execute, restore, verify every byte against the pinned control
REPRO: python -B -W error v16/check_stage.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from stage_search import bs, build_single, CONTROL, h, HERE, link, sha

r = bs.gf.r


def manifest(root):
    files = []
    for path in sorted(root.rglob("*.holo.bin")):
        base = str(path.relative_to(root)).removesuffix(".holo.bin")
        answer = (root / (base+".serial.txt")).read_bytes()
        files.append((base, sha(path.read_bytes()), sha(answer)))
    files.sort()
    digest = sha(json.dumps(files, separators=(",", ":")).encode())
    if len(files) != CONTROL["boots"] or digest != CONTROL["packet_serial_sha256"]:
        raise ValueError("Reference packet or serial manifest mismatch")
    return files, digest


def replay(ref, dest, images):
    rows, digest = manifest(ref)
    h.SCRATCH = dest

    def one(item):
        i, (name, packet_sha, serial_sha) = item
        folder = name.split("/")[0]
        key = "compat" if name == "regression/boots/compat" else folder
        image = images.get(key, images["native"])
        tag = f"v16_{i:03}"
        data = (ref/(name+".holo.bin")).read_bytes()
        if sha(data) != packet_sha:
            raise ValueError(f"Reference changed at {name}")
        res = h.run_kvm_raw_pkt(image, data, tag, core_id=i % 4, expect_exit_ok=False)
        raw = (dest/"boots"/(tag+".serial.txt")).read_bytes()
        rc = 3 if res["data"].get("tape_initialized") is False else 1
        if sha(raw) != serial_sha or res["rc"] != rc:
            raise ValueError(f"V16 differs from verified control at {name}")
        return key if key in images else "native"

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(one, enumerate(rows)))
    return dict(matched=len(paths), packet_serial_sha256=digest,
                groups={k:paths.count(k) for k in sorted(images)})


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--reference", type=Path, help="An existing 222-boot run in this managed TMPDIR")
    old = args.parse_args().reference
    if old:
        ref = old.resolve(strict=True)
        if ref.parent != Path(os.environ["TMPDIR"]).resolve(strict=True):
            raise ValueError("Reference must be in this run's managed Scratch allocation")
        manifest(ref)
        run = h.prepare_run()
        build = h.compile_vm_v151(run)
        r.neo.build(h, build)
        for mode in ("contract", "inverse", "suppress"):
            r.control_image(run, build, mode)
    else:
        run, build, _ = r.run_suite()
        ref = run
        manifest(ref)
    print("V16 verification workspace", run, flush=True)
    for key, expected in CONTROL["images"].items():
        if sha((run/key).read_bytes()) != expected:
            raise ValueError(f"Control build differs at {key}")
    selected = json.loads((HERE/"stage_receipt.json").read_text())
    method = selected["candidate"]
    native = build_single(run, build, method)
    if sha(native.read_bytes()) != selected["unmetered_sha256"]:
        raise ValueError("Unmetered candidate differs from timing selection")
    folder = native.parent
    obj = folder/"v11_core_registry.o"
    images = {"native":native}
    for key in ("compat", "ne15", "inverse", "suppress", "contract"):
        images[key] = link(run, build["source_sha256"], obj, folder/(key+".elf"),
                           compat=key=="compat", mixed=key=="ne15",
                           overrides=run/key if key in {"inverse", "suppress", "contract"} else None)
    record = replay(ref, folder/"replay", images)
    h.SCRATCH = folder/"guard"
    observed = bs.gf.exercise(native)
    control = json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_text())
    assert all(observed[k] == control[k] for k in observed)
    for name, expected in control["packet_serial"].items():
        assert [sha((h.SCRATCH/"boots"/(name+s)).read_bytes()) for s in
                (".holo.bin", ".serial.txt")] == expected
    report = dict(method=method, regression=record, guarded=len(control["packet_serial"]),
                  images={name:sha(p.read_bytes()) for name,p in images.items()},
                  stage_receipt_sha256=sha((HERE/"stage_receipt.json").read_bytes()),
                  script_sha256=sha(Path(__file__).read_bytes()))
    with (run/"verification.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("PASS", report, flush=True)


if __name__ == "__main__":
    main()
