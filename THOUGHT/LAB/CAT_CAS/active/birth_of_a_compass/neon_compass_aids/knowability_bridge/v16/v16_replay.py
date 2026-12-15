"""Exercise the six registered image groups plus the focused OP57 cases.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: accept only the independently declared OP42 extension in the frozen serial replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_replay.py --build FOLDER
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import v16_build as v
from v16_build import guest, live, h, read, digest, require


def expected(raw, profile):
    def encode(row):
        return json.dumps(row, separators=(",", ":")).encode("ascii") + b"\n"
    parts = []
    for line in raw.splitlines(keepends=True):
        if b'"n_registered_modules":' in line:
            registry = json.loads(line)
            modules = registry["modules"]
            require(line == encode(registry) and registry["opcode"] == 42
                    and registry["n_registered_modules"] == len(modules) == 57
                    and len({r["op"] for r in modules}) == 57, "Original registry changed")
            for code in v.codes(profile):
                require(all(row["op"] != code for row in modules), "Duplicate registration")
                modules.append(dict(op=code, name=v.MODULES[code], lo=0, hi=3999, sc=4000, br=0, bw=0, cp=0))
                registry["n_registered_modules"] += 1
            line = encode(registry)
        parts.append(line)
    return b"".join(parts)


def check(run, base, folder, paths, data):
    profile = data["profile"]
    rows, refpin = guest.gate.manifest(run)
    target = v.new_folder(folder, "regression")
    h.SCRATCH = target / "reference"
    controls = live.bs.gf.exercise(base["elf_path"])
    focus = live.op.FOCUS
    require(all(focus[k] == val for k, val in controls.items()), "OP57 controls drift")
    origin = h.SCRATCH / "boots"
    rows.extend(("focused/" + key, *pins) for key, pins in focus["packet_serial"].items())
    paths = dict(paths, ne15=run / "mixed.elf", compat=run / "v11_4tu_backcompat.elf")
    extensions = read("wide_guest_plan")["archive"]["registry"]
    require(len(rows) == 237 and len(set(extensions)) == 12, "Registered set changed")
    h.SCRATCH = target / "replay"

    def one(item):
        i, (case, pin, answer) = item
        group = "compat" if case == "regression/boots/compat" else case.split("/")[0]
        if group not in paths:
            group = "native"
        stem = origin / case[8:] if case.startswith("focused/") else run / case
        pkt = Path(str(stem) + ".holo.bin").read_bytes()
        raw = Path(str(stem) + ".serial.txt").read_bytes()
        require(digest(pkt) == pin and digest(raw) == answer, "Original changed " + case)
        wanted = expected(raw, profile) if case in extensions else raw
        require((wanted != raw) == (case in extensions), "Registry coverage " + case)
        tag = f"job_{i:03d}"
        r = h.run_kvm_raw_pkt(paths[group], pkt, tag, core_id=i % 4, expect_exit_ok=False)
        actual = (h.SCRATCH / "boots" / (tag + ".serial.txt")).read_bytes()
        require(r["rc"] == (3 if b'"tape_initialized":false' in raw else 1)
                and actual == wanted, "Regression mismatch " + case)
        return [case, group, pin, digest(actual)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(one, enumerate(rows)))
    groups = Counter(row[1] for row in replies)
    require(list(row[0] for row in replies if row[0] in extensions) == extensions
            and set(groups) == set(paths), "Image groups")
    report = dict(profile=profile, reference=refpin, registered=222, focused=15,
                  unchanged=len(replies)-len(extensions), registry=extensions, groups=groups,
                  builds={k: digest(f.read_bytes()) for k, f in paths.items()},
                  selected=controls["tests"]["B_True"]["selected_coordinate_7"],
                  raw=controls["tests"]["B_True"]["raw_coordinate_7"], replies=replies)
    guest.save(target / "replay.json", report)
    print("PASS", profile, groups, 222, "+", 15, report["selected"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    p, run, base = v.release_ref.load()
    check(run, base, *v.open_build(p, parser.parse_args().build))
