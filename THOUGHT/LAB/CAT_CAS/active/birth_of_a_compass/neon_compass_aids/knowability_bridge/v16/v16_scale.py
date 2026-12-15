"""Verify wide solver answers, including full witnesses, in the combined V16 guest.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test bounded-degree signed triples up to 524287 active variables and validate every submitted witness
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_scale.py --build FOLDER
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
import v16_build as v
from v16_build import h, require, read, guest, wide


def check(folder, paths, data):
    require(data["profile"] == "wide" and data["rollback"] == "snapshot", "Use the full recovery wide profile")
    h.SCRATCH = dest = v.new_folder(folder, "scale")
    plan = read("wide_guest_plan")
    elf = paths["native"]
    negative, legacy = wide.negative(elf)
    require([r[:2] for r in negative] == plan["invalid"] and len(legacy) == plan["legacy_invalid"],
            "Missing admission checks")
    print("PASS admission", len(negative), len(legacy), "and two routed refusals", flush=True)
    results = wide.additional(elf)
    require([[r["packet"], r["frame"]] for r in results] == plan["answers"], "Incomplete scale checks")
    # A second input uses the maximum variable number with only two clauses.
    # Identify the connected limit case by its pinned input, never by n alone.
    limit, = [r for r in read("wide_confirm")["rows"] if r["label"] == "limit"]
    peak, = [r["result"] for r in results if r["packet"] == limit["packet"]]
    require(peak == limit["result"] and peak["n"] == peak["m"] == 524287 and
            peak["status"] == "SAT" and peak["violations"] == 0 and peak["witness"],
            "No full-size satisfying witness")
    # The result includes the digest of the checked witness. Its full bytes are in the study.
    rows = results
    report = dict(image=data["images"]["native"]["sha256"], cases=rows, invalid=negative,
                  legacy=legacy, nested=2, boots=len(rows)+len(negative)+len(legacy)+2)
    guest.save(dest / "scale.json", report)
    print("PASS", len(rows), "answers. Largest formula", peak["n"], peak["m"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    check(*v.open_build(v.release_ref.workspace(), parser.parse_args().build))
