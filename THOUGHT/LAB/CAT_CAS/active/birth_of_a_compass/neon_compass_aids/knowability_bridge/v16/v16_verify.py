"""Verify V16 provenance and the recorded comparisons without starting a guest.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reconstruct the registered replies, check source pins and recompute panel counts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16.py --verify
HARDWARE DEPENDENCY: Python 3.11 or newer, standard library only
"""

import base64
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
import zlib

HERE = Path(__file__).resolve().parent
REFERENCE = "cf75868eef33011b508a75e16a2d9f1d89dc9edaa0df7af5da5b320014baef27"
BASE = "../audit_v15_1/guarded_regression_receipt.json"
FOCUS = "../audit_v15_1/guarded_feedback_receipt.json"
LEAVES = ((60, "R601"), (61, "F611_FIXED_MODEL"), (62, "R621"), (64, "S641_WIDE_K2"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


def source_pins():
    # Explicit relative names keep sibling producers distinguishable.
    files = {BASE, FOCUS, "scale_archive.json", "wide_guest_plan.json", "wide_confirm.json",
             "regression_manifest.json", "transfer_guest_plan.json", "occupied_preflight.json",
             "fixed_search.json", "flip_preflight.json", "reversible_receipt.json", "adaptive_routes.json",
             "occupied_search.json", "basis_guest_plan.json", "../unite_4pillars_grand_v15_1.py",
             "../audit_v15_1/regression.py", "../audit_v15_1/guarded_feedback.py"}
    for key in read(BASE)["full_source_sha256"]:
        files.add(("../" if key.endswith("_v10.c") else "../v11_modular_core/") + key)
    files.update(f.name for f in HERE.iterdir() if f.suffix in (".py", ".c", ".h"))
    return {name: digest((HERE / name).read_bytes()) for name in sorted(files)}


def registry(raw, leaves):
    def encode(data):
        return json.dumps(data, separators=(",", ":")).encode("ascii") + b"\n"
    out = []
    changed = 0
    for line in raw.splitlines(keepends=True):
        if b'"n_registered_modules":' in line:
            msg = json.loads(line)
            require(line == encode(msg) and msg["opcode"] == 42 and
                    msg["n_registered_modules"] == len(msg["modules"]) == 57, "Control registry")
            msg["modules"].extend(dict(op=op, name=label, lo=0, hi=3999, sc=4000, br=0, bw=0, cp=0)
                                  for op, label in leaves)
            msg["n_registered_modules"] = len(msg["modules"])
            line = encode(msg)
            changed += 1
        out.append(line)
    require(changed == 1, "Missing registry listing")
    return b"".join(out)


def replay(doc, profile, base, focus):
    plan = read("scale_archive.json")
    build = doc["builds"][profile]
    record = doc["regressions"][profile]
    leaves = LEAVES if profile == "wide" else LEAVES[:3]
    require(record["profile"] == build["profile"] == profile and build["rollback"] == "snapshot"
            and list(build["modules"]) == [op for op, _ in leaves]
            and build["reference"] == digest((HERE / BASE).read_bytes())
            and build["builder"] == doc["sources"]["v16_build.py"], "Wrong guest profile")
    images = {key: value["sha256"] for key, value in build["images"].items()}
    images.update(compat=base["images"]["v11_4tu_backcompat.elf"], ne15=base["images"]["mixed.elf"])
    require(images == record["builds"] and len(set(images.values())) == 6, "Image mismatch")
    for info in build["images"].values():
        require(info["symbols"].get("g_v11_stage_snapshot") == 16384 and "mr_before" not in info["symbols"]
                and info["load_end"] + info["to_tape"] == 0x04000000
                and info["to_tape"] >= 1048576 + (6291524 if profile == "wide" else 17765228),
                "Unsafe layout")
    expected = read("regression_manifest.json")
    require(len(expected) == record["registered"] == 222 and
            digest(json.dumps(expected, separators=(",", ":")).encode()) == record["reference"] == REFERENCE,
            "Incorrect original packet set")
    expected.extend(["focused/" + key, *pair] for key, pair in focus["packet_serial"].items())
    require(expected == plan["rows"] and len(expected) == 237 and record["focused"] == 15
            and record["unchanged"] == 225 and len(plan["streams"]) == 12
            and set(record["registry"]) == set(plan["streams"]), "Wrong comparison set")
    groups = Counter()
    for row, reply in zip(expected, record["replies"], strict=True):
        case, packet, serial = row
        group = "compat" if case == "regression/boots/compat" else case.partition("/")[0]
        group = group if group in images else "native"
        groups[group] += 1
        if case in plan["streams"]:
            raw = zlib.decompress(base64.b64decode(plan["streams"][case], validate=True))
            require(digest(raw) == serial, "Original stream drift")
            serial = digest(registry(raw, leaves))
        require(reply == [case, group, packet, serial], "Unexpected reply " + case)
    require(groups == record["groups"] and record["selected"] == [790, 152, 29, 6]
            and record["raw"] == [0, 0, 0, 0], "Case totals or OP57")


def recovery(doc):
    report = doc["recovery"]
    require(all(doc["sources"][k] == sha for k, sha in report["sources"].items()), "Observation inputs")
    trials = list(product(("snapshot", "bounded", "hybrid"), (18, 44),
                          ("generator", "off_by_work", "off_by_tail"), range(19, 32)))
    require(trials == [(r["policy"], r["router"], r["start"], r["case"]) for r in report["rows"]],
            "Incomplete recovery panel")
    counts = Counter()
    for row in report["rows"]:
        case = row["case"]
        regenerate = row["policy"] == "hybrid" and row["start"] == "generator" and 23 <= case <= 29
        restored = row["policy"] == "snapshot" or not 23 <= case <= 29 or (regenerate and case != 29)
        flags = 8*int(case in (19, 21, 27)) + 4*int(case != 19) + 2*int(not restored)
        require(restored == (row["before"] == row["after"]) == (row["changed"] == 0)
                and row["flags"] == flags and row["regeneration"] == regenerate, "Recovery outcome")
        counts[row["policy"]] += int(restored)
    require(report["stopped"] == len(trials) == 234 and report["bus_differences"] == report["host_accepted"] == 0
            and counts == report["restored"] == dict(snapshot=78, bounded=36, hybrid=48), "Recovery counts")


def panels(doc):
    tests = doc["panels"]
    sizes = dict(op56=57, chains=41, queue=42, solver=259, scale=138)
    require({k: r["boots"] for k, r in tests.items()} == sizes, "Incomplete guest panels")
    for name, panel in tests.items():
        image = panel["images"]["release"] if name == "op56" else panel["image"]
        profile = "wide" if name == "scale" else "standard"
        require(image == doc["builds"][profile]["images"]["native"]["sha256"], "Different test guest")
    chains = tests["chains"]
    require(len(chains["continuous"]) == 4 and len(chains["controls"]) == 31 and len(chains["mixed"]) == 6,
            "Chain cases")
    for item in chains["continuous"].values():
        reply = item["reply"]
        require(reply["accepted"] and reply["steps"] == 1_000_000 and reply["tape_restored_exact"]
                and reply["sha_tape_before"] == reply["sha_tape_after"], "Chain restoration")
    require(chains["continuous"]["op60_original"]["reply"]["trace_sha256"] ==
            read("reversible_receipt.json")["result"]["stage_trace_sha256"], "OP60 trace")
    for name in ("occupied_search", "adaptive_routes"):
        model = read(name + ".json")["continuous"]
        r = chains["continuous"]["op62_million_" + model["shape"]]["reply"]
        require(r["trace_sha256"] == model["numerical"] and r["route_sha256"] == model["physical"], "OP62 trace")
    queue = tests["queue"]
    jobs = queue["positive"]
    require(len(jobs) == 24 and len(queue["rejected"]) == 15 and queue["nested"] == 2
            and queue["invalid_header"] == 1 and jobs[-1]["count"] == 16384
            and jobs[-1]["frame"] == read("fixed_search.json")["scale"]["wire"]
            and all(jobs[i]["masks"][i] == 8 for i in range(16)), "OP61 queue")
    solver = tests["solver"]
    require(len(solver["paired"]) == 33 and len(solver["fresh"]) == 28 and len(solver["cubes"]) == 9
            and len(solver["malformed"])+len(solver["invalid"]) == 126 and solver["nested"] == 2
            and [row[0] for row in solver["fresh"]] == [r[1] for r in read("transfer_guest_plan.json")["pairs"]]
            and [x[0] for x in solver["invalid"]] == read("transfer_guest_plan.json")["bad"]
            and [x[:2] for x in solver["malformed"]] == read("basis_guest_plan.json")["invalid"],
            "Packed solver coverage")
    scale = tests["scale"]
    plan = read("wide_guest_plan.json")
    limit, = [r for r in read("wide_confirm.json")["rows"] if r["label"] == "limit"]
    peak, = [r for r in scale["cases"] if r["packet"] == limit["packet"]]
    require([[r["packet"], r["frame"]] for r in scale["cases"]] == plan["answers"]
            and peak["result"] == limit["result"] and peak["result"]["status"] == "SAT"
            and peak["result"]["n"] == peak["result"]["m"] == 524287 and peak["result"]["violations"] == 0
            and Counter(r["result"]["status"] for r in scale["cases"]) == {"SAT": 17, "UNSAT": 4, "UNKNOWN": 2}
            and [x[:2] for x in scale["invalid"]] == plan["invalid"] and scale["nested"] == 2
            and len(scale["legacy"]) == 94, "Wide solver coverage")
    timing = tests["op56"]
    rows = timing["pairs"]
    require(len(rows) == 12 and set(timing["checks"]) == {"inject", "read", "inverse"}
            and set(timing["medians"]) == {"all", "parity", "planted"}
            and Counter(r["profile"] for r in rows) == {"parity": 6, "planted": 6}
            and len({r["packet"] for r in rows}) == 12
            and timing["images"]["control"] == read(BASE)["images"]["holo_vm_v15_1_modular.elf"],
            "OP56 pairs")
    for row in rows:
        require(set(row["order"]) == set(row["times"]) == set(timing["images"]), "Unpaired OP56 case")
        for name, t in row["times"].items():
            require(t["total_ns"] == t["guest_wall_ns"] + t["verify_ns"] and
                    min(t["guest_wall_ns"], t["verify_ns"]) > 0, "OP56 wall intervals")
            if name.startswith("timed_"):
                ticks = t["ticks"]
                require(ticks["pure"] > 0 and ticks["hybrid"] > 0 and
                        ticks["computation"] >= ticks["pure"] + ticks["hybrid"], "OP56 tick intervals")
            else:
                require(t["ticks"] is None, "Instrumented wall control")
    for key, result in timing["medians"].items():
        items = [r["times"] for r in rows if key in ("all", r["profile"])]
        require(result == dict(verified=median(t["control"]["total_ns"]/t["release"]["total_ns"] for t in items),
                               computation=median(t["timed_control"]["ticks"]["computation"] /
                                                  t["timed_release"]["ticks"]["computation"] for t in items)),
                "Incorrect timing summary")
    return sum(sizes.values())


def verify(doc=None):
    if doc is None:
        raw = (HERE / "v16_release.json").read_bytes()
        require(digest(raw) == (HERE / "v16_release.sha256").read_text().strip(), "Changed release record")
        doc = json.loads(raw)
    require(doc["schema"] == "V16.0" and doc["sources"] == source_pins(), "Recheck changed inputs")
    base, focus = read(BASE), read(FOCUS)
    require(base["packet_serial_sha256"] == doc["reference"] == REFERENCE, "Changed baseline")
    for profile in ("standard", "wide"):
        replay(doc, profile, base, focus)
    recovery(doc)
    boots = panels(doc)
    return dict(verified=True, profiles=["standard", "wide"], registered_per_profile=222, focused_per_profile=15,
                additional_panel_boots=boots, recovery_trials=234, continuous_million_stage_runs=4,
                largest_connected_sat=[524287, 524287], op56_ratios=doc["panels"]["op56"]["medians"])
