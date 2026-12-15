"""Verify the evidence chain and derive the first measured V16 frontier offline.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: distinguish transport effects, measured arithmetic and remaining space tradeoffs
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words, 4000 interior work words and a full rollback copy
TAPE-NATIVE LOOP: check closure receipts, receipt identity and paired timing ratios
REPRO: python3 -B v16/frontier.py
HARDWARE DEPENDENCY: none
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent
CORE = BRIDGE/"v11_modular_core"
AUDIT = BRIDGE/"audit_v15_1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(name, digest):
    found = [p/name for p in (HERE, CORE, BRIDGE, AUDIT) if (p/name).is_file()]
    if len(found) != 1 or sha(found[0]) != digest:
        raise ValueError(f"Missing, ambiguous or changed source {name}")


def ratios(values, expected):
    values = list(values)
    assert len(values) == 6 and median(values) == expected
    return dict(median=expected, minimum=min(values), maximum=max(values),
                wins=sum(x > 1 for x in values), pairs=len(values))


def throughput(comparison):
    points = {}
    for name, image in comparison["images"].items():
        checks = [trial["rows"][name] for trial in comparison["trials"]]
        wall = median(row["wall_ns"] for row in checks)
        points[name] = dict(elf=image, guarded=not name.startswith("r2_"),
                            boots=checks[0]["boots"], median_ns=wall,
                            median_input_bytes=median(row["input_bytes"] for row in checks),
                            median_serial_bytes=median(row["serial_bytes"] for row in checks),
                            jobs_per_s_at_median=comparison["jobs"]*1e9/wall)

    def costs(point):
        return (point["median_ns"], point["elf"]["bss"], point["elf"]["text"],
                point["median_input_bytes"], point["median_serial_bytes"])

    def dominates(lhs, rhs):
        a, b = costs(lhs), costs(rhs)
        return lhs["guarded"] == rhs["guarded"] and a != b and all(x <= y for x,y in zip(a,b,strict=True))

    for point in points.values():
        point["dominated_by"] = [k for k,p in points.items() if dominates(p, point)]
    return points


def report():
    if not __debug__:
        raise RuntimeError("Run without optimization")
    receipts = {}

    def load(name, folder=HERE):
        path = folder/(name+".json")
        receipts[str(path.relative_to(BRIDGE))] = sha(path)
        data = json.loads(path.read_text())
        for filename, digest in data.get("sources", {}).items():
            pin(filename, digest)
        return data

    r2 = load("hardening_receipt", AUDIT)
    guard = load("guarded_regression_receipt", AUDIT)
    focused = load("guarded_feedback_receipt", AUDIT)
    for name, digest in (guard["host_sources"] | guard["full_source_sha256"]).items():
        pin(name, digest)
    pin("unite_4pillars_grand_v15_1.py", guard["runner_sha256"])
    pin("regression.py", guard["checks_sha256"])
    assert r2["boots"] == guard["boots"] == 222 and focused["boots"] == 15
    assert guard["build"] == focused["elf_sha256"]
    b = focused["tests"]["B_True"]
    assert b["raw_coordinate_7"] == [0]*4 and b["selected_coordinate_7"] == [790,152,29,6]
    assert b["guard"]["dense_fallback_mask"] == 15
    assert focused["tests"]["coupled"]["guard"]["dense_fallback_mask"] == 9

    batch = load("batch_receipt")
    pin("batch_search.py", batch["script_sha256"])
    stage = load("stage_receipt")
    check = load("stage_verification")
    pin("check_stage.py", check["script_sha256"])
    pin("stage_receipt.json", check["stage_receipt_sha256"])
    uart = load("serial_receipt")
    verified = load("serial_verification")
    comp = load("revision_comparison")
    reject = load("gram_rejected")
    moments = load("moments")
    gram = load("dispatch_receipt")
    final = load("dispatch_verification")
    assert batch["accepted"] and stage["candidate_passed_timing"] and uart["passed_timing"]
    assert gram["accepted"] and reject["winner"] == "stock"
    assert guard["build"] == batch["guest_sha256"] == stage["parent_sha256"] == verified["baseline"]
    assert stage["unmetered_sha256"] == check["images"]["native"] == uart["parent_sha256"]
    assert uart["guest_sha256"] == verified["images"]["native"] == gram["parent"]
    assert gram["guest_sha256"] == final["images"]["native"]
    assert check["method"] == verified["stage"] == stage["candidate"]
    assert batch["deployed_width"] == verified["width"] == 16
    assert verified["burst"] == uart["winner"] and gram["winner"] == final["method"]
    for tested in (check, verified, final):
        assert tested["regression"]["matched"] == guard["boots"]
        assert tested["regression"]["packet_serial_sha256"] == guard["packet_serial_sha256"]
        assert tested["guarded"] == focused["boots"]
    for name in ("r2_single", "r2_batch"):
        assert comp["images"][name]["sha256"] == r2["build"]
    assert comp["images"]["guarded"]["sha256"] == guard["build"]
    assert comp["images"]["v16"]["sha256"] == uart["guest_sha256"]
    for trial in comp["trials"]:
        rows = trial["rows"]
        assert len({a["shared_fields_sha256"] for a in rows.values()}) == 1
        assert len({tuple(a["packet_sha256"]) for a in rows.values() if a["boots"] == 1}) == 1
        assert rows["guarded"]["serial_sha256"] == rows["v16"]["serial_sha256"]
    paired = {name:ratios((t["rows"][name]["wall_ns"]/t["rows"]["v16"]["wall_ns"]
                          for t in comp["trials"]), gain)
              for name,gain in comp["median_paired_speedup"].items()}
    arithmetic = {}
    for shape,scores in gram["held_scores"].items():
        stats = [ratios((p[i] for p in scores["pairs"]), m) for i,m in enumerate(scores["median"])]
        arithmetic[shape] = dict(diagnostic_ticks=stats[0], before_json_ticks=stats[1],
            packet_wall=ratios((t["wall_ns"]["parent"]/t["wall_ns"]["candidate"]
                                for t in final["held"] if t["shape"] == shape),
                               final["median_paired_speedup"][shape]))
    return dict(schema=1, receipts=receipts, suite_per_candidate=dict(regression=222, feedback=15),
                work=dict(jobs_per_trial=16, op=57, inputs=4, dimension=32, rank=6,
                          extra_guarded_dense_per_job=4, extra_guarded_factor_per_job=4),
                inventory=dict(primary_dirty_bytes=16384, diagnostic_tape_bytes=16384,
                               work_bytes_per_stage=16000, snapshot_in_bss_bytes=16384,
                               reserved_stack_in_bss_bytes=262144, guest_ram_bytes=128*1024**2,
                               host_peak_bytes=None, peak_live_clean_bytes=None),
                scope="Compare within a guard contract. Minimize median ns, ELF BSS and text, input and serial bytes. BSS is a reservation, not live clean space.",
                throughput=throughput(comp), serial_vs_controls_wall=paired,
                batch_vs_guarded_single=ratios(batch["individual_ratios"], batch["median_paired_speedup"]),
                stage_ticks=dict(zip(stage["metric"],stage["median_paired_speedup"],strict=True)),
                uart_vs_byte_wall=ratios((t["speedup"] for t in uart["wall"]),uart["median_wall_speedup"]),
                arithmetic_vs_serial=arithmetic, native_moment_comparisons=moments["comparisons"],
                arithmetic_image=final["images"]["native"],
                tape_rollback="exact work comparison using full snapshot, outer tape hashes retained",
                universal_correctness_proved=False, performance_targets_met=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit", action="store_true", help="Print the derived frontier to standard output")
    args = parser.parse_args()
    result = report()
    if args.emit:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        if result != json.loads((HERE/"frontier.json").read_text()):
            raise ValueError("Frontier differs from recorded evidence")
        print("PASS", len(result["receipts"]), "receipts and linked sources")
