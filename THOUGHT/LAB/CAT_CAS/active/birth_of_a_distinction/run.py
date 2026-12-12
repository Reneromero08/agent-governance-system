"""The Birth of a Distinction. Deterministic trial runner and evidence replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: retained experiments on unfamiliar phase worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software measurement
"""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

from evaluation import pilot_result, score
from observer import Bill, MAX_LENGTH, MEMORY, POLICIES, discover, stable
from world import Audit, World, panel, random_world

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "_lib"))
from receipt import build_receipt, sha256_bytes, verify_receipt  # noqa: E402

BUDGETS = (4096, 16384, 65536, 262144)
PRIMARY = 65536
SEEDS = range(24)
NEW_SEEDS = range(24, 72)
NEW_POLICIES = ("first", "first_prefix", "recursive")
RESULTS = HERE / "results.json"


def fingerprint(data) -> str:
    return sha256_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def trial(world: World, audit: Audit, policy: str, seed: int, inherited=(),
          limit: int = BUDGETS[-1]) -> dict:
    bill = Bill(limit)
    calls, moves = audit.calls, audit.moves
    frozen = discover(panel(world, world.train, audit), world.buttons, len(world.train),
                      policy, bill, seed=seed, inherited=inherited)
    if audit.calls - calls != bill.reads or audit.moves - moves != 2*bill.forward:
        raise RuntimeError("Uncharged probe or primitive")
    result = score(world, frozen, audit)
    result.update(
        work=bill.spent, proposals=bill.proposed, reads=bill.reads,
        forward=bill.forward, inverse=bill.forward, issued_bytes=bill.issued_bytes,
        retained_bytes=bill.retained_bytes,
        discoveries=[[item.word, item.groups, item.cost] for item in frozen],
    )
    if policy == "shorter":
        result["replacements"] = bill.replacements
    return result


def solved(row, limit=PRIMARY):
    return row["complete"] and row["work"] <= limit


def capped(row):
    return row["work"] if row["complete"] else BUDGETS[-1]


def compare(targets, controls):
    deltas = [int(solved(x)) - int(solved(y)) for x, y in zip(targets, controls, strict=True)]
    return {"wins": deltas.count(1), "ties": deltas.count(0), "losses": deltas.count(-1)}


def search_summary(rows, policies):
    arms = {policy: [row["arms"][policy] for row in rows] for policy in policies}
    recursive = arms["recursive"]
    result = {}
    for name, arm in arms.items():
        result[name] = {
            "complete_by_budget": [sum(solved(a, limit) for a in arm) for limit in BUDGETS],
            "median_capped_work": median(map(capped, arm)),
            "median_expanded_moves": median(a["forward"] + a["inverse"] for a in arm),
            "peak_retained_bytes": max(a["retained_bytes"] for a in arm),
            "recursive_vs_arm": compare(recursive, arm),
        }
    return result


def transfer_summary(rows, method):
    transfer = {}
    for_import = sum(capped(row["arms"]["recursive"]) for row in rows)
    for channel in ("same_buttons", "remapped"):
        targets = [row[channel] for row in rows]
        fresh = [target["fresh"] for target in targets]
        retained = [target[method] for target in targets]
        transfer[channel] = {
            "primary_complete_fresh": sum(map(solved, fresh)),
            "primary_complete_retained": sum(map(solved, retained)),
            "retained_vs_fresh": compare(retained, fresh),
            "capped_source_work": for_import,
            "capped_source_plus_fresh": for_import + sum(map(capped, fresh)),
            "capped_source_plus_retained": for_import + sum(map(capped, retained)),
            "median_target_fresh": median(map(capped, fresh)),
            "median_target_retained": median(map(capped, retained)),
            "cheaper_targets": sum(capped(a) < capped(b) for a, b in zip(retained, fresh)),
        }
    return transfer


def paired_world(seed, audit, *, followup=False):
    source = random_world(seed)
    policies = NEW_POLICIES if followup else POLICIES
    arms = {name: trial(source, audit, name, seed) for name in policies}
    programs = tuple(event[0] for event in arms["recursive"]["discoveries"])
    row = {"seed": seed, "arms": arms}
    for channel, interface in (("same_buttons", source.actions), ("remapped", None)):
        target = random_world(seed + 1000, interface=interface)
        row[channel] = {
            "fresh": trial(target, audit, "recursive", seed),
            "retained": trial(target, audit, "recursive", seed, programs),
        }
        if followup:
            row[channel]["single"] = trial(target, audit, "recursive", seed, programs[:1])
            row[channel]["shorter"] = trial(target, audit, "shorter", seed, programs)
    return row


def experiment() -> dict:
    audit = Audit()
    demo = pilot_result(audit)
    rows = [paired_world(seed, audit) for seed in SEEDS]
    repairs = {}
    for seed in (7, 15):
        target = random_world(1000 + seed, interface=random_world(seed).actions)
        programs = tuple(event[0] for event in rows[seed]["arms"]["recursive"]["discoveries"])
        repairs[str(seed)] = trial(target, audit, "shorter", seed, programs)
    new = [paired_world(seed, audit, followup=True) for seed in NEW_SEEDS]

    payload = {
        "protocol": "birth_of_a_distinction.v1",
        "sources": {name: sha256_bytes((HERE / name).read_bytes())
                    for name in ("world.py", "observer.py", "evaluation.py", "run.py",
                                 "PROTOCOL.md", "FOLLOWUP.md")},
        "budgets": BUDGETS, "primary": PRIMARY, "program_limit": MAX_LENGTH,
        "memory_bytes": MEMORY, "pilot": demo,
        "summary": {"search": search_summary(rows, POLICIES),
                    "transfer": transfer_summary(rows, "retained")},
        "worlds": rows,
        "followup": {
            "repairs": repairs, "search": search_summary(new, NEW_POLICIES),
            "transfer": {method: transfer_summary(new, method)
                         for method in ("retained", "single", "shorter")},
        },
        "new_worlds": new,
    }
    record = build_receipt(
        layer="tape", operation="birth_of_a_distinction.v1",
        pre_sha256=audit.pre.hexdigest(), post_sha256=audit.post.hexdigest(),
        metadata={"payload_sha256": fingerprint(payload), "restored_trials": audit.calls,
                  "dirty_cell_changed_trials": audit.disturbed, "expanded_moves": audit.moves},
    )
    if verify_receipt(record) or not record["restored"] or not audit.disturbed:
        raise RuntimeError("Invalid restoration record")
    return {**payload, "receipt": record}


def encode(report) -> str:
    # One entry per world keeps the full comparison inspectable in diffs.
    tables = ("worlds", "new_worlds")
    body = {key: value for key, value in report.items() if key not in tables}
    parts = [json.dumps(body, indent=2, sort_keys=True)[:-2]]
    for table in tables:
        rows = ",\n".join("    " + json.dumps(row, sort_keys=True) for row in report[table])
        parts.append(f'  "{table}": [\n{rows}\n  ]')
    return ",\n".join(parts) + "\n}\n"


def show_pilot(demo):
    print("The Birth of a Distinction | three rotors")
    for stage in demo["stages"]:
        print(f"  {stage['word']:<6} {stage['proposals']:>3} proposals   {stage['training_readings']}")
    print("  preparation   observations    predicted B=C")
    for row in demo["table"]:
        label = "train" if row["teach"] else "test "
        print(f"  {row['rotors']}  {label}    {str(row['readings']):<16}{row['predicted_equal']}")
    print("Classes", " -> ".join(map(str, demo["classes"])))
    sign, indices = demo["fitted_sign_and_indices"]
    factors = " * ".join(demo["stages"][i]["word"] for i in indices)
    print(f"Fitted B=C when {factors} is {sign:+d}")
    print(f"Held out {demo['correct_of_80']}/80 | late swap {demo['late_swap_correct_of_8']}/8"
          f" | disconnected classes {demo['disconnected_classes']}")


def show_repair():
    seed, audit = 15, Audit()
    source = random_world(seed)
    target = random_world(1000 + seed, interface=source.actions)
    initial = trial(source, audit, "recursive", seed)
    programs = tuple(event[0] for event in initial["discoveries"])
    original = trial(target, audit, "recursive", seed, programs)
    repaired = trial(target, audit, "shorter", seed, programs)
    print(f"\nFive rotors | transfer {seed} -> {1000 + seed} | length limit {MAX_LENGTH}")
    print("Imported", " ".join(programs))
    sensor = panel(target, target.states, audit)
    for old, new in repaired["replacements"]:
        a, b = (stable(sensor, word, len(target.states)) for word in (old, new))
        if a is None or a != b:
            raise RuntimeError("Transfer example no longer has equivalent probes")
        print(f"{old} and {new} agree on all {len(a)} states x 4 dirty values")
    for name, row in (("Original", original), ("Shorter", repaired)):
        print(f"  {name:8} {' '.join(x[0] for x in row['discoveries']):26}"
              f" {row['classes']:2} classes | {row['test_correct']}/{row['test_total']} correct"
              f" | {row['work']} credits used")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="pilot and a five-rotor transfer failure")
    modes.add_argument("--write", action="store_true", help="save deterministic results.json")
    modes.add_argument("--check", action="store_true", help="replay and compare the full record")
    args = parser.parse_args()
    if args.demo:
        show_pilot(pilot_result(Audit()))
        show_repair()
        return
    report = experiment()
    show_pilot(report["pilot"])
    print(f"Five rotors | {len(SEEDS)} worlds | budgets {BUDGETS}")
    for arm, result in report["summary"]["search"].items():
        print(f"  {arm:10} {str(result['complete_by_budget']):18} "
              f"median capped cost {result['median_capped_work']}")
    for channel, result in report["summary"]["transfer"].items():
        print(f"  {channel:14} median fresh {result['median_target_fresh']}, "
              f"retained {result['median_target_retained']}, "
              f"total fresh {result['capped_source_plus_fresh']}, "
              f"retained {result['capped_source_plus_retained']}")
    print(f"Follow-up | {len(NEW_SEEDS)} new worlds | primary budget {PRIMARY}")
    for name, row in report["followup"]["search"].items():
        print(f"  {name:14} {row['complete_by_budget'][BUDGETS.index(PRIMARY)]} solved")
    for name, comparison in report["followup"]["transfer"].items():
        for channel, row in comparison.items():
            print(f"  {channel:14} {name:9} {row['primary_complete_retained']} solved,"
                  f" {row['primary_complete_fresh']} fresh | total work incl. sources"
                  f" {row['capped_source_plus_retained']} vs {row['capped_source_plus_fresh']}")
    print(f"Restored {report['receipt']['metadata']['restored_trials']} trials")
    if args.write:
        RESULTS.write_text(encode(report), encoding="ascii")
        print("Wrote", RESULTS)
    if args.check:
        if RESULTS.read_bytes() != encode(report).encode("ascii"):
            raise SystemExit("Replay differs from results.json")
        print("Exact replay verified")


if __name__ == "__main__":
    main()
