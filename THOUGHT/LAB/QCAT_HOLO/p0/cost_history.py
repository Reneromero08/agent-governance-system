"""Run each P0.2 service in its own process. No timing is a promotion metric."""

import json
from hashlib import sha256
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns

import geometry as g
import history as h
from cost_geometry import fixtures, sample


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "history_host.json"
ARMS = ("direct_full", "direct_bit", "joined_full", "joined_bit", "scored_full", "independent_audit")


def worker(arm):
    if arm == "independent_audit":
        # Time a full cold audit including the historical regression subprocess.
        start = perf_counter_ns()
        from check_history import run
        result = run()
        elapsed = perf_counter_ns() - start
        receipt = json.loads((HERE / "history_receipt.json").read_bytes())
        assert result == {k: v for k, v in receipt.items() if k != "sources"}
        return dict(wall_ns=elapsed, worker_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    child_maxrss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    cases, inputs = sample(fixtures)
    program, table = sample(g.coupled_program)
    bit = arm.endswith("_bit")

    def serve():
        outputs = []
        for left, right in cases:
            if arm.startswith("direct"):
                answer = g.direct(program, left, right, 4096, bit_only=bit)
            else:
                answer = h.History(program, left, right, 4096, score=arm.startswith("scored")).finish(
                    bit_only=bit)
            outputs.append(answer)
        return outputs

    out, timing = sample(serve)
    return dict(fixtures=inputs, build=table, execute=timing,
                service_ns=table["wall_ns"] + timing["wall_ns"],
                worker_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                answers_sha256=sha256(json.dumps(out).encode()).hexdigest())


def sources():
    files = ("history.py", "check_history.py", "history_receipt.json", "cost_history.py",
             "cost_geometry.py", "geometry.py", "geometry_host.json")
    return {f: sha256((HERE / f).read_bytes()).hexdigest() for f in files}


def validate(record):
    assert record["sources"] == sources()
    arms = record["workers"]
    assert set(arms) == set(ARMS)
    original = json.loads((HERE / "geometry_host.json").read_bytes())["workers"]
    for name, row in arms.items():
        assert row["worker_maxrss_KiB"] > 0
        if name == "independent_audit":
            assert row["wall_ns"] > 0
            continue
        reference = original["direct_" + name.split("_")[-1]]["output_sha256"]
        assert row["answers_sha256"] == reference
        assert row["service_ns"] == row["build"]["wall_ns"] + row["execute"]["wall_ns"]
        assert row["execute"]["traced_peak_bytes"] > 0


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker" and sys.argv[2] in ARMS:
        print(json.dumps(worker(sys.argv[2])))
        return
    if sys.argv[1:] == ["--check"]:
        validate(json.loads(SNAPSHOT.read_bytes()))
        print("P0.2 hashes, times and all service answers match")
        return
    if sys.argv[1:] not in (["--measure"], ["--record"]):
        raise SystemExit("use --check, --measure or --record")
    rows = {}
    for name in ARMS:
        raw = subprocess.check_output([sys.executable, "-B", "-W", "error",
                                       str(Path(__file__)), "--worker", name])
        rows[name] = json.loads(raw)
        print(name, rows[name].get("service_ns", rows[name].get("wall_ns")), "ns", flush=True)
    record = dict(python=sys.version.split()[0], workers=rows, sources=sources())
    validate(record)
    if sys.argv[1] == "--record":
        with SNAPSHOT.open("x") as out:
            out.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    else:
        print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
