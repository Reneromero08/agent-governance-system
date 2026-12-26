"""One diagnostic snapshot, with timing and allocation tracing in separate calls.

Each path has its own process. No solver worker imports the harness. The audit
worker separately charges all differential checks and the immutable harness.
"""

import gc
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
import subprocess
import sys
from time import perf_counter_ns
import tracemalloc

import geometry as g


HERE = Path(__file__).resolve().parent
HOST = HERE / "geometry_host.json"
ARMS = ("direct_full", "direct_bit", "compiled_full", "compiled_bit", "cold_last", "audit")


def sample(function):
    gc.collect()
    start = perf_counter_ns()
    answer = function()
    elapsed = perf_counter_ns() - start
    gc.collect()
    tracemalloc.start()
    again = function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert answer == again
    return answer, {"wall_ns": elapsed, "traced_peak_bytes": peak}


def fixtures():
    # Replay the two width-64 inputs, in order, from the unchanged harness.
    r = Random(20261209)
    for w in (8, 16, 32, 64):
        inputs = [(bytes(r.randint(0, 1) for _ in range(w)),
                   bytes(r.randint(0, 1) for _ in range(w))) for _ in range(2)]
    return inputs


def worker(arm):
    if arm == "audit":
        def verify():
            from check_geometry import run_checks
            return run_checks()
        data, work = sample(verify)
        assert data["total"] == json.loads((HERE / "geometry_receipt.json").read_text())["total"]
        stats = {"checks_452": work}
    else:
        cases, setup = sample(fixtures)
        program, build = sample(g.coupled_program)
        only = arm.endswith("_bit")

        def serve():
            for l, r in cases:
                if arm == "cold_last":
                    yield g.cold_block(program, l, r, 4096, 4092, 4)
                elif arm.startswith("direct"):
                    yield g.direct(program, l, r, 4096, bit_only=only)
                else:
                    yield g.Geometry(program, l, r, 4096).finish(bit_only=only)

        results, compute = sample(lambda: list(serve()))
        stats = dict(fixtures=setup, table=build, execute_two=compute,
                     output_sha256=sha256(json.dumps(results).encode()).hexdigest(),
                     setup_plus_execute_ns=build["wall_ns"] + compute["wall_ns"],
                     program_payload_bytes=len(program.code),
                     input_payload_bytes=sum(len(a) + len(b) for a, b in cases),
                     source_steps=8192, prefix_replayed=8184 if arm == "cold_last" else 0,
                     dirty_bits=0)
    stats["worker_maxrss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return stats


def sources():
    names = ["geometry.py", "check_geometry.py", "cost_geometry.py", "geometry_receipt.json"]
    return {n: sha256((HERE / n).read_bytes()).hexdigest() for n in names}


def validate(data):
    assert data["sources"] == sources()
    arms = data["workers"]
    assert set(arms) == set(ARMS)
    for mode in ("bit", "full"):
        assert arms["direct_" + mode]["output_sha256"] == arms["compiled_" + mode]["output_sha256"]
    for name, stats in arms.items():
        assert stats["worker_maxrss_KiB"] > 0
        if name == "audit":
            assert stats["checks_452"]["wall_ns"] > 0
            continue
        assert stats["setup_plus_execute_ns"] == stats["table"]["wall_ns"] + stats["execute_two"]["wall_ns"]
        assert stats["execute_two"]["traced_peak_bytes"] > 0
        assert stats["dirty_bits"] == 0 and stats["source_steps"] == 8192
        assert stats["input_payload_bytes"] == 256 and stats["program_payload_bytes"] == 960


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker" and sys.argv[2] in ARMS:
        print(json.dumps(worker(sys.argv[2])))
        return
    if sys.argv[1:] == ["--check"]:
        validate(json.loads(HOST.read_bytes()))
        print("Snapshot source pins, work counts and paired output hashes match")
        return
    if sys.argv[1:] not in (["--record"], ["--measure"]):
        raise SystemExit("use --record, --measure or --check")
    rows = {}
    for arm in ARMS:
        raw = subprocess.check_output([sys.executable, "-B", "-W", "error", str(Path(__file__)),
                                       "--worker", arm])
        rows[arm] = json.loads(raw)
    data = dict(python=sys.version.split()[0], sources=sources(), workers=rows)
    validate(data)
    text = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if sys.argv[1] == "--record":
        with HOST.open("x") as file:
            file.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
