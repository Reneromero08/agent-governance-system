"""P0.3 cost snapshot. Each path rebuilds its table in a fresh interpreter."""

import gc
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns
import tracemalloc

from cost_geometry import fixtures
import geometry as g


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "observer_host.json"
ARMS = ("direct_low", "direct_cell", "direct_early", "direct_late", "projected_early",
        "compass_low", "compass_cell", "compass_early", "compass_late")


def direct(p, left, right, t, request):
    if request == 1:
        return (g.direct(p, left, right, t, bit_only=True),)
    # No diagnostic counters on the simple comparator. Skip terminal writes and motion.
    w, cells, c = g._init(p, left, right, t)
    for j in range(t - 1):
        y = w + c.y
        read = g._read(cells, c.x) | g._read(cells, y) << 1
        after, write = g._step(p.code, w, j, c, read)
        g._write(cells, c.x, write & 1)
        g._write(cells, y, write >> 1)
        c = after
    if request == 2 and c.x:
        return (g._read(cells, 0),)
    i = 8 * c.q + 2 * (g._read(cells, c.x) | g._read(cells, w + c.y) << 1)
    cell = g._read(cells, 0) if c.x else p.code[i + 1] & 1
    return (cell,) if request == 2 else (p.code[i] & 1, cell)


def worker(arm):
    cases = fixtures()
    kind, mode = arm.split("_")
    schedule = {"low": (1,), "cell": (2,), "early": (3,), "late": (1, 2)}[mode]
    start, cpu = perf_counter_ns(), process_time_ns()
    dependency = {}
    if kind != "direct":
        import observer as o
        if kind == "compass":
            policy = o.compass()
            world = sys.modules["compass_world"]
            arrays = {key: a.nbytes for key, a in vars(world).items()
                      if isinstance(a, policy.np.ndarray)}
            dependency = dict(numpy=policy.np.__version__, array_payloads=arrays)
    setup = dict(wall_ns=perf_counter_ns() - start, cpu_ns=process_time_ns() - cpu,
                 **dependency)

    def serve():
        program = g.coupled_program()
        outputs = []
        for left, right in cases:
            out = ()
            for request in schedule:
                if kind == "direct":
                    out += direct(program, left, right, 4096, request)
                else:
                    # Index immediately so no ledger or state survives into the late call.
                    out += o.observe(program, left, right, 4096, request,
                                     direct=kind == "projected")[0]
            outputs.append(out)
        return outputs

    gc.collect()
    start, cpu = perf_counter_ns(), process_time_ns()
    outputs = serve()
    compute = dict(wall_ns=perf_counter_ns() - start, cpu_ns=process_time_ns() - cpu)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    assert outputs == serve()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(setup=setup, compute=compute, traced_peak_bytes=peak,
                service_wall_ns=setup["wall_ns"] + compute["wall_ns"],
                service_cpu_ns=setup["cpu_ns"] + compute["cpu_ns"],
                untraced_maxrss_KiB=rss, outputs=outputs)


def sources():
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in
            ("cost_observer.py", "cost_geometry.py", "observer.py", "geometry.py", "history.py",
             "observer_receipt.json")}


def validate(record):
    assert record["sources"] == sources()
    receipt = json.loads((HERE / "observer_receipt.json").read_bytes())
    for path, digest in receipt["sources"].items():
        assert sha256((HERE.parents[1] / path).read_bytes()).hexdigest() == digest
    answers = [x["answer"] for x in receipt["wall"] if x["width"] == 64]
    assert len(answers) == 2 and set(record["workers"]) == set(ARMS)
    for arm, row in record["workers"].items():
        mode = arm.split("_")[1]
        select = {"low": (0,), "cell": (1,)}.get(mode, (0, 1))
        assert row["outputs"] == [[a[i] for i in select] for a in answers]
        for k in ("cpu_ns", "wall_ns"):
            assert row["service_" + k] == row["compute"][k] + row["setup"][k] > 0
        assert min(row["traced_peak_bytes"], row["untraced_maxrss_KiB"]) > 0


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker" and sys.argv[2] in ARMS:
        print(json.dumps(worker(sys.argv[2])))
    elif sys.argv[1:] == ["--check"]:
        validate(json.loads(SNAPSHOT.read_bytes()))
        print("P0.3 costs, dependencies and all nine answer sets match")
    elif sys.argv[1:] in (["--measure"], ["--record"]):
        pins, workers = sources(), {}
        for name in ARMS:
            data = subprocess.check_output([sys.executable, "-B", "-W", "error",
                                            __file__, "--worker", name])
            workers[name] = json.loads(data)
            print(name, workers[name]["service_wall_ns"], "ns", flush=True)
        result = dict(python=sys.version.split()[0], sources=pins, workers=workers)
        validate(result)
        if sys.argv[1] == "--record":
            with SNAPSHOT.open("x") as out:
                out.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
        else:
            print(json.dumps(result, sort_keys=True, indent=2))
    else:
        raise SystemExit("use --check, --record or --measure")
