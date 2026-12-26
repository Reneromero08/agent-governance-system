"""Compare the square with direct lookup on the very same terminal table."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

from cost_geometry import fixtures, sample
import geometry as g


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "runtime_host.json"


def sources():
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in
            ("cost_runtime.py", "cost_geometry.py", "runtime_receipt.json", "runtime.py")}


def measure():
    inputs = fixtures()
    start = perf_counter_ns()
    import runtime as rt
    rt.o.compass()
    p = g.coupled_program()
    setup = perf_counter_ns() - start
    observations = []
    for left, right in inputs:
        start = perf_counter_ns()
        job = rt.prepare(p, left, right, 4096, rt.o.BOTH)
        preparation = perf_counter_ns() - start
        bank = bytearray([3])

        def square():
            work = Counter()
            tag = rt._stage(job, bank, work)
            return tag, work

        def simple():
            work = Counter()
            answer = rt.lookup(job, work)
            return answer, work

        (tag, work), stage = sample(square)
        (expected, reads), lookup = sample(simple)
        start = perf_counter_ns()
        job.run.advance()
        answer = rt._publish(job, bank, tag, work)
        final = perf_counter_ns() - start
        assert bank == bytearray([3]) and expected == answer
        observations.append(dict(answer=list(answer), prepare_ns=preparation, join_publish_ns=final,
                                 stage=stage, lookup=lookup, square_work=dict(work),
                                 lookup_work=dict(reads)))
    return dict(setup_ns=setup, cases=observations, python=sys.version.split()[0],
                maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def validate(row):
    assert row["sources"] == sources()
    receipt = json.loads((HERE / "runtime_receipt.json").read_bytes())
    for path, digest in receipt["sources"].items():
        assert sha256((HERE.parents[1] / path).read_bytes()).hexdigest() == digest
    assert len(row["cases"]) == 2 and row["setup_ns"] > 0 and row["maxrss_KiB"] > 0
    for data, ref in zip(row["cases"], receipt["wall"][-2:], strict=True):
        assert data["answer"] == ref["both"]
        assert data["square_work"] == ref["stage"] and data["lookup_work"] == ref["lookup"]
        assert min(data["prepare_ns"], data["join_publish_ns"]) > 0
        for name in ("stage", "lookup"):
            assert min(data[name]["traced_peak_bytes"], data[name]["wall_ns"]) > 0


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    if sys.argv[1:] == ["--check"]:
        validate(json.loads(SNAPSHOT.read_bytes()))
        print("P0.4 sources, table comparisons and costs match")
    elif sys.argv[1:] in (["--measure"], ["--record"]):
        record = dict(sources=sources(), **measure())
        validate(record)
        output = json.dumps(record, sort_keys=True, indent=2)
        if sys.argv[1] == "--record":
            with SNAPSHOT.open("x") as out:
                out.write(output + "\n")
        print(output)
    else:
        raise SystemExit("use --check, --measure or --record")
