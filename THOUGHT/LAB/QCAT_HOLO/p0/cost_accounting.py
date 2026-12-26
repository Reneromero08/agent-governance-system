"""P0.5 cold service ledger. Solver workers receive only a path name and a mode."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns
import tracemalloc


HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "accounting_receipt.json"
SNAPSHOT = HERE / "accounting_host.json"
ARMS = tuple(kind + "_" + query
             for kind in ("packed", "byte", "projected", "lookup", "active")
             for query in ("low", "both")) + ("scored_both",)


def inputs():
    rng = Random(20261209)
    for w in (8, 16, 32, 64):
        cases = [(bytes(rng.randint(0, 1) for _ in range(w)),
                  bytes(rng.randint(0, 1) for _ in range(w))) for _ in range(2)]
    return cases


def worker(arm, trace):
    """Only the parent process reads the deterministic receipt and compares outputs."""
    kind, query = arm.split("_")
    question = 3 if query == "both" else 1
    dirty = 2 if kind in ("active", "scored") else 0
    cases = inputs()
    if trace:
        tracemalloc.start()
    start, cpu = perf_counter_ns(), process_time_ns()
    # Reserve the loan for the whole service, including initialization and table build.
    bank = bytearray([3]) if dirty else None
    import geometry as g
    if kind == "packed":
        from cost_observer import direct
    elif kind == "byte":
        from direct import byte_rows as direct
    elif kind == "projected":
        import observer
    else:
        import runtime as rt
        rt.o.compass()
    if trace:
        setup_live, setup_peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
    prepared, prep_cpu = perf_counter_ns(), process_time_ns()
    p = g.coupled_program()
    built = perf_counter_ns()
    answers = []
    for left, right in cases:
        args = (p, left, right, 4096, question)
        if kind in ("byte", "packed"):
            answer = direct(*args)
        elif kind == "projected":
            answer = observer.observe(*args, direct=True)[0]
        elif kind == "lookup":
            # Same preparation and final verification. Only the readout changes.
            job = rt.prepare(*args)
            answer = rt.lookup(job, rt.Counter())
            job.run.advance()
            job = None
        else:
            answer = rt.solve(*args, bank, score=kind == "scored").answer
            if bank[0] != 3:
                raise AssertionError("loan changed")
        answers.append(answer)
    end, done_cpu = perf_counter_ns(), process_time_ns()
    if trace:
        _, compute_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        total_bits = 8 * max(setup_peak, compute_peak)
        return dict(answers=answers, setup_live_bytes=setup_live, setup_peak_bytes=setup_peak,
                    compute_peak_bytes=compute_peak, incremental_bytes=compute_peak-setup_live,
                    clean_bits=total_bits-dirty, borrowed_bits=dirty, total_bits=total_bits)
    return dict(answers=answers, setup_ns=prepared-start, build_ns=built-prepared,
                execute_ns=end-built, wall_ns=end-start, cpu_ns=done_cpu-cpu,
                setup_cpu_ns=prep_cpu-cpu, maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def sources():
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in
            ("cost_accounting.py", "accounting_receipt.json")}


def validate(snapshot):
    assert snapshot["sources"] == sources()
    receipt = json.loads(RECEIPT.read_bytes())
    for path, digest in receipt["sources"].items():
        assert sha256((HERE.parents[1] / path).read_bytes()).hexdigest() == digest
    assert set(snapshot["workers"]) == set(ARMS)
    cases = receipt["wall"][-2:]
    assert len(cases) == 2 and all(case["width"] == 64 for case in cases)
    for arm, data in snapshot["workers"].items():
        kind, q = arm.split("_")
        expected = [case[q]["answer"] for case in cases]
        time, trace = data["time"], data["trace"]
        assert time["answers"] == trace["answers"] == expected
        assert time["setup_ns"] + time["build_ns"] + time["execute_ns"] == time["wall_ns"]
        assert time["process_ns"] >= time["wall_ns"] > 0 and time["maxrss_KiB"] > 0
        assert time["cpu_ns"] >= time["setup_cpu_ns"] > 0
        assert trace["total_bits"] == 8 * max(trace["compute_peak_bytes"], trace["setup_peak_bytes"])
        assert trace["borrowed_bits"] == (2 if kind in ("active", "scored") else 0)
        assert trace["clean_bits"] + trace["borrowed_bits"] == trace["total_bits"]
        assert trace["incremental_bytes"] == trace["compute_peak_bytes"]-trace["setup_live_bytes"] > 0


def measure():
    data = dict(sources=sources(), workers={}, python=sys.version.split()[0])
    for arm in ARMS:
        row = {}
        for mode in ("time", "trace"):
            start = perf_counter_ns()
            raw = subprocess.check_output([sys.executable, "-B", "-W", "error",
                                           __file__, "--worker", arm, mode])
            elapsed = perf_counter_ns() - start
            row[mode] = json.loads(raw)
            if mode == "time":
                row[mode]["process_ns"] = elapsed
        data["workers"][arm] = row
        print(arm, row["time"]["wall_ns"], "ns", row["trace"]["total_bits"], "bits", flush=True)
    validate(data)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    if (len(sys.argv) == 4 and sys.argv[1] == "--worker" and sys.argv[2] in ARMS
            and sys.argv[3] in ("time", "trace")):
        print(json.dumps(worker(sys.argv[2], sys.argv[3] == "trace")))
    elif sys.argv[1:] == ["--check"]:
        validate(json.loads(SNAPSHOT.read_bytes()))
        print("All 11 services, 22 isolated workers, sources, answers and ledgers match")
    elif sys.argv[1:] in (["--measure"], ["--record"]):
        record = measure()
        if sys.argv[1] == "--record":
            with SNAPSHOT.open("x") as out:
                out.write(json.dumps(record, sort_keys=True, indent=2) + "\n")
        else:
            print(json.dumps(record, sort_keys=True, indent=2))
    else:
        raise SystemExit("use --check, --measure or --record")
