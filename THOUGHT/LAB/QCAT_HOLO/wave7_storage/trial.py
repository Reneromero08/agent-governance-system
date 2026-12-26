"""One frozen trial, deterministic replay and read-only receipt check. Run as a module."""
import argparse
import base64
import json
import os
from pathlib import Path
import platform
import resource
import secrets
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

import numpy as np

from . import evidence as ev, grader, score, storage as st
from .evidence import check, wire, digest

DIR = Path(__file__).resolve().parent
GATE = ev.ROOT / "_research/gates/qch-storage"
PLAN = GATE / "001.plan.json"
RESULT = GATE / "001.result.json"
PROOF = DIR / "receipt.json"
COST = DIR / "host.json"
REPORT = DIR / "comparison.json"
DOMAINS = ("reopen", "handoffs")
PINS = [
    "QCAT_HOLO/p0/observer.py", "QCAT_HOLO/p0/history.py", "QCAT_HOLO/p0/geometry.py",
    "_lib/verification/holo_history.py", "_tools/holo_history.py", "_tools/holo_native.py",
    "_tools/holo_native_sources.json", "_tools/holo_history_sources.json",
    ev.REPORTS+"reopen.holo", ev.REPORTS+"reopen_records.json",
    "CAT_CAS/active/birth_of_a_compass/compass_policy.py",
    "CAT_CAS/active/birth_of_a_compass/compass_world.py",
    "CAT_CAS/active/birth_of_a_distinction/world.py",
]


def pins():
    names = [ev.ROOT / p for p in PINS] + list(DIR.glob("*.py")) + [DIR / "PLAN.md"]
    return {str(p.relative_to(ev.ROOT)): digest(p.read_bytes()) for p in names}


def read(p):
    return json.loads(p.read_bytes())


def persist(path, data, compact=False):
    with path.open("xb") as f:
        f.write((wire(data) if compact else json.dumps(data, indent=2, allow_nan=False).encode())+b"\n")
        f.flush()
        os.fsync(f.fileno())


def call(task, *args, data=None):
    start = perf_counter_ns()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    outgoing = b"" if data is None else wire(data)
    out = subprocess.run([sys.executable, "-B", "-W", "error", "-m",
                          "QCAT_HOLO.wave7_storage.worker", task, *args],
                         input=outgoing, stdout=subprocess.PIPE, check=True, timeout=150).stdout
    now = resource.getrusage(resource.RUSAGE_CHILDREN)
    charge = dict(elapsed_ns=perf_counter_ns()-start, inbound=len(outgoing), outbound=len(out),
                  user_s=now.ru_utime-before.ru_utime, system_s=now.ru_stime-before.ru_stime,
                  block_in=now.ru_inblock-before.ru_inblock, block_out=now.ru_oublock-before.ru_oublock)
    if task == "serve":
        return out, charge
    result = json.loads(out)
    charge.update(result.pop("host"))
    return result, charge


def setup(name, base):
    raw, cost = call("source", name)
    corpus = raw["training"]
    records = {key: base64.b64decode(blob) for key, blob in corpus["data"].items()}
    data = dict(source=raw["audit"], training_sha256=digest(wire(corpus)), records=len(records),
                checks=len(corpus["edges"]), policies={})
    host = dict(source=cost, pack={}, service={})
    roots = {}
    for method in st.ARMS:
        result, worker = call("pack", method, base/method, data=corpus)
        worker["stages_ns"] = result.pop("timings")
        host["pack"][method] = worker
        layout, disks = result["layout"], result["disks"]
        roots[method] = [d["root"] for d in disks]
        files = [d["size"] for d in disks]
        allocated = [d["allocated"] for d in disks]
        data.setdefault("file_bytes", files[0])
        data.setdefault("allocated_bytes", sum(allocated))
        check(files == [data["file_bytes"]]*8 and sum(allocated) == data["allocated_bytes"],
              "unmatched storage sizes")
        check(all(sorted(set(js)) == sorted(js) and js for js in layout["placements"].values()),
              "co-located replicas")
        check(set(layout["placements"]) == set(records), "omitted evidence")
        data["policies"][method] = dict(layout=layout, disk=files, allocated=allocated,
                                       streams=[d["payload"] for d in disks])
    return data, host, (records, corpus["edges"], roots)


def run_service(name, nonce, base, data, host, prepared):
    records, edges, roots = prepared
    jobs, pool = ev.draw(name, edges, nonce)
    labels = grader.labels(name, records, jobs)
    data.update(jobs=jobs, population=pool, truth=digest(wire(labels)), trusted_root_bytes=256)
    for arm in st.ARMS:
        method = data["policies"][arm]
        out, cost = call("serve", name, base/arm, data=dict(roots=roots[arm], jobs=jobs))
        mark = perf_counter_ns()
        graded, worker = grader.grade(out, jobs, labels, records, method["layout"])
        cost["external_grade_ns"] = perf_counter_ns()-mark
        del out
        metrics = worker["metrics"]
        cost.update(worker["host"])
        cost["batch"] = [[m[k] for k in ("mount_ns", "decode_ns", "verify_ns", "send_ns", "total_ns")]
                         for m in metrics]
        cost["resident_reads"] = sum(8-len(m["lost"]) for m in metrics)
        cost["logical_read_bytes"] = cost["resident_reads"]*data["file_bytes"]
        cost["response_bytes"] = sum(r[1] for r in graded)
        cost["max_guarded_error"] = max(m["guard"] for m in metrics)
        host["service"][arm] = cost
        method["packets"] = graded
        data["observer"] = worker["observer"]
        print(name, arm, "93 masks verified", flush=True)


def experiment(location, replay=None):
    start, cpu = perf_counter_ns(), process_time_ns()
    check(all(os.getenv(s) == "1" for s in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")),
          "set single-thread BLAS and OpenMP")
    location = Path(location).resolve()
    check(location.is_dir() and not any(location.iterdir()), "supply a fresh empty fixture directory")
    if replay is None:
        check(not any(p.exists() for p in [PROOF, COST, REPORT, RESULT, DIR/"challenge.json"]),
              "single trial already opened")
    plan = read(PLAN)
    receipt = dict(registration=digest(PLAN.read_bytes()), sources=pins(), cases={})
    host = dict(python=platform.python_version(), numpy=np.__version__, system=platform.platform(),
                cases={}, batch_units="mount, decode and inventory, verify, pipe write, total in ns")
    private = {}
    for name in DOMAINS:
        root = location / name
        root.mkdir()
        receipt["cases"][name], host["cases"][name], private[name] = setup(name, root)
        print(name, "all policies packed and read back", flush=True)
    # Native commit timestamps vary. Bind the full stable streams and the actual mount roots.
    stable = digest(wire(receipt))
    if replay is None:
        challenge = dict(seal=stable, roots={n: private[n][2] for n in DOMAINS}, nonce=secrets.token_hex(32))
        persist(DIR/"challenge.json", challenge)
    else:
        challenge = read(DIR/"challenge.json")
        check(stable == challenge["seal"], "pre-challenge drift")
    nonce = receipt["nonce"] = challenge["nonce"]
    for name in DOMAINS:
        run_service(name, nonce, location/name, receipt["cases"][name], host["cases"][name], private[name])
    check(receipt["sources"] == pins(), "source drift")
    host["driver"] = dict(wall_ns=perf_counter_ns()-start, cpu_ns=process_time_ns()-cpu,
                          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    gate, comparison = score.gate(receipt, host, plan)
    if replay is None:
        persist(PROOF, receipt, True)
        persist(COST, host, True)
        persist(REPORT, comparison)
        persist(RESULT, gate)
    else:
        check(wire(receipt) == wire(replay), "replay mismatch")
        print("All payloads, layouts, replies and masks reproduced")
        print("New driver costs", host["driver"])
    return comparison


def verify():
    from _tools.research_gate import score as classify
    plan, data, host = read(PLAN), read(PROOF), read(COST)
    check(data["registration"] == digest(PLAN.read_bytes()) and data["sources"] == pins(), "source drift")
    challenge = read(DIR/"challenge.json")
    check(challenge["nonce"] == data["nonce"], "nonce mismatch")
    pre = {k: v for k, v in data.items() if k != "nonce"}
    for d in pre["cases"].values():
        for k in ("jobs", "population", "truth", "trusted_root_bytes", "observer"):
            del d[k]
        for arm in d["policies"].values():
            del arm["packets"]
    check(digest(wire(pre)) == challenge["seal"], "allocation drift")
    rows, report = score.gate(read(PROOF), host, plan)
    check(read(RESULT) == rows and read(REPORT) == report, "gate or report mismatch")
    print(classify(plan, rows))
    for domain, entry in report.items():
        for label, r in entry["panels"].items():
            print(domain, label, r["out_of"], r["hits"], r["best"])
    return read(PROOF)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", metavar="FIXTURES")
    group.add_argument("--replay", metavar="FIXTURES")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.record:
        experiment(args.record)
    elif args.replay:
        experiment(args.replay, verify())
    else:
        verify()
