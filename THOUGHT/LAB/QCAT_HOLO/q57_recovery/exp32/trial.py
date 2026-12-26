"""Experiment 32. One immutable draw, an append-only work log and a read-only replay."""
import argparse
import json
import os
from pathlib import Path
import secrets
from statistics import median
import subprocess
import sys
import time

from ..circuits import GATE, ROOT, digest, read, require, save, wire

HERE = Path(__file__).resolve().parent
DRAW, LOG, PAIRS = (HERE/name for name in ("draw.json", "runs.jsonl", "pairs.json"))
PLAN = GATE/"002.plan.json"
PANELS = (4, 8, 64, 512)
TOL = 2e-7


def seals():
    files = [HERE/name for name in ("GOAL.md", "PLAN.md", "diary.py", "receiver.py",
             "independent.py", "simulator.py", "test_receiver.py", "worker.py", "trial.py")]
    files += [PLAN, HERE.parent/"circuits.py",
              ROOT/"CAT_CAS/4_holographic/32_traversable_wormhole/2_wormhole_infinity.py"]
    result = {}
    for p in files:
        path = p.relative_to(ROOT).as_posix()
        data = subprocess.check_output(["git", "show", "HEAD:THOUGHT/LAB/"+path], cwd=ROOT)
        require(p.read_bytes() == data, "commit before the draw: "+path)
        result[path] = digest(data)
    return result


def arms(n):
    return ["qr", "schmidt", "polar"] + (["dense"] if n <= 8 else [])


def schedule():
    yield 0, "diary", 0
    for r in range(3):
        for n in PANELS:
            names = arms(n)
            for method in names[r:]+names[:r]:
                yield n, method, r
    for n in PANELS:
        yield n, "control", 0


def cold(seed, n, mode):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    request = wire([seed, n, mode])
    proc = subprocess.run([sys.executable, "-B", "-W", "error", "-m", __package__+".worker"],
                          cwd=ROOT, input=request, capture_output=True, env=env, timeout=90)
    require(proc.returncode == 0, proc.stderr.decode(errors="replace")[-1700:])
    info, payload = proc.stdout.split(b"\n", 1)
    costs, rows = json.loads(info), json.loads(payload)
    require(costs["output_bytes"] == len(payload), "truncated response")
    costs.update(request_bytes=len(request), response_bytes=len(proc.stdout),
                 payload_hash=digest(payload), driver_ns=time.process_time_ns()-cpu,
                 elapsed_ns=time.perf_counter_ns()-start)
    return costs, rows


def collect(seed):
    seen = {}
    with LOG.open("xb") as f:
        for n, mode, repeat in schedule():
            key = n, mode
            f.write(wire(dict(begin=[n, mode, repeat]))+b"\n")
            f.flush()
            costs, rows = cold(seed, n, mode)
            record = dict(panel=n, method=mode, repeat=repeat, costs=costs)
            if key in seen:
                require(wire(rows) == seen[key], "non-repeatable output")
            else:
                seen[key] = wire(rows)
                record["observations"] = rows
            f.write(wire(record)+b"\n")
            f.flush()
            print(n, mode, repeat, "saved", flush=True)


def logs():
    data, times = {}, {}
    lines = LOG.read_bytes().splitlines()
    calls = list(schedule())
    require(len(lines) == 2*len(calls), "incomplete or extra calls")
    for (n, mode, r), begin, end in zip(calls, lines[::2], lines[1::2], strict=True):
        require(json.loads(begin) == dict(begin=[n, mode, r]), "bad start")
        row = json.loads(end)
        require((row["panel"], row["method"], row["repeat"]) == (n, mode, r), "bad call")
        key = n, mode
        if r == 0:
            data[key] = row["observations"]
        times.setdefault(key, []).append(row["costs"])
        require(digest(wire(data[key])) == row["costs"]["payload_hash"], "payload differs")
    return data, times


def report(data, timings):
    import numpy as np
    from .simulator import maxabs, unpack
    rows = {}
    for n in PANELS:
        qr = data[n, "qr"]
        control = data[n, "control"]
        signal, noise, shared = [], [], []
        for x, c in zip(qr, control, strict=True):
            oracle = c["independent"]
            signal.append(x["bell"] - c["wrong"]["bell"])
            noise.append(abs(x["bell"] - c["sham"]["bell"]))
            shared.extend((oracle["check"], c["stream_error"], c["wrong"]["error"],
                           c["sham"]["error"], maxabs(unpack(c["sham"]["choi"])-unpack(x["choi"])),
                           maxabs(unpack(c["predicted"])-unpack(x["choi"]))))
        costs, seconds, qualified = {}, {}, []
        for method in arms(n):
            bills = timings[n, method]
            seconds[method] = [b["elapsed_ns"]/1e9 for b in bills]
            obs = data[n, method]
            errors = shared.copy()
            for a, c in zip(obs, control, strict=True):
                require(a["code"] == c["code"] and a["input_hash"] == c["input_hash"],
                        "mismatched pair")
                expected = c["independent"]["polar" if method == "polar" else "optimized"]
                errors.extend((a["error"], a["orthogonality"], abs(a["bell"]-expected)))
            costs[method] = {"max cold seconds":max(seconds[method]),
                             "peak MiB":max(b["peak_mib"] for b in bills),
                             "max check error":max(errors), "borrowed qubits":0}
            if method != "qr" and max(errors) <= TOL and all(
                    a["bell"] >= b["bell"]-TOL for a, b in zip(obs, qr, strict=True)):
                qualified.append(method)
        require(qualified, "no valid rival")
        best = min(qualified, key=lambda name: median(seconds[name]))
        ratio = median(seconds["qr"])/median(seconds[best])
        reserve = max(seconds["qr"])/min(min(seconds[k]) for k in qualified) - ratio
        valid = max(a["max check error"] for a in costs.values()) <= TOL
        valid &= all(a["bell"] >= b["bell"]-TOL for k in arms(n)
                     for a, b in zip(qr, data[n, k], strict=True))
        rows[f"diary-emissions-{n}-x8"] = dict(
            candidate=dict(value=ratio, costs=costs["qr"]),
            baseline=dict(value=1., costs=costs[best]), baseline_method=best,
            uncertainty=max(0., reserve), valid=bool(valid),
            signal=float(np.mean(signal)), noise=max(noise),
            all_costs=costs, qualified=qualified, seconds=seconds)
    return dict(plan_sha256=digest(PLAN.read_bytes()), trials=["exp32-"+digest(DRAW.read_bytes())],
                ledger_sha256=digest(LOG.read_bytes()), rows=rows)


def replay(draw, data):
    """One new process for every unique answer. Keep recorded host times intact."""
    bill = dict(calls=0, wall_ns=0, cpu_ns=0, peak_mib=0.)
    for (n, method), expected in data.items():
        cost, actual = cold(draw["seed"], n, method)
        require(wire(actual) == wire(expected), f"numeric replay differs at {n}/{method}")
        bill["calls"] += 1
        bill["wall_ns"] += cost["elapsed_ns"]
        bill["cpu_ns"] += cost["process_ns"] + cost["driver_ns"]
        bill["peak_mib"] = max(bill["peak_mib"], cost["peak_mib"])
    print("All receiver outputs and controls reproduced", bill)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("mode", choices=("draw", "run", "replay", "check"))
    mode = args.parse_args().mode
    files = seals()
    if mode == "draw":
        require(not DRAW.exists() and not LOG.exists(), "draw already made")
        save(DRAW, dict(seed=secrets.token_hex(32), files=files,
                        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                         text=True).strip()))
        return
    draw = read(DRAW)
    require(draw["files"] == files, "draw sources changed")
    frozen = subprocess.check_output(["git", "show", "HEAD:THOUGHT/LAB/"+str(DRAW.relative_to(ROOT))],
                                     cwd=ROOT)
    require(frozen == DRAW.read_bytes(), "commit draw first")
    if mode == "run":
        require(not LOG.exists() and not PAIRS.exists(), "single trial already opened")
        collect(draw["seed"])
    data, times = logs()
    pairs = report(data, times)
    if mode == "run":
        save(PAIRS, pairs)
    else:
        require(read(PAIRS) == pairs, "gate rows changed")
    if mode == "replay":
        replay(draw, data)
    print("Validated", len(pairs["rows"]), "panels,", len(list(schedule())), "calls")


if __name__ == "__main__":
    main()
