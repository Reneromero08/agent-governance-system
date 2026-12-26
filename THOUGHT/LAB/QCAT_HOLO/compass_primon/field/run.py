"""Single-opening Primon trial. All outputs exclusive. Replay writes nothing."""
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import secrets
import subprocess
import sys
from time import perf_counter_ns as clock, process_time_ns as cpu


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
GATE = LAB / "_research/gates/compass-primon-design/002.plan.json"
ROOT = LAB / "CAT_CAS/active/birth_of_a_compass/knowability_engine"
KEY = "52f1e2bb5488ae75918fb3a67a5bcc3022ebcc016a3d5e3c971aa48441ff2c74"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import source_audit as judge
import policy


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def get(name):
    return json.loads((HERE/name).read_bytes())


def emit(name, data):
    with (HERE/name).open("xb") as f:
        f.write(data if isinstance(data,bytes) else
                json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=LAB)


def frozen(commit):
    assert digest(GATE) == KEY
    files = [GATE, HERE.parent/"ledger.py", ROOT/"conductor/bank.py"]
    files += [ROOT/"extreme"/name for name in ("compile_bank.py", "reader.py", "bank.json")]
    files += [HERE/name for name in ("PLAN.md", "screen.json", "screen.py", "run.py",
                                     "policy.py", "source_audit.py")]
    result = {}
    for f in files:
        relative = str(f.relative_to(LAB))
        assert git("show", commit + ":THOUGHT/LAB/" + relative) == f.read_bytes(), relative
        result[relative] = digest(f)
    return result


def new_logs(cases):
    return [dict(orders={}, answers={}, work={}, nonzero={}) for _ in cases]


def conduct(arm, cases, logs):
    start, parent = clock(), cpu()
    metrics = {}
    wire = Counter()
    times = []
    cmd = [sys.executable, "-B", "-W", "error", str(HERE/"policy.py"), arm]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        def read():
            raw = worker.stdout.readline()
            if not raw:
                raise EOFError(arm)
            wire["from_reader"] += len(raw)
            return raw

        def send(raw):
            wire["to_reader"] += len(raw)
            worker.stdin.write(raw)
            worker.stdin.flush()

        metrics["setup"] = json.loads(read())
        metrics["start_ns"] = clock()-start
        for case, record in zip(cases,logs,strict=True):
            path, distinct = [], set()
            query_bytes = value_bytes = sensor = 0
            before = clock()
            send(b"start\n")
            while True:
                msg = read()
                if msg.startswith(b"{"):
                    break
                p = int(msg)
                if p in distinct or not 16384 < p <= 262144 or len(path) >= 21100:
                    raise ValueError("unpriced, duplicate or out of range")
                distinct.add(p)
                path.append(p)
                query_bytes += len(msg)
                then = clock()
                value = judge.reply(case,p)
                sensor += clock()-then
                response = (str(value) + "\n").encode()
                send(response)
                value_bytes += len(response)
                data = record["nonzero"]
                if value:
                    pair = [value.numerator, value.denominator]
                    assert data.setdefault(str(p), pair) == pair
                else:
                    assert str(p) not in data
            report = json.loads(msg)
            record["orders"][arm] = path
            record["answers"][arm] = report["answer"]
            record["work"][arm] = report["counts"]
            times.append([clock()-before,report["cpu"],sensor,query_bytes,value_bytes])
        send(b"end\n")
        metrics.update(json.loads(read()))
        assert worker.wait() == 0
    metrics.update(wall_ns=clock()-start, controller_ns=cpu()-parent, wire=dict(wire),
                   per_case=times)
    return metrics


def run(seed, screen_result):
    t, c = clock(), cpu()
    cases, eligible = judge.draw(seed)
    logs = new_logs(cases)
    host = dict(draw_ns=clock()-t, measurements={})
    for arm in policy.ARMS:
        usage = conduct(arm, cases, logs)
        host["measurements"][arm] = usage
        print("Acquisition complete",arm,flush=True)
    check = clock()
    audit = judge.verify(cases,logs,policy.ARMS,screen_result)
    host["audit_ns"] = clock()-check
    host.update(wall_ns=clock()-t, controller_ns=cpu()-c, rss_KiB=resource.getrusage(0).ru_maxrss)
    return dict(cases=cases, eligibility=eligible, logs=logs, audit=audit), host


def analyze(data, host, screen_cost):
    panels = json.loads(GATE.read_bytes())["holdouts"]
    assert panels == ["e13-"+k+"-02" for k in judge.PANELS]
    cases, logs = data["cases"],data["logs"]
    assert len(cases)==len(logs)==judge.SIZE*len(panels)
    arms = policy.ARMS
    checks = data["audit"]
    assert checks["rounded_collisions"] == judge.SIZE * 21100
    summary, rows = {}, {}
    for panel, key in zip(judge.PANELS,panels,strict=True):
        ids = [i for i,r in enumerate(cases) if r["panel"]==panel]
        assert len(ids)==judge.SIZE
        counts, costs, work, sizes = {}, {}, {}, {}
        for arm in arms:
            paths = [logs[i]["orders"][arm] for i in ids]
            counts[arm] = [len(r) for r in paths]
            m = host["measurements"][arm]
            sizes[arm] = [sum(m["per_case"][i][j] for i in ids) for j in range(5)]
            work[arm] = dict(sum((Counter(logs[i]["work"][arm]) for i in ids), Counter()))
            precision = max((logs[i]["nonzero"].get(str(p),(0,1))[1].bit_length()
                             for i in ids for p in logs[i]["orders"][arm]), default=1)
            costs[arm] = {
                "max queries per signal":max(counts[arm]),
                "highest prime":max(map(max,paths)),
                "max reply denominator bits":precision,
                "charged wall seconds":(screen_cost["total_wall_ns"]+host["draw_ns"]+
                                        host["audit_ns"]+m["wall_ns"])/1e9,
                "peak process MiB":max(screen_cost["peak_KiB"],m["rss_KiB"],host["rss_KiB"])/1024}
        totals = {k:sum(v) for k,v in counts.items()}
        best = min(arms[1:],key=totals.get)
        changes = {}
        for arm in arms[1:]:
            gaps = [u-v for u,v in zip(counts[arm],counts["pooled"],strict=True)]
            changes[arm] = dict(wins=sum(x>0 for x in gaps),ties=gaps.count(0),
                                losses=sum(x<0 for x in gaps),net=sum(gaps),
                                smallest=min(gaps),largest=max(gaps),
                                worst_leave_one_mean=(sum(gaps)-max(gaps))/(len(gaps)-1))
        summary[key] = dict(totals=totals, best=best, changes=changes, costs=costs,
                            case_sums=sizes, stages=work)
        rows[key] = dict(candidate=dict(value=totals["pooled"],costs=costs["pooled"]),
                         baseline=dict(value=totals[best],costs=costs[best]),
                         signal=max(0,totals["cover"]-totals["pooled"]),
                         noise=checks["controls_failed"], valid=True, uncertainty=0)
    assert sum(sum(s["totals"].values()) for s in summary.values()) == checks["paid_replies"]
    return summary,dict(plan_sha256=KEY,trials=["e13-one-opening"],rows=rows)


def show(summary):
    for panel,line in summary.items():
        print(panel,line["totals"],"best",line["best"],flush=True)


def opening():
    if (HERE/"opening.json").exists() or GATE.with_name("002.result.json").exists():
        raise SystemExit("opening already spent")
    commit = git("rev-parse","HEAD").decode().strip()
    pins = frozen(commit)
    screening = get("screen.json")
    assert len(screening["test"]["witness_counts"])==8 and screening["test"]["cycle"]
    seed = secrets.token_hex(32)
    emit("opening.json",dict(seed_sha256=sha256(seed.encode()).hexdigest(),commit=commit,
                             pins=pins,python=sys.version.split()[0],numpy=policy.cb.np.__version__))
    try:
        data,host = run(seed,screening["test"])
        summary,evidence = analyze(data,host,screening["cost"])
        assert frozen(commit) == pins
        emit("receipts.json.gz",gzip.compress(encode(data),compresslevel=6,mtime=0))
        emit("host.json.gz",gzip.compress(encode(host),compresslevel=6,mtime=0))
        emit("summary.json",summary)
        emit("pairs.json",evidence)
        names = ("opening.json","receipts.json.gz","host.json.gz","summary.json","pairs.json")
        emit("release.json",dict(seed=seed,files={k:digest(HERE/k) for k in names},audit=data["audit"]))
    except BaseException as ex:
        emit("failure.json",dict(seed=seed,reason=repr(ex)))
        raise
    show(summary)


def replay():
    import screen
    opening, release = get("opening.json"),get("release.json")
    assert opening["pins"] == frozen(opening["commit"])
    for name,pin in release["files"].items():
        assert digest(HERE/name) == pin
    assert sha256(release["seed"].encode()).hexdigest()==opening["seed_sha256"]
    screening = get("screen.json")
    assert screen.check()[0] == screening["test"]
    data,_ = run(release["seed"], screening["test"])
    assert data["audit"] == release["audit"]
    assert encode(data)==gzip.decompress((HERE/"receipts.json.gz").read_bytes())
    host=json.loads(gzip.decompress((HERE/"host.json.gz").read_bytes()))
    summary,evidence=analyze(data,host,screening["cost"])
    assert summary == get("summary.json") and evidence == get("pairs.json")
    show(summary)
    print("Verified source, screen, complete order and value logs, verdicts, control and paired rows")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions are required")
    if sys.argv[1:]==["--open"]:
        opening()
    elif sys.argv[1:]==["--check"]:
        replay()
    else:
        raise SystemExit("choose --open once or --check")
