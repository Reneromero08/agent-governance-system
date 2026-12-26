"""Reconstruct practical and paired costs from the recorded trial, without rerunning it."""
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(file):
    raw = (ROOT/file).read_bytes()
    return json.loads(gzip.decompress(raw) if file.endswith(".gz") else raw)


def ledger():
    for file, digest in load("release.json")["files"].items():
        assert sha256((ROOT/file).read_bytes()).hexdigest() == digest
    raw, host, summary = load("receipts.json.gz"), load("host.json.gz"), load("summary.json")
    screen = load("screen.json")
    logs, cases, m = raw["logs"], raw["cases"], host["measurements"]
    readings = {a:[len(row["orders"][a]) for row in logs] for a in m}
    first, left, right = screen["test"]["primes"]
    route = Counter()
    for i,(row,spec) in enumerate(zip(logs,cases,strict=True)):
        truth = set(c[0] for c in spec["parts"])
        expected = truth.pop() if len(truth)==1 else "mixed"
        assert set(row["answers"].values()) == {expected}
        path = row["orders"]["pooled"]
        assert path[0] == first
        value = Fraction(*row["nonzero"].get(str(first),[0,1]))
        if value in (0,2):
            assert path[1] == (left if value==0 else right)
            route[str(value)] += 1
        else:
            route["other"] += 1
        for a in m:
            order = row["orders"][a]
            req = sum(len(str(p))+1 for p in order)
            ans = sum(len(str(Fraction(*row["nonzero"].get(str(p),[0,1]))))+1 for p in order)
            assert m[a]["per_case"][i][3:]==[req,ans]
            assert readings[a][i]==len(set(order))
    arms, panels = {}, {}
    for name, data in m.items():
        total = sum(readings[name])
        wall, reader, sensor, ask, ans = (sum(col) for col in zip(*data["per_case"],strict=True))
        arms[name] = dict(queries=total,setup_s=data["start_ns"]/1e9,session_s=data["wall_ns"]/1e9,
                          case_s=wall/1e9,reader_cpu_s=reader/1e9,coefficient_s=sensor/1e9,
                          full_cpu_s=(data["controller_ns"]+data["cpu"])/1e9,
                          peak_KiB=data["rss_KiB"],wire_bytes=sum(data["wire"].values()),
                          query_bytes=ask,reply_bytes=ans,average=total/len(cases),
                          max_queries=max(readings[name]),unique=len({p for r in logs for p in r["orders"][name]}))
    for key,panel in summary.items():
        ids = [j for j,row in enumerate(cases) if row["panel"] == key.split("-")[1]]
        total = {name:sum(values[i] for i in ids) for name,values in readings.items()}
        assert total == panel["totals"]
        best = panel["best"]
        assert min(v for a,v in total.items() if a!="pooled") == total[best]
        gaps = [readings[best][i]-readings["pooled"][i] for i in ids]
        assert sum(gaps) == panel["changes"][best]["net"]
        per_panel = {}
        for a in m:
            per_panel[a] = sum(m[a]["per_case"][i][0] for i in ids)/1e9
        panels[key] = dict(orders=total,counts=panel["changes"][best],
                           second=best,seconds=per_panel,
                           best_seconds=min((s,a) for a,s in per_panel.items() if a!="pooled"))
    # Additional equal cost per request on this same service. No artificial delay.
    x = arms["pooled"]
    for a,alt in arms.items():
        if a == "pooled":
            continue
        gap = alt["queries"] - x["queries"]
        if gap > 0:
            alt["break_even_extra_us"] = {
                unit:max(0, (x[unit]-alt[unit])*1e6/gap) for unit in ("case_s","session_s")}
    assert sum(a["queries"] for a in arms.values()) == raw["audit"]["paid_replies"]
    return dict(prices=arms, cases=panels, first_reply_counts=dict(route),
                eligibility=raw["eligibility"], audit=raw["audit"], preflight=screen["cost"],
                shared={k:v for k,v in host.items() if k!="measurements"})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    print(json.dumps(ledger(),sort_keys=True,indent=2))
