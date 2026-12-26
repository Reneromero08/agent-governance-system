"""Independent margin/witness checks, cost accounting and Lab decision."""
from collections import Counter, defaultdict
from itertools import combinations
from .questions import HERE, ROOT, PANELS, key, load, save, require, wire
from .decision import cases, specialize
from _tools.research_gate import score, STOP, REVIEW

PLAN = ROOT/"_research/gates/qch-transfer/001.plan.json"
RESULT = PLAN.with_name("001.result.json")
SCORES = HERE/"scores.json"
PAIRS = HERE/"pairs.json"
ROUTES = ("formal", "arithmetic", "direct", "target")


def historical():
    """Known Wave 11 layout. Check coverage of all bulk and intermediate slots only."""
    def recovered(keep):
        return len({k for j in keep for k in (j % 4, 4+j % 8, 12+j % 8, 20+j % 8)})
    hist = Counter(recovered(s) for s in combinations(range(16), 8))
    require(sum(hist.values()) == 12870 and hist[28] == 256, "historical control")
    return dict(coverage={str(n): v for n, v in hist.items()}, contiguous=recovered(range(8)),
                even=recovered(range(0,16,2)), counted_in_trial=False)


def check_case(panel, job, result, item):
    coarse, labels, r, e = cases(panel, job)
    actual = result["readings"]
    require(labels == result["answers"] and len(actual) == len(labels) == len(coarse), "answer drift")
    error = max(abs(a-b) for x, y in zip(coarse, actual) for a, b in zip(x,y,strict=True))

    def distance(matrix, i, j):
        return max(map(abs, (x-y for x, y in zip(matrix[i],matrix[j],strict=True))))

    def minimum(matrix):
        return min((distance(matrix, i, j)-2*r, i, j)
                   for i,j in combinations(range(len(labels)), 2) if labels[i] != labels[j])

    lo = minimum(coarse)[0]
    real, i, j = minimum(actual)
    a,b = item["pair"]
    decision = "no" if lo+2*e <= 0 else ("yes" if lo-2*e > 0 else "defer")
    checks = dict(calibration=error <= e, interval=abs(real-lo) <= 2*e,
                  digest_input=item["eps"] == 2*e and item["obs"] == lo,
                  answer=decision == item["label"],
                  oracle=("yes" if real > 0 else "no") == result["label"],
                  predicted_pair=labels[a] != labels[b] and distance(coarse,a,b)-2*r == lo,
                  common_reading=item["label"] != "no" or distance(actual,a,b) <= 2*r)
    audit = dict(checks_failed=[k for k,v in checks.items() if not v], margin=real,
                 closest=[i,j], max_error=error, allowed=e)
    if real <= 0 or item["label"] == "no":
        # Give the actual intersection witness, including for deferred cases.
        left, right = (a,b) if item["label"] == "no" else (i,j)
        y = [max(u,v)-r for u,v in zip(actual[left], actual[right])]
        audit.update(colliding=[left,right], common=y)
        if any(abs(u-v)>r for k in (left,right) for u,v in zip(actual[k], y)):
            audit["checks_failed"].append("infeasible intersection")
    return audit


def charge(method, p, truth, f_log, t_log, install):
    expected = [r["label"] for r in truth["outcomes"]]
    proposed = expected if method == "target" else p[method]["labels"]
    require(len(expected) == len(proposed) == 32 and set(proposed) <= {"yes","no","defer"}, "size or tags")
    indices = [i for i, y in enumerate(proposed) if y == "defer"]
    stages = [t_log["target"]] if method == "target" else [f_log["calibrate"], f_log[method]]
    answers = proposed.copy()
    if indices:
        rerun = truth["reruns"][method]
        require(rerun["indices"] == indices and rerun["outcomes"] == [truth["outcomes"][i] for i in indices],
                "fallback discrepancy")
        for i,r in zip(indices, rerun["outcomes"], strict=True):
            answers[i] = r["label"]
        stages.append(t_log[method])
    wrong = sum(a != b for a,b in zip(answers,expected))
    live = sum(x["elapsed_ns"] for x in stages)/1e9
    cpu = sum(x["user_s"]+x["system_s"]+x["child_cpu_s"]+x["driver_ns"]/1e9 for x in stages)
    peak = max(max(x["peak_kib"], x["child_peak_kib"]) for x in stages)
    setup, setup_cpu = 0, 0
    if method == "formal":
        setup = install["elapsed_ns"]/1e9
        setup_cpu = install["process_ns"]/1e9+install["lean_cpu_s"]
        peak = max(peak, install["peak_kib"], install["lean_peak_kib"])
    return dict(live_s=live, standalone_s=live+setup, shared_s=live+setup/len(PANELS),
                cpu_s=cpu, shared_cpu_s=cpu+setup_cpu/len(PANELS), peak_mib=peak/1024,
                wrong=wrong, fallbacks=len(indices), resolved=len(answers), output_bytes=len(wire(answers)),
                target_cases=32 if method == "target" else len(indices),
                stdin_bytes=sum(x["request"] for x in stages),
                stdout_bytes=sum(x["response"] for x in stages))


def gate_arm(ledger, baseline):
    return dict(value=ledger["shared_s"]/baseline,
                costs={"standalone seconds": ledger["standalone_s"],
                       "process peak MiB": ledger["peak_mib"], "wrong claims": ledger["wrong"],
                       "fallback cases": ledger["fallbacks"]})


def grade(pred, truth, f_logs, t_logs):
    install = load(HERE/"installation.json")
    scores = dict(historical=historical(), panels={})
    pairs = dict(plan_sha256=key(PLAN.read_bytes()), trials=[load(HERE/"draw.json")["seed"]], rows={})
    for name in PANELS:
        p, t = pred[name], truth[name]
        jobs = p["packet"]["jobs"]
        cert = p["formal"]["certificates"]
        labels = p["formal"]["labels"]
        bridge = specialize(cert)
        require(len(jobs) == 32 and labels == [x["label"] for x in cert]
                and key(bridge.encode()) == p["formal"]["bridge"], "case linkage")
        proof = p["formal"]["formalgen"]
        require(proof["kernel"] == "lean_kernel_verified" and
                all(f"QCHTransfer.case{i:02d}" in proof["public"] for i in range(32)), "proof receipt")
        from FORMALGEN.formalgen.theorem_library import TheoremLibrary
        source = TheoremLibrary().unit("wave7")[1] + "\n" + bridge
        require(key(source.encode()) == proof["certificate"], "proof source mismatch")
        tests = [check_case(name, j, y, item) for j,y,item in zip(jobs,t["outcomes"],cert,strict=True)]
        by_count = defaultdict(Counter)
        for job,y,out in zip(jobs,labels,t["outcomes"]):
            if y == out["label"]:
                n = len(next(job[k] for k in ("keep","routes","axes") if k in job))
                by_count[str(n)][y] += 1
        signal = sum(min(g["yes"],g["no"]) for g in by_count.values())
        noise = sum(a!=b for a,b in zip(labels,p["formal"]["reversed"],strict=True))
        costs = {m:charge(m,p,t,f_logs[name],t_logs[name],install) for m in ROUTES}
        best = min((m for m in ROUTES[1:] if costs[m]["wrong"] == 0), key=lambda m:costs[m]["shared_s"])
        base = costs[best]["shared_s"]
        arm = gate_arm(costs["formal"],base)
        c = Counter(labels)
        valid = (not any(x["checks_failed"] for x in tests) and costs["formal"]["wrong"] == 0
                 and c["defer"] <= 8 and min(c["yes"],c["no"]) > 0)
        pairs["rows"][name+"-v1"] = dict(candidate=arm, baseline=gate_arm(costs[best],base),
                                         signal=signal, noise=noise, valid=valid, uncertainty=0.10)
        scores["panels"][name] = dict(
            correct_by_count=dict(by_count), decisions=c, outcomes=Counter(y["label"] for y in t["outcomes"]),
            definite=32-c["defer"], wrong=costs["formal"]["wrong"], signal=signal, noise=noise,
            alternatives_equal={m:p[m]["labels"] == labels for m in ("direct","arithmetic")},
            best=best, ratio=arm["value"], costs=costs, checks=tests, valid=valid,
            proof_bytes=proof["source_bytes"], pair_comparisons=sum(i["pairs"] for i in cert))
    scores["reasons"] = score(load(PLAN), pairs)
    scores["decision"] = STOP if scores["reasons"] else REVIEW
    return scores, pairs


def publish(scores, pairs, writing):
    def check(path, payload):
        if writing:
            save(path, payload)
        require(load(path) == payload, f"receipt drift {path}")
    check(PAIRS, pairs)
    scores["files"] = {p:key((HERE/p).read_bytes()) for p in
                       ("draw.json", "forecasts.json", "forecast_host.json", "truth.json",
                        "target_host.json", "grading_host.json", "pairs.json")}
    check(SCORES, scores)
    check(RESULT, dict(evidence=str(PAIRS.relative_to(ROOT)), sha256=key(PAIRS.read_bytes()),
                       replay="python3 -B -m QCAT_HOLO.wave13_transfer.trial --verify",
                       limits="One cold four-panel draw, fixed instruments and hand-written adapters. "
                              "Live reruns require fresh managed disk Scratch. No population claim."))
