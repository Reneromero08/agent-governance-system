"""Grade the frozen draw from raw decoded matrices and measured cold services."""
from statistics import mean, median
import numpy as np
from _tools.research_gate import score, REVIEW, STOP
from .circuits import (COUNT, TOL, PANELS, HERE, GATE, wire, read, require, digest, save,
                       questions, gate_hash)


def unpack(reply):
    x = (np.array(reply["real"])+1j*np.array(reply["imag"])).reshape(4,4)
    f = ((x[0,0]+x[3,3]+x[0,3]+x[3,0])/2).real
    require(abs(f-reply["f"])<1e-12 and -TOL<=f<=1+TOL,"Bell score drift")
    require(np.linalg.norm(x-x.conj().T)<TOL and np.linalg.eigvalsh(x)[0]>=-TOL,"invalid matrix")
    ref = x[::2,::2]+x[1::2,1::2]
    require(np.linalg.norm(ref-np.eye(2)/2)<TOL and reply["residual"]<TOL,"reference drift")
    return x


def check_service(result,measurements,truth,keys):
    err,wrong = 0.,0
    for group in ("base","controls"):
        rows = result[group]
        require(len(rows)==len(keys[group]),"missing observations")
        for log in measurements[group]:
            require(log["payload_hash"]==digest(wire(rows)) and log["result_bytes"]==len(wire(rows)),
                    "unbound measurements")
        for row,target,info in zip(rows,truth[group],keys[group],strict=True):
            require(all(row[k]==v for k,v in info.items()),"different interventions or circuits")
            a = row["answers"]
            require(len(a)==len(info["masks"]),"missing channel")
            require(row["choice"]==int(len(a)==2 and a[1]["f"]>a[0]["f"]),"invalid action")
            for y,z in zip(a,target["answers"],strict=True):
                err = max(err,float(np.linalg.norm(unpack(y)-unpack(z))), abs(y["f"]-z["f"]))
            if group=="base":
                x,y = target["answers"]
                wrong += int(abs(x["f"]-y["f"])>1e-5 and row["choice"]!=target["choice"])
    return err,wrong


def controls(result):
    diffs = []
    for i,row in enumerate(result["base"]):
        start = row["answers"][0]["f"]
        first,second = result["controls"][2*i:2*i+2]
        require(first["changed"]==1 and second["changed"]>=1, "invalid control")
        require(len({r["gates"] for r in (row,first,second)})==3,"control repeated original")
        diffs.append([abs(r["answers"][0]["f"]-start) for r in (first,second)])
    return mean(x for x,y in diffs),max(y for x,y in diffs)


def cpu(log):
    return log["user"]+log["system"]+log["driver_ns"]/1e9


def summarize(result,logs,truth,keys,oracle):
    measures = {"base":[logs["base"]] if oracle else logs["base"],"controls":[logs["controls"]]}
    base = measures["base"]
    require(len(base)==(1 if oracle else 3),"missing timing")
    err,wrong = check_service(result,measures,truth,keys)
    signal,noise = controls(result)
    cold = [m["elapsed_ns"]/1e9 for m in base]
    labels = result["base"]
    stats = [a["work"] for r in labels for a in r["answers"]]
    out = dict(error=err,wrong=wrong,signal=signal,noise=noise,median_s=median(cold),
               times=cold,median_cpu_s=median(cpu(m) for m in base),
               solve_s=median(m["solve_ns"]/1e9 for m in base),
               peak_mib=max(m["rss_kib"] for m in base+measures["controls"])/1024,
               control_s=logs["controls"]["elapsed_ns"]/1e9, control_cpu_s=cpu(logs["controls"]),
               largest_elements=max(s["largest_elements"] for s in stats),
               max_request=max(m["request"] for m in base),max_reply=max(m["response"] for m in base),
               gates_generated=sum(r["count"] for r in labels),gate_bytes=sum(r["bytes"] for r in labels))
    if "widths" in stats[0]:
        out["max_live_sites"] = max(w[1] for s in stats for w in s["widths"])
        out["gate_uses"] = sum(s["touched"] for s in stats)
        out["gate_read_bytes"] = sum(s["gate_bytes"] for s in stats)
    if oracle:
        all_stats = stats+[a["work"] for r in result["controls"] for a in r["answers"]]
        out["max_support_error"] = max(s["support_error"] for s in all_stats)
        out["max_wires"] = max(s["wires"] for s in all_stats)
        if "reduced" in stats[0]:
            out["max_cross_error"] = max(s["cross_error"] for s in stats)
            require(out["max_cross_error"]<=TOL,"reduced oracle drift")
        require(out["max_support_error"]<=TOL,"decoder leakage")
    return out


def arm(row,den):
    return dict(value=row["median_s"]/den,
                costs={"max cold seconds":max(row["times"]),"peak MiB":row["peak_mib"],
                       "max channel error":row["error"],"wrong choices":row["wrong"]})


def grade(seed,pred,cost,truth,bill):
    plan = GATE/"001.plan.json"
    pairs = dict(plan_sha256=digest(plan.read_bytes()),trials=[seed],rows={})
    summary = dict(panels={},numpy=np.__version__)
    for part in (truth,pred,cost,bill):
        require(set(part)==set(PANELS),"panel mismatch")
    for panel,(n,size) in PANELS.items():
        methods = ["marginal","vector"]+(["dense"] if n==16 else [])
        require(set(pred[panel])==set(cost[panel])==set(methods),"rival mismatch")
        keys = {}
        for phase,is_control in [("base",False),("controls",True)]:
            keys[phase] = [dict(gates=gate_hash(gates),index=i,masks=[list(m) for m in masks],
                                count=len(gates),bytes=sum(v.nbytes for v in gates.values()),changed=changed)
                           for i,gates,masks,changed in questions(seed,panel,is_control)]
        require(len({a["gates"] for a in keys["base"]})==COUNT,"duplicate circuit")
        for item in keys["base"]:
            a,b = item["masks"]
            require(len(set(a))==size and sorted((j+n//2)%n for j in a)==b,"pair mismatch")
        target = truth[panel]
        checker = summarize(target,bill[panel],target,keys,True)
        table = {m:summarize(pred[panel][m],cost[panel][m],target,keys,False) for m in methods}
        c = table["marginal"]
        rivals = [m for m in methods[1:] if table[m]["error"]<=TOL and not table[m]["wrong"]]
        require(rivals,"no correct comparator")
        best = min(rivals,key=lambda m:table[m]["median_s"])
        rival = table[best]
        fastest = min(min(table[m]["times"]) for m in rivals)
        den = rival["median_s"]
        ratio = c["median_s"]/den
        reserve = max(0.,max(c["times"])/fastest-ratio)
        fidelity = [[a["f"] for a in row["answers"]] for row in target["base"]]
        gaps = [abs(x-y) for x,y in fidelity]
        selected = [r[row["choice"]] for r,row in zip(fidelity,pred[panel]["marginal"]["base"],strict=True)]
        clear = sum(d>1e-5 for d in gaps)
        valid = (clear>=6 and c["error"]<=TOL and not c["wrong"] and checker["signal"]>=1e-5
                 and checker["noise"]<=TOL and len(rivals)==len(methods)-1)
        summary["panels"][panel] = dict(methods=table,decoder=checker,best=best,ratio=ratio,
                 uncertainty=reserve,fidelity=fidelity,clear=clear,above_95=sum(v>=0.95 for r in fidelity for v in r),
                 max_gap=max(gaps),wiring_mae_floor=mean(gaps)/2,valid=valid,
                 first_mean=mean(x for x,y in fidelity),second_mean=mean(y for x,y in fidelity),
                 selected_mean=mean(selected),random_mean=mean((x+y)/2 for x,y in fidelity))
        pairs["rows"][panel] = dict(candidate=arm(c,den),baseline=arm(rival,den),signal=c["signal"],
                                   noise=c["noise"],valid=valid,uncertainty=reserve)
    summary["reasons"] = score(read(plan),pairs)
    summary["decision"] = STOP if summary["reasons"] else REVIEW
    return summary,pairs


def publish(summary,pairs,create):
    def check(path,obj):
        if create:
            save(path,obj)
        require(read(path)==obj,f"receipt mismatch {path}")
    rows = HERE/"pairs.json"
    check(rows,pairs)
    summary["files"] = {p:digest((HERE/p).read_bytes()) for p in
                        ("draw.json","predictions.json","forecast_host.json","attempt.json",
                         "outcomes.json","decoder_host.json","grading_host.json","pairs.json")}
    check(HERE/"scores.json",summary)
    check(GATE/"001.result.json",dict(evidence="QCAT_HOLO/q57_recovery/pairs.json",
          sha256=digest(rows.read_bytes()), replay="python3 -B -m QCAT_HOLO.q57_recovery.trial verify",
          limits="One finite paired draw with known gates, named erasures and a fixed decoder. "
                 "The 64-site check operates on surviving exit wires. No hardware or optimality claim."))
