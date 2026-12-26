"""Single draw. Publish the programs, then predictions, then independent checks."""
import argparse
import json
import os
import resource
import secrets
import subprocess
import sys
import time

from .circuits import HERE, ROOT, GATE, PANELS, digest, read, require, save, wire

DRAW = HERE/"draw.json"
FORECAST = HERE/"predictions.json"
COST = HERE/"forecast_host.json"
OUT = HERE/"outcomes.json"
ORACLE = HERE/"decoder_host.json"
ATTEMPT = HERE/"attempt.json"


def committed(paths):
    for p in paths:
        ref = "HEAD:THOUGHT/LAB/"+str(p.relative_to(ROOT))
        require(subprocess.check_output(["git","show",ref],cwd=ROOT)==p.read_bytes(),
                f"commit first: {p}")


def seals(check=False):
    files = [HERE/name for name in ("GOAL.md","PLAN.md","circuits.py","worker.py","trial.py",
                                      "forecast.py","decoder.py","audit.py","test_q57.py")]
    files += [GATE/"001.plan.json"]
    if check:
        committed(files)
    return {str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in files}


def call(seed,panel,mode,control):
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    start, driver = time.perf_counter_ns(), time.process_time_ns()
    packet = wire(dict(seed=seed,panel=panel,mode=mode,control=control))
    r = subprocess.run([sys.executable,"-B","-W","error","-m","QCAT_HOLO.q57_recovery.worker"],
                       input=packet,cwd=ROOT,capture_output=True,env=env,timeout=90)
    require(r.returncode==0,r.stderr.decode(errors="replace")[-1500:])
    meta,payload = r.stdout.split(b"\n",1)
    data,log = json.loads(payload),json.loads(meta)
    log.update(elapsed_ns=time.perf_counter_ns()-start,driver_ns=time.process_time_ns()-driver,
               request=len(packet),response=len(r.stdout),payload_hash=digest(payload))
    require(log["result_bytes"]==len(payload),"truncated output")
    require(log["rss_kib"]<=1536*1024 and log["elapsed_ns"]<=90e9,"process limit")
    return data,log


def forecasts(seed,replay=False):
    rows,bill = {},{}
    for panel,(n,_) in PANELS.items():
        modes = ["marginal","vector"] + (["dense"] if n==16 else [])
        results = {m:{} for m in modes}
        logs = {m:{"base":[]} for m in modes}
        for rep in range(1 if replay else 3):
            index = rep % len(modes)
            for m in modes[index:]+modes[:index]:
                values,host = call(seed,panel,m,False)
                if rep:
                    require(values==results[m]["base"],"nonrepeatable forecast")
                results[m]["base"] = values
                logs[m]["base"].append(host)
        for m in modes:
            results[m]["controls"],logs[m]["controls"] = call(seed,panel,m,True)
        rows[panel],bill[panel] = results,logs
        print(panel,"forecast complete",flush=True)
    return rows,bill


def targets(seed):
    labels,bill = {},{}
    for panel in PANELS:
        rows,logs = {},{}
        for phase in ("base","controls"):
            rows[phase],logs[phase] = call(seed,panel,"oracle",phase=="controls")
        labels[panel],bill[panel] = rows,logs
        print(panel,"decoder complete",flush=True)
    return labels,bill


def run(mode):
    t = time.perf_counter_ns()
    if mode=="forecast":
        require(not any(f.exists() for f in (DRAW,FORECAST,COST,OUT,ORACLE,ATTEMPT)), "no redraw")
        code = seals(check=True)
        seed = secrets.token_hex(32)
        save(DRAW,dict(seed=seed,python=sys.version,files=code))
        pred,logs = forecasts(seed)
        save(FORECAST,pred,True)
        save(COST,dict(panels=logs,elapsed_ns=time.perf_counter_ns()-t))
        return
    committed((DRAW,FORECAST,COST))
    draw = read(DRAW)
    require(seals()==draw["files"],"source drift")
    seed = draw["seed"]
    if mode=="replay":
        p,_ = forecasts(seed,True)
        require(p==read(FORECAST),"forecast mismatch")
    if mode in ("open","replay"):
        if mode=="open":
            require(not any(f.exists() for f in (OUT,ORACLE,ATTEMPT)),"one opening only")
            save(ATTEMPT,dict(predictions=digest(FORECAST.read_bytes()),seed=seed))
        data,logs = targets(seed)
        if mode=="replay":
            require(data==read(OUT),"independent decoder drift")
        else:
            save(OUT,data,True)
            save(ORACLE,dict(panels=logs,elapsed_ns=time.perf_counter_ns()-t))
    else:
        require(mode=="verify","invalid mode")
    require(read(ATTEMPT)==dict(predictions=digest(FORECAST.read_bytes()),seed=seed),"opening mismatch")
    grade_start,cpu = time.perf_counter_ns(),time.process_time_ns()
    from .audit import grade,publish
    summary,rows = grade(seed,read(FORECAST),read(COST)["panels"],read(OUT),read(ORACLE)["panels"])
    if mode=="open":
        save(HERE/"grading_host.json",dict(elapsed_ns=time.perf_counter_ns()-grade_start,
             cpu_ns=time.process_time_ns()-cpu,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    publish(summary,rows,mode=="open")
    print(summary["decision"],summary["reasons"])
    for name,row in summary["panels"].items():
        print(name,row["best"],"ratio",round(row["ratio"],3),
              "clear",row["clear"],"errors",row["methods"]["marginal"]["error"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("forecast","open","verify","replay"))
    run(cli.parse_args().mode)
