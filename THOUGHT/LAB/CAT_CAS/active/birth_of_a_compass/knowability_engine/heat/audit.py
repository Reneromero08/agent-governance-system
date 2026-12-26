"""Independent rank, exact residual and forecast grading after blind reading.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from flint import fmpz_mat
from kernel import (Q, HERE, json, SHORT, forms, check, pair, count, receipt,
                    combine, uncorrected, DELTA, GAP)
from source import direct


def field_test(t,cal):
    fs = forms(t)
    short = fmpz_mat([[count(fs[0],n)-count(f,n) for f in fs[1:]]
                      for n in range(1,SHORT+1)])
    rank = short.rank()
    origin = combine(direct(fs[0]).items())
    cols = [pair(origin,combine(direct(f).items())) for f in fs[1:]]
    check(all(short[i,j]==c[i+2] for j,c in enumerate(cols) for i in range(SHORT)),
          "prefix independent counts")
    rho = [uncorrected(t,c) for c in cols]
    check(max(map(abs,rho))<=DELTA,"infinite bound")
    record = dict(rank=rank,dimension=len(cols),residuals=list(map(str,rho)))
    if cal:
        ids = cal["addresses"]
        det = fmpz_mat([[short[i-1,j] for i in ids] for j in range(len(cols))]).det()
        check(rank==len(cols) and det!=0,"minor")
        for y,c in zip(rho,cols):
            check(y==sum(Q(z)*c[i+1] for i,z in zip(ids,cal["correction"])),"repair")
        record.update(determinant=int(det),zero_count=len(cols))
    else:
        nullity = len(cols)-rank
        if nullity:
            kernel,k = short.nullspace()
            check(k==nullity,"nullity")
            tests = []
            for i in range(k):
                v = [int(kernel[j,i]) for j in range(len(cols))]
                check(all(sum(a*c[n+1] for a,c in zip(v,cols))==0
                          for n in range(1,SHORT+1)),"short nullspace")
                lost = sum(a*y for a,y in zip(v,rho))
                tests.append(dict(direction=v,score_difference=str(lost),
                                  changes_score=lost!=0,
                                  forms=[f for a,f in zip(v,fs[1:]) if a]))
            record.update(obstructions=tests)
    return record


def grade():
    observations = {item["key"]:tuple(map(Q,item["observed"]))
                    for item in json.loads((HERE/"observed.json").read_text())}
    key = json.loads((HERE/"key.json").read_text())
    results = json.loads((HERE/"decisions.json").read_text())
    tests = results["tests"]
    out = []
    for panel in key:
        names = panel["truth"]
        t = panel["fields"][1]["d"]
        cal = next((r for r in results["calibrations"] if r and r["target"]==t),None)
        audit = field_test(t,cal)
        truth = {k:observations[s] for k,s in names.items()}
        check(len({v[0] for v in truth.values()})==1,"matched first instrument")
        check(all(tests[k]["candidates"]==[t] for k in names.values()),"nomination")
        raw = {kind:uncorrected(t,v) for kind,v in truth.items()}
        check(abs(raw["one"])<=DELTA and raw["two"]>=GAP-DELTA,"raw contrast")
        assess = {kind:dict(heat=float(score),exact_zero=score==0,
                            exceeds_bound=score>DELTA,verdict=tests[names[kind]]["verdict"])
                  for kind,score in raw.items()}
        if cal:
            s = {kind:Q(tests[i]["score"]) for kind,i in names.items()}
            check(s["one"]==0 and s["two"]>=Q(cal["margin"]) and
                  s["tiny"]==s["two"]/2**384,"linearity")
            check(assess["one"]["verdict"]=="one" and
                  all(assess[k]["verdict"]=="outside" for k in ("two","tiny")),"truth")
        else:
            check(all(v["verdict"]=="abstain" for v in assess.values()),"stop")
        out.append(dict(target=t,checks=audit,assessment=assess))
        print(t, audit["rank"], "of",audit["dimension"],"raw",assess,flush=True)
        for entry in audit.get("obstructions",[]):
            print(entry["forms"],float(Q(entry["score_difference"])))
    receipt("audit.json",out)


if __name__=="__main__":
    grade()
