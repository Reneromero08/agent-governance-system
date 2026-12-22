"""After sealing the three reports, compare them to transported local data.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum
"""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
import json,sys


def load(name,digest):
    payload = Path(name).read_bytes()
    if sha256(payload).hexdigest()!=digest:
        raise ValueError(name)
    return json.loads(payload)


def grade(data,ref):
    def dist(u,v):
        return max(u[0]-v[1],v[0]-u[1])
    def disk(x):
        return [F(i,data["scale"]) for i in x]
    lookup = {(r["norm"],r["branch"]):r for r in data["rows"] if "branch" in r}
    if set(lookup)!={(p,b) for p in (5,13) for b in (1,-1)}:
        raise ValueError("coverage")
    ans = {}
    for p in (5,13):
        truth = ref["local"]["rows"][int(p==13)]
        for kind in ("prime","square"):
            def target(positive):
                l,h = [F(i,ref["scale"]) for i in truth["plus" if positive else "minus"]]
                if kind=="prime":
                    return [l,h]
                if l*h<=0:
                    raise ValueError("sign")
                return sorted([l*l-1,h*h-1])
            ok,wrong,gaps,radii = [],[],[],[]
            for branch in (1,-1):
                for i in range(2):
                    row = lookup[p,branch]
                    x = disk(row[kind][i])
                    alt = disk(lookup[p,-branch][kind][i])
                    det = disk(row["determinant"][i])
                    pos = branch==1 if i==0 else branch==-1
                    t = target(pos)
                    if not (x[0]<=t[0]<=t[1]<=x[1] and 0<det[0]<=1<=det[1]
                            and x==disk(lookup[p,-branch][kind][1-i])):
                        raise ValueError("grade")
                    radii.append((x[1]-x[0])/2)
                    ok.append(radii[-1]<F(3,100))
                    wrong.append(dist(x,target(not pos))>0)
                    gaps.append(dist(x,alt))
            ans[str(p)+"_"+kind] = dict(within=sum(ok),wrong_excluded=sum(wrong),
                                           disjoint=sum(g>0 for g in gaps),
                                           min_gap=float(min(gaps)),max_radius=float(max(radii)))
    return ans


if __name__=="__main__":
    ref = load("../picard_transport/transport.json","081096dd9aa6d723618bb61db0678344e2db60e04b961d7d7dd8f64513f70ab4")
    v = {k:grade(load(k+".json",h),ref) for k,h in [
         ("prediction","fbd0d469aa67c792be966c151abc04ee6e9bfba34f7cb98b80287dd30b259f7d"),
         ("enclosure","7db775124baee021c4733f9c01984bfc08f5c50136a2cafc21a80aaf90519730"),
         ("joint","1e86a5bbd7631d479e353d96400f6d52702292c381b8ea7ae7a64ffedaf2583d")]}
    path = Path("grade.json")
    if sys.argv[1:]==["--check"]:
        if v!=json.loads(path.read_text()):
            raise ValueError("grade drift")
    elif not sys.argv[1:]:
        path.write_text(json.dumps(v,indent=1)+"\n")
    else:
        raise ValueError("arguments")
    for label,record in v.items():
        print(label,*(sum(t[key] for t in record.values())
                      for key in ("within","wrong_excluded","disjoint")))
