"""Post-trial area identity on the physical real form.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from decode300 import json,Path,save,pin,unpack,np,check,load
from verify300 import pairs,reference


def heron(costs):
    # Each cost is a squared length.
    return float((sum(costs)**2-2*np.dot(costs,costs))/16)


def run():
    f=json.loads(Path("forecast300.json").read_bytes())["rows"]
    g=load("even300.json")["rows"]
    rows=[]
    for i,j in pairs([x["r"] for x in f],[x["r"] for x in g]):
        targets=reference(g[j])
        if targets is None:
            continue
        for frame in f[i]["frames"]:
            H,P=map(unpack,[frame["H"],frame["P"]])
            check(max(abs(H.imag).max(),abs(P.imag).max())<1e-10,"real physical frame")
            lam=frame["lam"]
            expected=float(4*np.prod(P.real.diagonal())*(frame["gap"]-lam)*(1-lam))
            even=[]
            for K in targets:
                costs=[]
                for n in range(3):
                    sign=np.ones(3)
                    sign[n]=-1
                    costs.append(float(np.trace(H@(np.outer(sign,sign)*K-K)).real))
                even.append(heron(costs))
            rows.append(dict(r=f[i]["r"],area2=expected,heron=heron(frame["flip"]),even=even))
    errors=[max(abs(x["area2"]-x["heron"]) for x in rows),
            max(abs(x["area2"]-v) for x in rows for v in x["even"])]
    print(len(rows),errors)
    save("area300.json",dict(rows=rows,errors=errors,inputs={p:pin(p) for p in
        ["area300.py","decode300.py","verify300.py","even300.json","forecast300.json"]}))


if __name__=="__main__":
    run()
