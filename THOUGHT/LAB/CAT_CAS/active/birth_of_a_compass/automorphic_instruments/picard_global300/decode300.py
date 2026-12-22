"""Translate anonymous local predictions only after the learner has finished.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,pin,save

FILES=["packet300.json","audit300.json","pred300.json","even300.json"]


def load(name):
    data=json.loads(Path(name).read_bytes())
    json.dumps(data,allow_nan=False)
    if name=="packet300.json":
        return data
    allowed={"packet300.json"} if name=="pred300.json" else set()
    check(all(pin(Path("..")/p)==h for p,h in data["inputs"].items()),"input provenance")
    check({p.split("/")[-1] for p in data["inputs"] if p.endswith(".json")}==allowed,"input separation")
    check(set(data["denied"])==set(FILES+["waves299.json"])-allowed,"negative read test")
    return data


def unpack(x):
    return np.array(x[0])+1j*np.array(x[1])


def pack(x):
    return [x.real.tolist(),x.imag.tolist()]


def smallest(v):
    x=np.sort(v)
    return int(np.argmin(v)) if x[1]-x[0]>1e-10 else -1


def decode():
    packets,a,p=map(load,FILES[:3])
    check(pin(FILES[0])==a["packet_digest"],"packet")
    seq=p["predictions"]
    seen=[]
    results=[]
    for row in a["rows"]:
        frames=[]
        for fit in row["fits"]:
            for key in fit["keys"]:
                j=key["index"]
                seen.append(j)
                U,V=unpack(key["U"]),unpack(key["V"])
                x=seq[j]
                H,P=unpack(x["H"]),unpack(x["P"])
                check(np.linalg.norm(U.conj().T@U-np.eye(3))<1e-12,"basis")
                def loss(M):
                    expected=(V.conj()*(M@V)).sum(axis=0)
                    return float(max(abs(expected-key["hold"]))/max(packets[j]))
                errors=[loss(M) for M in (H,np.diag(np.diag(H)),H.real)]
                H=U@H@U.conj().T/x["spectrum"][-1]
                P=U@P@U.conj().T
                lam=x["spectrum"][0]/x["spectrum"][-1]
                curvature=np.diag(H).real-lam
                share=np.diag(P).real
                cost=4*share*curvature
                frames.append(dict(P=pack(P),H=pack(H),model=x["model"],kind=key["kind"],
                    unique=x["unique"],errors=errors,flip=cost.tolist(),
                    forecast=[smallest(u) for u in (cost,share,curvature)],
                    gap=x["spectrum"][1]/x["spectrum"][-1],lam=lam))
        spread=max(float(np.linalg.norm(unpack(x["P"])-unpack(y["P"])))
            for k in (0,3) for x in frames[k:k+3] for y in frames[k:k+3])
        results.append(dict(r=row["r"],spread=spread,frames=frames))
    check(sorted(seen)==list(range(len(seq)))==list(range(len(packets))),"permutation")
    return dict(inputs={p:pin(p) for p in FILES[:3]+["LAW300.md","decode300.py"]},rows=results)


if __name__=="__main__":
    out=decode()
    save("forecast300.json",out)
    print(len(out["rows"]),"forecasts")
