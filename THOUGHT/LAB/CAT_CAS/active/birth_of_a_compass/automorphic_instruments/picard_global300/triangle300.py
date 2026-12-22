"""A consequence of the predicted intensities. Check with even evidence separately.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from decode300 import np,json,Path,save,pin,load,unpack,check
from verify300 import pairs,reference


def slack(cost):
    if min(cost)<0:
        raise ValueError("negative side cost")
    lengths=np.sqrt(cost)
    return float(sum(lengths)-2*max(lengths))


def run():
    f=json.loads(Path("forecast300.json").read_bytes())["rows"]
    g=load("even300.json")["rows"]
    rows=[]
    for i,j in pairs([r["r"] for r in f],[r["r"] for r in g]):
        y=reference(g[j])
        if y is None or g[j]["direct"]>=1e-6:
            continue
        predicted=[]
        actual=[]
        for frame in f[i]["frames"]:
            H=unpack(frame["H"])
            predicted.append(frame["flip"])
            for K in y:
                # These increases use only the even partner for orientation.
                costs=[]
                for n in range(3):
                    sign=np.ones(3)
                    sign[n]=-1
                    costs.append(float(np.trace(H@(np.outer(sign,sign)*K-K)).real))
                actual.append(costs)
        a=np.array(actual)
        rows.append(dict(r=f[i]["r"],pred=predicted[0],first=actual[0],
            low=a.min(axis=0).tolist(),high=a.max(axis=0).tolist(),
            forecastSlack=min(map(slack,predicted)),evenSlack=min(map(slack,actual)),
            weakest=int(np.argmin(actual[0])),simple=f[i]["frames"][0]["forecast"][1:]))
    print("triangle",len(rows),min(r["forecastSlack"] for r in rows),
          min(r["evenSlack"] for r in rows))
    save("triangle300.json",dict(rows=rows,inputs={p:pin(p) for p in
        ["triangle300.py","forecast300.json","even300.json","verify300.py","decode300.py"]}))


if __name__=="__main__":
    run()
