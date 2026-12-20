"""Rebuild all stream signatures from circular prefixes and price workspace.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B readonly_audit.py
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
FRONTIER=HERE/"READONLY_TABLES.md"


def audit():
    data=(HERE/"readonly_boots.json").read_bytes()
    assert sha256(data).hexdigest()=="1137420ac059012f1060c17c90b80840196dd1ce5e83e83ce3873f7d6c7e3e25"
    logs=json.loads(data)["boots"]
    stats=json.loads((HERE/"readonly_costs.json").read_text())
    scores=json.loads((HERE/"readonly_pairs.json").read_text())["rows"]
    samples={k:[] for k in stats}
    wins=Counter()
    checks=0
    for boot in logs:
        state=boot["seed"]
        def draw():
            nonlocal state
            state=(state^(state<<13))%2**32
            state^=state>>17
            state=(state^(state<<5))%2**32
            return state
        lines=iter(boot["serial"].splitlines())
        for m in (32,512):
            for t in (m//2,m*16):
                for sweep in (False,True):
                    sig=2166136261
                    frozen=0
                    for b in range(12):
                        xs=[draw()%(2*m) for _ in range(4*m)]
                        if b&1:
                            xs[m:2*m]=[x^m for x in xs[:m]]
                        counts=Counter(xs)
                        prefix=[0]
                        for i in range(3*m):
                            prefix.append(prefix[-1]+counts[i%(2*m)])
                        p=0
                        for j in range(t+1):
                            if j:
                                p=(p+(((-1)**b) if sweep else (-1,1)[draw()%2]))%(2*m)
                            answer=prefix[p+m]-prefix[p]
                            frozen+=answer!=prefix[m]
                            sig=((sig^answer)*16777619)&0xffffffff
                    for kind,fmt in enumerate(("hist","list")):
                        line=list(map(int,next(lines).split()))
                        assert line[:4]==[m,t,int(sweep),kind] and line[-5:]==[sig,frozen,0,0,0]
                        name=f"{fmt}-{m}-{t}-"+("sweep" if sweep else "random")
                        times=[a*2**32+b for a,b in zip(line[4:25:3],line[5:25:3])]
                        samples[name].append(times)
                        wins[list(stats[name])[times.index(min(times))]]+=1
                        checks+=12*(t+1)
        assert list(lines)==["PASS"]
    doc=["# Read-only tradeoff by stream", "", "FRAME: calibration", "CARRIER: software_orbit",
         "REPRO: python3 -B readonly_audit.py",
         "Research-Gate: diagnostic full table for stopped trial 003", "",
         "[Interpretation and method names](READONLY.md). Each row reports median guest ticks per job, mean logical 16-bit source reads per job and maximum measured stack frame. Array bytes count slots used by that arm. Wins count boots out of six. The last column marks methods undominated on ticks, reads and array plus frame bytes together. It describes these measurements only.", ""]
    for name,arms in stats.items():
        ts=samples[name]
        assert len(ts)==6
        ratios=[v[-1]/min(v[:-1]) for v in ts]
        val=median(ratios)
        assert val==scores[name]["candidate"]["value"]
        assert max(max(ratios)-val,val-min(ratios))==scores[name]["uncertainty"]
        doc.extend(["## "+name,"","| Method | Ticks | Reads | Array B | Frame B | Wins | Frontier |",
                    "|:---|---:|---:|---:|---:|---:|:---:|"])
        def cost(a):
            return a["ticks"],a["source_reads"],a["array_bytes"]+a["frame_bytes"]
        for i,(key,a) in enumerate(arms.items()):
            assert a["ticks"]==round(median(v[i] for v in ts)/12,2)
            assert a["wins"]==sum(v[i]==min(v) for v in ts)
            dominated=any(cost(q)!=cost(a) and all(x<=y for x,y in zip(cost(q),cost(a)))
                          for q in arms.values())
            doc.append(f'| {key} | {a["ticks"]:,.2f} | {a["source_reads"]:,.2f} | {a["array_bytes"]} | {a["frame_bytes"]} | {a["wins"]} | {" " if dominated else "yes"} |')
        doc.append("")
    print(checks,dict(wins))
    return "\n".join(doc)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    assert FRONTIER.read_text()==audit()
