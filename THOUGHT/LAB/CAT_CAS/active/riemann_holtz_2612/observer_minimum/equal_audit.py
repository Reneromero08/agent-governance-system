"""Separate clock replay and report builder for the accepted bandwidth logs.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B equal_audit.py
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from statistics import median
import json

ROOT=Path(__file__).resolve().parent
TABLE=ROOT/"EQUAL_TABLES.md"
METHODS=("rolling","central","tagged","packed","relative","interval")


def audit():
    raw=(ROOT/"equal_boots.json").read_bytes()
    assert sha256(raw).hexdigest()=="5cb17573797c8abc399391ecd44afa7c079a7dd03d22e92a528c0d5a9c7041d1"
    stats=json.loads((ROOT/"equal_costs.json").read_text())
    obs={}
    total=0
    for expected,boot in enumerate(json.loads(raw)["boots"],8861):
        assert boot["seed"]==expected
        seed=expected
        def draw():
            nonlocal seed
            seed=(seed^(seed<<13))%2**32
            seed^=seed>>17
            seed=(seed^(seed<<5))%2**32
            return seed
        lines=iter(boot["serial"].splitlines())
        assert next(lines)=="OK"
        for m in (128,512):
            for size in (m//2,m):
                frames=boot["stack"]
                for method in METHODS:
                    assert 16+frames[method]+frames["get"]+frames["renew"]<=224
                for sweep in (0,1):
                    seed=expected+17*m+31*sweep
                    checksum=2166136261
                    for b in range(8):
                        counts=Counter()
                        for i in range(4*m):
                            x=draw()%(2*m)
                            if b%2 and i<m:
                                counts[x]+=1
                                counts[x^m]+=1
                            elif b%2==0 or i>=2*m:
                                counts[x]+=1
                        assert sum(counts.values())==4*m
                        prefix=[0]
                        for j in range(3*m):
                            prefix.append(prefix[-1]+counts[j%(2*m)])
                        p=0
                        for j in range(16*m+1):
                            if j:
                                d=(1 if b%4<2 else -1) if sweep else (-1,1)[draw()%2]
                                p=(p+d)%(2*m)
                            y=prefix[p+m]-prefix[p]
                            checksum=((checksum^y)*16777619)%2**32
                    for mode,port in enumerate(("pool","line")):
                        key=f"{port}-{m}-{size}-"+("sweep" if sweep else "random")
                        for r in (0,4096):
                            v=list(map(int,next(lines).split()))
                            assert v[:5]==[m,size,sweep,mode,r] and v[-5:]==[checksum,0,0,0,0]
                            rec=[]
                            for i in range(6):
                                hi,lo,wh,wl,n,g=v[5+i*6:11+i*6]
                                ticks,stall=hi*2**32+lo,wh*2**32+wl
                                assert ticks>=16*g*r and ticks>stall>=0
                                assert r or stall==0
                                rec.append((ticks,stall,n,g))
                            obs.setdefault((key,r),[]).append(rec)
                            total+=8*6*(16*m+1)
        assert list(lines)==["PASS"]
    doc=["# Measured cost of bandwidth by transport and walk","",
         "FRAME: calibration","CARRIER: software_orbit","REPRO: python3 -B equal_audit.py",
         "Research-Gate: diagnostic all methods and rates for stopped comparison 006","",
         "[Interpretation and protocol](EQUAL.md). Each heading gives transport, half-width, array budget and motion. Rate is ticks per 16-bit word. Times are median guest ticks per complete stream. Wait is the median fraction inside enforced stalls. Reads and granted words are job means. Ratio divides the method time by the fastest direct time within each boot, then takes the median. Wins count fastest boots out of six. Array and kernel frame sizes exclude the shared port and harness.",""]
    wins=Counter()
    for (key,r),blocks in obs.items():
        assert len(blocks)==6
        if r==0:
            doc.extend([f"## {key}","","| Rate | Method | Ticks | Wait | Reads | Granted words | Ratio | Wins | Array B | Frame B |",
                        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        row=stats[key][str(r)]
        ratios=[min(b[4][0],b[5][0])/min(a[0] for a in b[:4]) for b in blocks]
        assert row["ratio"]==median(ratios)
        assert row["margin"]==max(abs(v-row["ratio"]) for v in ratios)
        if r==4096:
            result=json.loads((ROOT/"equal_pairs.json").read_text())["rows"][key]
            assert result["candidate"]["value"]==median(ratios)
            assert result["uncertainty"]==row["margin"]
            for arm in ("baseline","candidate"):
                assert result[arm]["costs"]["clean_bytes"]==368+int(key.split("-")[2])
            assert result["signal"]==min(min(b[4:],key=lambda x:x[0])[1]/min(b[4][0],b[5][0]) for b in blocks)
        for i,name in enumerate(METHODS):
            a=row["arms"][name]
            t,w,n,g=zip(*(b[i] for b in blocks))
            assert a["ticks"]==round(median(t)/8,2)
            assert a["reads"]==round(sum(n)/48,3)
            assert a["granted_words"]==round(16*sum(g)/48,3)
            assert a["wait_pct"]==round(100*median(y/x for y,x in zip(w,t)),2)
            assert a["ratio_to_direct"]==round(median(b[i][0]/min(x[0] for x in b[:4]) for b in blocks),4)
            assert a["wins"]==sum(b[i][0]==min(q[0] for q in b) for b in blocks)
            if r==4096:
                wins[name]+=a["wins"]
            doc.append(f'| {r} | {name} | {a["ticks"]:,.0f} | {a["wait_pct"]:.2f}% | {a["reads"]:,.1f} | {a["granted_words"]:,.1f} | {a["ratio_to_direct"]:.4f} | {a["wins"]} | {a["array_bytes"]} | {a["frame_bytes"]} |')
        if r==4096:
            doc.append("")
    print(total,"timed answers",total//2,"control answers",dict(wins))
    return "\n".join(doc)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    assert TABLE.read_text()==audit()
