"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bandwidth.py --verify
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
GATE = LAB / "_research/gates/observer-minimum"
LAUNCH = HERE.parents[1] / "c_wall_2_multitape/catalytic_2026/geometry_causal/run.py"
PLAN = GATE / "005.plan.json"
RAW = HERE / "burst_boots.json"
PAIRS = HERE / "bandwidth_pairs.json"
RESULT = GATE / "005.result.json"
SEEDS = range(7811,7817)
FLAGS = ["gcc","-m32","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


from collections import OrderedDict
BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "bandwidth_costs.json"
NAMES = ("rolling","prepared","stream","central","lazy","interval")
RATES = (0,256,1024,4096)


def oracle(seed):
    def draw():
        nonlocal seed
        seed^=(seed<<13)&0xffffffff
        seed^=seed>>17
        seed^=(seed<<5)&0xffffffff
        return seed
    for m in (128,512):
        for sweep in range(2):
            sig=2166136261
            reads=[0]*6
            grants=[0]*6
            fills=[0]*6
            for b in range(8):
                bins=[draw()%(2*m) for _ in range(4*m)]
                if b%2:
                    bins[m:2*m]=[(v+m)%(2*m) for v in bins[:m]]
                h=[0]*(2*m)
                for v in bins:
                    h[v]+=1
                addresses=[list(range(m)) for _ in NAMES]
                for j in range(m-1):
                    addresses[1].extend((j,m+j))
                    addresses[2].append(m+j)
                p=0
                value=sum(h[:m])
                sig=((sig^value)*16777619)%(2**32)
                k=m//2
                addresses[3].extend(range(m,m+k//2-1))
                addresses[3].extend(range(2*m-1,2*m-k//2-1,-1))
                cache=OrderedDict.fromkeys([0])
                visited={0}
                misses=outside=0
                for _ in range(16*m):
                    d=((-1)**(b//2)) if sweep else (2*(draw()%2)-1)
                    edge=(p+min(d,0))%(2*m)
                    value+=h[(edge+m)%(2*m)]*d-h[edge]*d
                    p+=d
                    sig=((sig^value)*16777619)%(2**32)
                    pair=(edge,(edge+m)%(2*m))
                    addresses[0].extend(pair)
                    if p%m not in visited:
                        addresses[4].append(m+edge%m)
                    visited.add(p%m)
                    if p not in cache:
                        addresses[5].extend(pair)
                        misses+=1
                        if len(cache)==k:
                            cache.popitem(last=False)
                        cache[p]=None
                    else:
                        cache.move_to_end(p)
                    if not (-k//2 <= (p+m)%(2*m)-m < k//2):
                        addresses[3].extend(pair)
                        outside+=1
                panel=[33*m,3*m-2,2*m-1,m+k-1+2*outside,m+len(visited)-1,m+2*misses]
                for i,n in enumerate(panel):
                    assert len(addresses[i])==n
                    lru=OrderedDict()
                    for address in addresses[i]:
                        tag=address//16
                        if tag in lru:
                            lru.move_to_end(tag)
                        else:
                            fills[i]+=1
                            lru[tag]=None
                            if len(lru)>2:
                                lru.popitem(last=False)
                    reads[i]+=n
                    grants[i]+=(n+15)//16
            for line in (0,1):
                for rate in RATES:
                    yield m,sweep,line,rate,sig,reads,fills if line else grants


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("bandwidth.c","serial.h","bandwidth.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"bandwidth.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",obj,"-o",elf)
        loads = [r.split() for r in command("readelf","-lW",elf).splitlines()
                 if r.strip().startswith("LOAD")]
        assert len(loads)==2 and loads[0][6:8]==["R","E"] and loads[1][6]=="RW"
        assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
        ro = (int(loads[0][5],16)+4095)//4096*4096
        assert ro<=61568
        stack = {}
        for row in obj.with_suffix(".su").read_text().splitlines():
            fn,n,kind = row.split("\t")
            assert kind in ("static","dynamic,bounded")
            stack[fn.split(":")[-1]]=int(n)
        assert sum(stack.values())<16384
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data["sources"].items())
    assert [b["seed"] for b in data["boots"]]==list(SEEDS)
    keys=json.loads(PLAN.read_text())["holdouts"]
    samples={key:{rate:[] for rate in RATES} for key in keys}
    for boot in data["boots"]:
        lines=boot["serial"].splitlines()
        assert lines.pop()=="PASS" and lines.pop(0)=="OK" and len(lines)==32
        assert boot["ro"]<=61568 and sum(boot["stack"].values())<16384
        for line,(m,w,transport,rate,sig,reads,grants) in zip(lines,oracle(boot["seed"]),strict=True):
            fields=list(map(int,line.split()))
            assert len(fields)==45 and fields[:4]==[m,w,transport,rate]
            assert fields[-5:]==[sig,0,0,0,0]
            block=[]
            for i,name in enumerate(NAMES):
                high,low,wh,wl,n,g=fields[4+6*i:10+6*i]
                elapsed=(high<<32)+low
                wait=(wh<<32)+wl
                assert (n,g)==(reads[i],grants[i])
                assert elapsed>0 and elapsed>=g*16*rate and 0<=wait<=elapsed
                assert rate or not wait
                block.append((elapsed,wait,n,g))
            samples[f"{('pool','line')[transport]}-{m}-{('random','sweep')[w]}"][rate].append(block)
    rows,metrics={},{}
    costs=dict(dirty_bits=0,readonly_bytes=max(b["ro"] for b in data["boots"]))
    for key,cases in samples.items():
        m=int(key.split("-")[1])
        metrics[key]={}
        for rate,boots in cases.items():
            assert len(boots)==6
            ratios=[b[-1][0]/min(a[0] for a in b[:-1]) for b in boots]
            med=median(ratios)
            margin=max(abs(x-med) for x in ratios)
            signal=min(b[-1][1]/b[-1][0] for b in boots)
            stats={}
            for i,name in enumerate(NAMES):
                ts,wait,reads,grants=zip(*(b[i] for b in boots))
                stats[name]=dict(ticks=round(median(ts)/8,2),wait_pct=round(100*median(w/t for w,t in zip(wait,ts)),2),
                    reads=round(sum(reads)/48,3),granted_words=round(sum(grants)/3,3),
                    array_bytes=[0,4*m,4*m,m,6*m,m][i],
                    frame_bytes=max(b["stack"][name] for b in data["boots"]),
                    wins=sum(b[i][0]==min(a[0] for a in b) for b in boots),
                    interval_ratio=round(median(b[-1][0]/b[i][0] for b in boots),4))
            metrics[key][rate]=dict(arms=stats,ratio=med,margin=margin)
            print(key,rate,min(stats,key=lambda a:stats[a]["ticks"]),round(med,3),
                  "wait",stats["interval"]["wait_pct"],"vs rolling",stats["rolling"]["interval_ratio"],flush=True)
            if rate==4096:
                rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=med,costs=costs),
                               uncertainty=margin,valid=True,signal=signal,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=["two-transport-interval"],rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B bandwidth.py --verify")
    if sys.argv[1]=="--measure":
        measure()
    def record(path,obj):
        doc=json.dumps(obj,indent=2)+"\n"
        if sys.argv[1]=="--measure":
            with path.open("x") as stream:
                stream.write(doc)
        else:
            assert path.read_text()==doc
    pairs,summary=score()
    record(PAIRS,pairs)
    record(SUMMARY,summary)
    record(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                       replay="python3 -B "+str((HERE/"bandwidth.py").relative_to(LAB))+" --verify",
                       limits="Six QEMU boots, pooled and aligned bandwidth grants. Raw SHA256 "+sha(RAW)))
