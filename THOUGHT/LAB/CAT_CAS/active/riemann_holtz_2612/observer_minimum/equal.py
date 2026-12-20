"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B equal.py --verify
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
PLAN = GATE / "006.plan.json"
RAW = HERE / "equal_boots.json"
PAIRS = HERE / "equal_pairs.json"
RESULT = GATE / "006.result.json"
SEEDS = range(8861,8867)
FLAGS = ["gcc","-m32","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


from collections import OrderedDict
BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "equal_costs.json"
NAMES=("rolling","central","tagged","packed","relative","interval")
RATES=(0,4096)


def oracle(seed):
    def draw():
        nonlocal state
        state ^= (state<<13)&0xffffffff
        state ^= state>>17
        state ^= (state<<5)&0xffffffff
        return state

    for m in (128,512):
        for size in (m//2,m):
            for sweep in (0,1):
                state=seed+17*m+31*sweep
                sig=2166136261
                reads=[0]*6
                grants=[0]*6
                fills=[0]*6
                for b in range(8):
                    xs=[draw()%(2*m) for _ in range(4*m)]
                    if b%2:
                        xs[m:2*m]=[(v+m)%(2*m) for v in xs[:m]]
                    h=[0]*(2*m)
                    for v in xs:
                        h[v]+=1
                    addresses=[list(range(m)) for _ in NAMES]
                    k=size//2
                    limit=15 if size<m else 255
                    addresses[1].extend(range(m,m+k//2-1))
                    addresses[1].extend(range(2*m-1,2*m-k//2-1,-1))
                    cache=[OrderedDict.fromkeys([0]),OrderedDict.fromkeys([0])]
                    visited=set()
                    value=initial=sum(h[:m])
                    p=0
                    sig=((sig^value)*16777619)%(2**32)
                    for _ in range(16*m):
                        d=((-1)**(b//2)) if sweep else (2*(draw()%2)-1)
                        edge=(p+min(d,0))%(2*m)
                        value+=h[(edge+m)%(2*m)]*d-h[edge]*d
                        p+=d
                        sig=((sig^value)*16777619)%(2**32)
                        pair=(edge,(edge+m)%(2*m))
                        addresses[0].extend(pair)
                        if not (-k//2 <= (p+m)%(2*m)-m < k//2):
                            addresses[1].extend(pair)
                        i=edge%m
                        if k//2<=i<m-k//2:
                            addresses[2].extend(pair)
                        elif i not in visited:
                            addresses[2].append(m+i)
                        if i not in visited:
                            if h[i]>=limit:
                                addresses[3].append(i)
                            addresses[3].append(m+i)
                        elif abs(h[i+m]-h[i])>limit//2:
                            addresses[3].extend([i,m+i])
                        visited.add(i)
                        for j,capacity in enumerate((size,k)):
                            current=cache[j]
                            if p not in current or (j==0 and abs(value-initial)>127):
                                addresses[4+j].extend(pair)
                            current[p]=None
                            current.move_to_end(p)
                            if len(current)>capacity:
                                current.popitem(last=False)
                    for i,trace in enumerate(addresses):
                        lru=OrderedDict()
                        for address in trace:
                            tag=address//16
                            if tag in lru:
                                lru.move_to_end(tag)
                            else:
                                fills[i]+=1
                                lru[tag]=None
                                if len(lru)>2:
                                    lru.popitem(last=False)
                        reads[i]+=len(trace)
                        grants[i]+=(len(trace)+15)//16
                for line in (0,1):
                    for rate in RATES:
                        yield m,size,sweep,line,rate,sig,reads,fills if line else grants


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("equal.c","equal_stack.S","serial.h","equal.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"equal.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",HERE/"equal_stack.S",obj,"-o",elf)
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
        assert all(16+stack[arm]+stack["get"]+stack["renew"]<=224 for arm in NAMES)
        sized={line.split()[-1]:int(line.split()[1],16) for line in command("nm","-S",obj).splitlines() if len(line.split())==4}
        assert (sized["kernel_stack"],sized["mem"],sized["link"])==(352,576,176)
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
        for line,(m,size,w,transport,rate,sig,reads,grants) in zip(lines,oracle(boot["seed"]),strict=True):
            fields=list(map(int,line.split()))
            assert len(fields)==46 and fields[:5]==[m,size,w,transport,rate]
            assert fields[-5:]==[sig,0,0,0,0]
            block=[]
            for i,name in enumerate(NAMES):
                high,low,wh,wl,n,g=fields[5+6*i:11+6*i]
                elapsed=(high<<32)+low
                wait=(wh<<32)+wl
                assert (n,g)==(reads[i],grants[i])
                assert elapsed>0 and elapsed>=g*16*rate and 0<=wait<=elapsed
                assert rate or not wait
                block.append((elapsed,wait,n,g))
            samples[f"{('pool','line')[transport]}-{m}-{size}-{('random','sweep')[w]}"][rate].append(block)
    rows,metrics={},{}
    costs=dict(dirty_bits=0,readonly_bytes=max(b["ro"] for b in data["boots"]))
    for key,cases in samples.items():
        m=int(key.split("-")[1])
        size=int(key.split("-")[2])
        costs=dict(costs,clean_bytes=size+368)
        metrics[key]={}
        for rate,boots in cases.items():
            assert len(boots)==6
            best=[min(b[4:],key=lambda a:a[0]) for b in boots]
            ratios=[a[0]/min(x[0] for x in b[:4]) for a,b in zip(best,boots)]
            med=median(ratios)
            margin=max(abs(x-med) for x in ratios)
            signal=min(a[1]/a[0] for a in best)
            stats={}
            for i,name in enumerate(NAMES):
                ts,wait,reads,grants=zip(*(b[i] for b in boots))
                stats[name]=dict(ticks=round(median(ts)/8,2),wait_pct=round(100*median(w/t for w,t in zip(wait,ts)),2),
                    reads=round(sum(reads)/48,3),granted_words=round(sum(grants)/3,3),
                    array_bytes=size if i else 0,
                    frame_bytes=max(b["stack"][name] for b in data["boots"]),
                    wins=sum(b[i][0]==min(a[0] for a in b) for b in boots),
                    ratio_to_direct=round(median(b[i][0]/min(x[0] for x in b[:4]) for b in boots),4))
            metrics[key][rate]=dict(arms=stats,ratio=med,margin=margin)
            print(key,rate,min(stats,key=lambda a:stats[a]["ticks"]),round(med,3),
                  "min_wait",round(signal,3),"margin",round(margin,3),flush=True)
            if rate==4096:
                rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=med,costs=costs),
                               uncertainty=margin,valid=True,signal=signal,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=["exact-interval","relative-interval"],rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B equal.py --verify")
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
                       replay="python3 -B "+str((HERE/"equal.py").relative_to(LAB))+" --verify",
                       limits="Six QEMU boots, matched stack and clean budgets under pooled and aligned bandwidth grants. Raw SHA256 "+sha(RAW)))
