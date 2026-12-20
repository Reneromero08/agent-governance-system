"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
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
PLAN = GATE / "001.plan.json"
RAW = HERE / "boots.json"
PAIRS = HERE / "pairs.json"
RESULT = GATE / "001.result.json"
SEEDS = range(3701,3707)
FLAGS = ["gcc","-m32","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


from itertools import combinations_with_replacement
from math import comb

BOOT = HERE.parent / "observer_qemu"


def classes(m,n):
    # [z^n] (1+z)^(m-1)/(1-z)^(m+1)
    return sum(comb(m-1,j)*comb(n-j+m,m) for j in range(min(m-1,n)+1))


def exact():
    checked=0
    for m in range(1,6):
        for n in range(7):
            signatures={}
            for xs in combinations_with_replacement(range(2*m),n):
                trace=tuple(sum((x-p)%(2*m)<m for x in xs) for p in range(2*m))
                d=tuple(xs.count(i)-xs.count(i+m) for i in range(m))
                assert d==tuple(trace[i]-trace[i+1] for i in range(m))
                assert signatures.setdefault(d,trace)==trace
                assert d[1:]+(-d[0],)==tuple(trace[i+1]-trace[(i+2)%(2*m)] for i in range(m))
                checked+=1
            assert len(signatures)==classes(m,n)
    # Equal signatures for two opposite pairs, until only the first hand moves.
    assert [sum((x+p)%4<2 for x in (0,2)) for p in range(4)]==[1]*4
    assert [sum((x+p)%4<2 for x in (1,3)) for p in range(4)]==[1]*4
    assert sum(x<2 for x in (1,2))!=sum(x<2 for x in (2,3))
    print(checked,"small configurations verified")
    for m in (32,512):
        print(m,"minimum bits", (classes(m,4*m)-1).bit_length(),
              "histogram bits",(comb(6*m-1,4*m)-1).bit_length())


def signals(seed):
    def draw():
        nonlocal seed
        seed^=(seed<<13)&0xffffffff
        seed^=seed>>17
        seed^=(seed<<5)&0xffffffff
        return seed
    for m in (32,512):
        for t in (m//2,16*m):
            misses=0
            for panel in range(48):
                xs=[draw()%(2*m) for _ in range(4*m)]
                if panel%2:
                    xs[m:2*m]=[(x+m)%(2*m) for x in xs[:m]]
                h=[0]*(2*m)
                for x in xs:
                    h[x]+=1
                prefix=[0]
                for v in h+h:
                    prefix.append(prefix[-1]+v)
                p=0
                for _ in range(t):
                    p=(p+2*(draw()%2)-1)%(2*m)
                    misses+=prefix[p+m]-prefix[p]!=prefix[m]
            yield misses


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("clocks.c","serial.h","run.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"clocks.c","-o",obj)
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
        RAW.write_text(json.dumps(data,indent=2)+"\n")


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data["sources"].items())
    assert [b["seed"] for b in data["boots"]]==list(SEEDS)
    cases=json.loads(PLAN.read_text())["holdouts"]
    samples={key:[] for key in cases}
    for boot in data["boots"]:
        lines=boot["serial"].splitlines()
        assert lines.pop()=="PASS" and len(lines)==4
        for key,line,expected in zip(cases,lines,signals(boot["seed"]),strict=True):
            m,t,*fields=map(int,line.split())
            assert f"{m}-{t}"==key and len(fields)==12
            clock=[(fields[i]<<32)+fields[i+1] for i in range(0,8,2)]
            bad,signal,noise,changed=fields[-4:]
            assert min(clock)>0 and bad==noise==changed==0 and signal==expected>0
            samples[key].append((clock,signal))
    costs=dict(dirty_bits=0,readonly_bytes=max(b["ro"] for b in data["boots"]))
    rows={}
    for key,obs in samples.items():
        ratios=[c[3]/min(c[:3]) for c,_ in obs]
        val=median(ratios)
        err=max(abs(r-val) for r in ratios)
        rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=val,costs=costs),
                       uncertainty=err,valid=True,signal=min(s for _,s in obs),noise=0)
        print(key,"median ticks/job",*[round(median(col)/48,1) for col in zip(*(c for c,_ in obs))],
              "ratios",*[round(r,3) for r in ratios],"median",val,"margin",err)
    return dict(plan_sha256=sha(PLAN),trials=["antipodal-difference"],rows=rows)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"],["--exact"]):
        raise SystemExit("use python3 -B run.py --verify")
    exact()
    if sys.argv[1]=="--exact":
        print("Exact intervals passed")
        sys.exit()
    if sys.argv[1]=="--measure":
        measure()
    def record(path,obj):
        doc=json.dumps(obj,indent=2)+"\n"
        if sys.argv[1]=="--measure":
            with path.open("x") as stream:
                stream.write(doc)
        else:
            assert path.read_text()==doc
    record(PAIRS,score())
    record(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=sha(PAIRS),
                       replay="python3 -B "+str((HERE/"run.py").relative_to(LAB))+" --verify",
                       limits="Exact anonymous clocks, common movement only, six QEMU boots. Raw SHA256 "+sha(RAW)))
