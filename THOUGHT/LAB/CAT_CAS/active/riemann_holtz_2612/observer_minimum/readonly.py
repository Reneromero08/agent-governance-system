"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B readonly.py --verify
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
PLAN = GATE / "003.plan.json"
RAW = HERE / "readonly_boots.json"
PAIRS = HERE / "readonly_pairs.json"
RESULT = GATE / "003.result.json"
SEEDS = range(5141,5147)
FLAGS = ["gcc","-m32","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


from collections import OrderedDict
BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "readonly_costs.json"
NAMES = {"hist":["hscan","hroll","hfull","hhalf","last_edge","h8","hwide"],
         "list":["lscan","lroll","lfull","lhalf","ldiff","l8","lwide"]}


def oracle(seed):
    """Independent rolling counts, LRU keys and direct edge reuse."""
    def draw():
        nonlocal seed
        seed ^= (seed<<13)&0xffffffff
        seed ^= seed>>17
        seed ^= (seed<<5)&0xffffffff
        return seed

    for m in (32,512):
        for t in (m//2,16*m):
            for walk in ("random","sweep"):
                digest,signal = 2166136261,0
                misses = [0,0,0]
                for b in range(12):
                    xs = [draw()%(2*m) for _ in range(4*m)]
                    if b%2:
                        xs[m:2*m]=[(x+m)%(2*m) for x in xs[:m]]
                    h = [0]*(2*m)
                    for x in xs:
                        h[x]+=1
                    pos, previous = 0,None
                    value = initial = sum(h[:m])
                    digest = ((digest^value)*16777619)%2**32
                    caches = {k:OrderedDict.fromkeys([0]) for k in (8,m//2)}
                    for _ in range(t):
                        d = (1-2*(b%2)) if walk=="sweep" else 2*(draw()%2)-1
                        edge = min(pos,pos+d)%(2*m)
                        misses[0] += edge!=previous
                        previous = edge
                        value += d*(h[(edge+m)%(2*m)]-h[edge])
                        pos += d
                        for j,(k,cache) in enumerate(caches.items(),1):
                            if pos in cache:
                                cache.move_to_end(pos)
                            else:
                                misses[j]+=1
                                cache[pos]=None
                                if len(cache)>k:
                                    cache.popitem(last=False)
                        signal += value!=initial
                        digest = ((digest^value)*16777619)%2**32
                for fmt in ("hist","list"):
                    expected = [0]*4+[misses[0] if fmt=="hist" else 0]+misses[1:]
                    yield f"{fmt}-{m}-{t}-{walk}",digest,signal,expected


def reads(fmt,m,t,miss):
    # Logical 16-bit source values per 12 streams, excluding commands.
    if fmt=="hist":
        return [12*m*(t+1),12*(m+2*t),12*(3*m-2),12*(3*m-2),
                *[12*m+2*x for x in miss[4:]]]
    return [48*m*(t+1)]+[48*m]*4+[4*m*(12+x) for x in miss[5:]]


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("readonly.c","serial.h","readonly.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"readonly.c","-o",obj)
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
    samples={k:[] for k in keys}
    for boot in data["boots"]:
        lines=boot["serial"].splitlines()
        assert lines.pop()=="PASS" and len(lines)==16
        assert boot["ro"]<=61568 and sum(boot["stack"].values())<16384
        for key,line,(want,digest,signal,miss) in zip(keys,lines,oracle(boot["seed"]),strict=True):
            m,t,sweep,kind,*fields=map(int,line.split())
            fmt=("hist","list")[kind]
            assert key==want==f"{fmt}-{m}-{t}-{('random','sweep')[sweep]}" and len(fields)==26
            assert fields[-5:]==[digest,signal,0,0,0] and signal>0
            assert fields[2:21:3]==miss
            ts=[(fields[i]<<32)+fields[i+1] for i in range(0,21,3)]
            assert min(ts)>0
            samples[key].append((ts,signal,reads(fmt,m,t,miss),miss))
    rows,summary={},{}
    costs=dict(dirty_bits=0,readonly_bytes=max(b["ro"] for b in data["boots"]))
    for key,obs in samples.items():
        fmt,m,t,_=key.split("-")
        m,t=int(m),int(t)
        names=NAMES[fmt]
        bins=[0,0 if fmt=="hist" else 2*m,2*m,m,0 if fmt=="hist" else m,8,m//2]
        ratios=[ts[-1]/min(ts[:-1]) for ts,*_ in obs]
        val=median(ratios)
        err=max(abs(v-val) for v in ratios)
        rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=val,costs=costs),
                       uncertainty=err,valid=True,signal=min(s for _,s,_,_ in obs),noise=0)
        metrics={}
        for i,name in enumerate(names):
            metrics[name]=dict(ticks=round(median(x[0][i] for x in obs)/12,2),
                               source_reads=round(sum(x[2][i] for x in obs)/72,2),
                               misses=sum(x[3][i] for x in obs),
                               array_bytes=2*bins[i],
                               frame_bytes=max(b["stack"][name] for b in data["boots"]),
                               wins=sum(x[0][i]==min(x[0]) for x in obs))
        summary[key]=metrics
        print(key, min(names,key=lambda a:metrics[a]["ticks"]), round(val,3),round(err,3),
              "misses",metrics[names[-1]]["misses"],"of",72*t)
    return dict(plan_sha256=sha(PLAN),trials=["eight-slot-control","half-radius-interval"],rows=rows),summary


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B readonly.py --verify")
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
                       replay="python3 -B "+str((HERE/"readonly.py").relative_to(LAB))+" --verify",
                       limits="Six QEMU boots, online unit steps, both read-only formats. Raw SHA256 "+sha(RAW)))
