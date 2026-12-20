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
GATE = LAB / "_research/gates/observer-geometry"
LAUNCH = HERE.parents[1] / "c_wall_2_multitape/catalytic_2026/geometry_causal/run.py"
PLAN = GATE / "001.plan.json"
RAW = HERE / "boots.json"
PAIRS = HERE / "pairs.json"
RESULT = GATE / "001.result.json"
SEEDS = range(901,907)
FLAGS = ["gcc","-m32","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact():
    # Independently sum all eight modes in integer units of 1/(3*64^3).
    q = 3*64**3
    def hat(t):
        t = abs(t)
        if t > 32:
            return 2*max(0,64-t)**3
        return 64**3-6*t*t*(64-t)

    for s in (10,11):
        lengths = range(s,s+8)
        def response(x,d):
            return sum((2+((x>>i)&1))*l*hat(d-64*l) for i,l in enumerate(lengths))
        peaks = [response(128,64*(s+7)+21+r) for r in (-1,0,1)]
        assert min(peaks[0]-peaks[1],peaks[1]-peaks[2]) > q//2
        for x in range(256):
            for i,l in enumerate(lengths):
                for r in (-1,0,1):
                    for e in (-q//4,q//4):
                        v = response(x,64*l+r)+e
                        assert (2*v>=5*l*hat(0)) == ((x>>i)&1)
                        assert (v-response(0,64*l)+q)//(4*q) == ((x>>i)&1)
            for i in range(0,8,2):
                d = 64*(s+i)+28
                levels = [response(k<<i,d) for k in (0,2,1,3)]
                step = q//(16 if s==10 else 8)
                for e in (-q//4,q//4):
                    v = response(x,d)+e
                    j = sum(2*v>=a+b for a,b in zip(levels,levels[1:]))
                    code = (v-levels[0]+q)//step
                    k = sum(code>(a-levels[0]+q+q//4)//step for a in levels[:3])
                    assert j==k and (0,2,1,3)[k]==((x>>i)&3)


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("entry.S","guest.ld","guest.c","run.py")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"guest.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",HERE/"guest.ld",
                HERE/"entry.S",obj,"-o",elf)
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
    data = json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data["sources"].items())
    assert [b["seed"] for b in data["boots"]]==list(SEEDS)
    cases=json.loads(PLAN.read_text())["holdouts"]
    times={key:[] for key in cases}
    signal={key:[] for key in cases}
    for boot in data["boots"]:
        records=boot["serial"].splitlines()
        assert records.pop()=="PASS" and len(records)==24
        for key in cases:
            t=[0]*6
            for k in range(6):
                s,p,a,high,low,bad,control,altered=map(int,records.pop(0).split())
                assert f"{s}-{p}"==key and a==(k if boot["seed"]%2 else 5-k)
                assert not altered and bad==32*control
                if a==5:
                    signal[key].append(control)
                else:
                    assert bad==control==0
                t[a]=(high<<32)+low
                assert t[a]>0
            times[key].append(t)
    costs=dict(dirty_bits=0,readonly_bytes=max(b["ro"] for b in data["boots"]))
    rows={}
    for key,ts in times.items():
        ratios=[t[1]/t[0] for t in ts]
        val=median(ratios)
        rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=val,costs=costs),
                       uncertainty=max(abs(r-val) for r in ratios),valid=True,
                       signal=min(signal[key]),noise=0)
        print(key,"pair/direct",*[round(r,3) for r in ratios],"margin",rows[key]["uncertainty"],
              "uniform",round(median(t[3]/t[2] for t in ts),3),
              "ticks",*[round(median(col)/73728,2) for col in zip(*ts)],"errors",signal[key])
    return dict(plan_sha256=sha(PLAN),trials=["calibrated-pair"],rows=rows)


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
                       limits="Synthetic fixed-point sensor, stable grid drift, six QEMU boots. Raw SHA256 "+sha(RAW)))
