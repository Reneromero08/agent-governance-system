"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B wave.py --verify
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
PLAN = GATE / "013.plan.json"
RAW = HERE / "wave_boots.json"
PAIRS = HERE / "wave_pairs.json"
RESULT = GATE / "013.result.json"
SEEDS = range(13141,13147)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "wave_costs.json"
NAMES=("lookup","arithmetic","walsh","table","orbit","unrolled")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/013")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("wave.c","wave_constants.py","wave_data.inc","WAVE_PLAN.md","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","equal_stack.S","serial.h","wave.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("wave-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"wave.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",HERE/"equal_stack.S",obj,"-o",elf)
        loads = [r.split() for r in command("readelf","-lW",elf).splitlines()
                 if r.strip().startswith("LOAD")]
        assert [r[6:-1] for r in loads] in ([["R","E"],["RW"]],[["R","E"],["R"],["RW"]])
        assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
        ro = ((max(int(r[2],16)+int(r[5],16) for r in loads[:-1])+4095)//4096*4096
              - (int(loads[0][2],16)&~4095))
        assert int(loads[-1][2],16)>=int(loads[0][2],16)+ro
        assert ro<=61568
        stack = {}
        for row in obj.with_suffix(".su").read_text().splitlines():
            fn,n,kind = row.split("\t")
            assert kind in ("static","dynamic,bounded")
            stack[fn.split(":")[-1]]=int(n)
        assert sum(stack.values())<16384
        bounds(stack)
        machine=check_instructions(obj)
        sized={line.split()[-1]:int(line.split()[1],16) for line in command("nm","-S",obj).splitlines() if len(line.split())==4}
        assert sized["kernel_stack"]==352 and sized["src"]==8
        assert [sized[k] for k in ("signs","first","masks","ones")]==[2048,2048,512,256]
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


def bounds(stack):
    assert 16+max(stack[name] for name in NAMES)<=224


def check_instructions(obj):
    blocks=command("objdump","-dr","--no-show-raw-insn",obj).split("\n\n")
    code={}
    for name in NAMES:
        body,=[b for b in blocks if f"<{name}>:" in b]
        assert 'call' not in body and '0x200000' not in body
        if name in NAMES[-2:]:
            assert body.count('R_386_32\t.bss')==2
            assert body.count('R_386_32\t.rodata')==3
            assert 'add ' in body and 'sub ' in body
        code[name]=hashlib.sha256(body.encode()).hexdigest()
    return code


def patterns(n):
    return [sum(((k&j).bit_count()%2)<<j for j in range(n)) for k in range(n)]


def clipped(x,n):
    a=[1-2*(x>>i&1) for i in range(n)]
    for r in range(n.bit_length()-1):
        pairs=list(zip(a[::2],a[1::2]))
        a=[u+v for u,v in pairs]+[v-u for u,v in pairs]
        if 2<<r<n:
            a=[1 if v>=0 else -1 for v in a]
    peak=max(range(n),key=lambda k:abs(a[k]))
    return peak+n*((a[peak]<0)^(peak.bit_count()%2))


def oracle(seed,n,f):
    state=seed+101*n+337*f
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    masks=patterns(n)
    h=2166136261
    off=clip=ties=recovered=0
    for _ in range(512):
        if f==0:
            x=draw()+(draw()<<32 if n==64 else 0)
            code=-1
        else:
            code=draw()%(2*n)
            x=masks[code%n]^(((1<<n)-1) if code>=n else 0)
            flips=0
            while flips.bit_count()<n//(8 if f==1 else 4):
                flips|=1<<(draw()%n)
            x^=flips
        scores=[n-2*(x^m).bit_count() for m in masks]
        peak=max(map(abs,scores))
        winners=[k for k,v in enumerate(scores) if abs(v)==peak]
        idx=winners[0]
        want=idx+n*(scores[idx]<0)
        ties+=len(winners)>1
        recovered+=want==code
        off+=want!=(x&1)*n
        clip+=want!=clipped(x,n)
        for item in (x&0xffffffff,x>>32,want):
            h=((h^item)*16777619)&0xffffffff
    return [h,0,0,off,clip,ties,recovered]


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    for n in (32,64):
        for f,label in enumerate(('uniform','light','boundary')):
            row=list(map(int,next(lines).split()))
            assert len(row)==34 and row[:3]==[n,f,512]
            assert row[-7:]==oracle(boot['seed'],n,f),row[-7:]
            times=[(row[i]<<32)+row[i+1] for i in range(3,27,2)]
            assert min(times)>0
            yield f'13141-13146-{n}-{label}',(times[::2],times[1::2],row[-4:])
    assert list(lines)==['PASS']


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    assert (HERE/'wave_data.inc').read_text()==runpy.run_path(str(HERE/'wave_constants.py'))['generate']()
    plan=json.loads(PLAN.read_text())
    samples={k:[] for k in plan['holdouts']}
    for boot in data['boots']:
        for k,row in parse(boot):
            samples[k].append(row)
    rows,metrics={},{}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        times,checks,controls=zip(*blocks)
        complete=[[v+c for v,c in zip(t,a)] for t,a in zip(times,checks)]
        def ratios(vals):
            return [min(b[4:])/min(b[:4]) for b in vals]
        r=ratios(times)
        med=median(r)
        margin=max(abs(v-med) for v in r)
        stats={}
        for i,name in enumerate(NAMES):
            stats[name]=dict(ticks=median(b[i] for b in times)/512,
                audit=median(b[i] for b in checks)/512,
                audited_total=median(b[i] for b in complete)/512,
                wins=sum(b[i]==min(b) for b in times))
        totals=dict(zip(('disconnected','clipped','ties','recovered'),map(sum,zip(*controls))))
        metrics[key]=dict(arms=stats,ratio=med,margin=margin,ratios=r,
            audited=ratios(complete),controls=totals)
        print(key,round(med,3),round(margin,3),'fastest',min(stats,key=lambda k:stats[k]['ticks']),
              'wins',sum(v<1 for v in r),'with audit',round(median(ratios(complete)),3),totals)
        rows[key]=dict(baseline=dict(value=1,costs=resources),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=totals['disconnected']/3072,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=list(NAMES[4:]),rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B wave.py --verify")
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
                       replay="python3 -B "+str((HERE/"wave.py").relative_to(LAB))+" --verify",
                       limits="Fixed digital rotation model, nearest signed parity decoding. Six QEMU boots. Raw SHA256 "+sha(RAW)))
