"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reverse.py --verify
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
PLAN = GATE / "011.plan.json"
RAW = HERE / "reverse_boots.json"
PAIRS = HERE / "reverse_pairs.json"
RESULT = GATE / "011.result.json"
SEEDS = range(11231,11237)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "reverse_costs.json"
NAMES=("scalar","eight","packed","fast","checkpoints","each","blocks")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/011")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("reverse.c","REVERSE_PLAN.md","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","equal_stack.S","serial.h","reverse.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("playback-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"reverse.c","-o",obj)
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
        assert sized["kernel_stack"]==352 and sized["src"]==4096
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


def bounds(stack):
    assert 16+max(stack[name] for name in (*NAMES,'omit'))<=224


def check_instructions(obj):
    blocks=command("objdump","-d","--no-show-raw-insn",obj).split("\n\n")
    code={}
    for name in (*NAMES,'omit'):
        body,=[b for b in blocks if f"<{name}>:" in b]
        assert "call" not in body
        lines=[line.strip() for line in body.splitlines() if '0x200000' in line]
        if name in NAMES[:5]:
            assert not lines
        else:
            assert sum('movzbl 0x200000,' in s for s in lines)>=3
            assert sum(',0x200000' in s for s in lines)>=2
            assert all('movzbl' in s or any(r+',0x200000' in s for r in ('%al','%bl','%cl','%dl')) for s in lines)
        code[name]=dict(tape_sites=lines,assembly=hashlib.sha256(body.encode()).hexdigest())
    return code


def oracle(seed,n,local):
    from itertools import accumulate
    state=seed+17*n+89*local
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    h=2166136261
    last=disturbed=0
    for _ in range(64):
        delta=[draw()%7-3 if local else draw()%256 for i in range(n)]
        values=[x%256 for x in accumulate(delta)]
        y=values[-1]
        last+=delta[0]!=0
        disturbed+=y!=0
        pos=next(i for i in range(n//2,n) if delta[i])
        assert (values[pos-1]+delta[pos])%256==values[pos]!=values[pos-1]
        for x in reversed(values):
            y+=(x-y+2)//4
            h=((h^(x+256*y))*16777619)&0xffffffff
        draw()
    return [h,0,0,64,last,disturbed]


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    for n in (1024,4096):
        for local in range(2):
            row=list(map(int,next(lines).split()))
            assert len(row)==37 and row[:3]==[n,local,64]
            assert row[-6:]==oracle(boot['seed'],n,local),row[-6:]
            times=[(row[i]<<32)+row[i+1] for i in range(3,31,2)]
            assert min(times)>0
            key=f"11231-11236-{n}-{('uniform','local')[local]}"
            yield key,(times[::2],times[1::2],row[-3:])
    assert list(lines)==['PASS']


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    plan=json.loads(PLAN.read_text())
    samples={k:[] for k in plan['holdouts']}
    for boot in data['boots']:
        for k,row in parse(boot):
            samples[k].append(row)
    rows,metrics={},{}
    resources=dict(clean_bytes=256,dirty_bits=8,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        n=int(key.split('-')[2])
        times,checks,controls=zip(*blocks)
        complete=[[v+c for v,c in zip(t,a)] for t,a in zip(times,checks)]
        def ratios(vals):
            return [min(b[5:])/min(b[:5]) for b in vals]
        r=ratios(times)
        med=median(r)
        margin=max(abs(v-med) for v in r)
        stats={}
        for i,name in enumerate(NAMES):
            stats[name]=dict(ticks=median(b[i] for b in times)/64,
                per_sample=median(b[i] for b in times)/64/n,
                audit=median(b[i] for b in checks)/64,
                audited_total=median(b[i] for b in complete)/64,
                vs_direct=median(b[i]/min(b[:5]) for b in times),
                wins=sum(b[i]==min(b) for b in times))
        metrics[key]=dict(arms=stats,ratio=med,margin=margin,ratios=r,
            audited=ratios(complete),vs_checkpoint=[min(b[5:])/b[4] for b in times],
            controls=list(map(sum,zip(*controls))))
        print(key,round(med,3),round(margin,3),'fastest',min(stats,key=lambda k:stats[k]['ticks']),
              'wins',sum(v<1 for v in r),'vs checkpoints',round(median(metrics[key]['vs_checkpoint']),3),
              'with audit',round(median(ratios(complete)),3))
        rows[key]=dict(baseline=dict(value=1,costs=dict(resources,dirty_bits=0)),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=metrics[key]['controls'][0]/384,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=list(NAMES[5:]),rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B reverse.py --verify")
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
                       replay="python3 -B "+str((HERE/"reverse.py").relative_to(LAB))+" --verify",
                       limits="Reverse delta playback with smoothing. Eight borrowed bits, six QEMU boots. Raw SHA256 "+sha(RAW)))
