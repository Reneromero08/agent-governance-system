"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer.py --verify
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
PLAN = GATE / "016.plan.json"
RAW = HERE / "defer_boots.json"
PAIRS = HERE / "defer_pairs.json"
RESULT = GATE / "016.result.json"
SEEDS = range(16511,16517)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O2","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "defer_costs.json"
NAMES=("explicit_pairs","direct","fixed_direct","passive","field","roundtrip")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/016")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("defer.c","bend_constants.py","DEFER_PLAN.md","defer_constants.py","defer_data.inc","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","equal_stack.S","serial.h","defer.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("deferred-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"defer.c","-o",obj)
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
        assert [sized[k] for k in ("initial","all4","all8","top4","top8","weighted","counts")]==[
            2048,324,26244,81,6561,512,256]
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


CALLS=dict(explicit_pairs=[],direct=['advance','project'],fixed_direct=['advance','fixed_end'],
           passive=['advance','first_read','project'],field=['advance','whole'],
           roundtrip=['advance','restore','whole'],restore=['advance'],
           advance=[],project=[],first_read=[],whole=[],fixed_end=[])


def bounds(stack):
    def peak(name):
        return stack[name]+max((peak(c) for c in CALLS[name]),default=0)
    used={name:16+(128 if i==0 else 24)+peak(name) for i,name in enumerate(NAMES)}
    assert max(used.values())<=224
    return used


def check_instructions(obj):
    import re
    blocks=command("objdump","-dr","--no-show-raw-insn",obj).split("\n\n")
    code={}
    for name,targets in CALLS.items():
        body,=[b for b in blocks if f"<{name}>:" in b]
        assert '0x200000' not in body and 'call   *' not in body
        assert sorted(set(re.findall(r'call\s+\w+ <(\w+)>',body)))==sorted(targets)
        refs=sorted(set(re.findall(r'R_386_32\s+([.\w]+)',body)))
        assert set(refs)<=set(['.rodata','kernel_stack']+(['.bss'] if name in NAMES else []))
        code[name]=dict(assembly=hashlib.sha256(body.encode()).hexdigest(),references=refs)
    return code


def stage(q):
    # Full-width arbitrary-precision leaf pairs. Each stride folds
    # adjacent groups and stores both parent polarities.
    p=list(q)
    stride=1
    while stride<len(q):
        for i in range(len(q)):
            if i&stride:
                continue
            a,b=p[i]
            c,d=p[i+stride]
            p[i]=min(a+c,b+d+2),min(b+d,a+c+2)
            p[i+stride]=min(a+d,b+c+2),min(b+c,a+d+2)
        stride*=2
    return p


def best(p):
    return min(256*v+2*i+b for i,pair in enumerate(p) for b,v in enumerate(pair))


def cases(seed,n,r,f):
    state=seed+109*n+877*f+3911*r
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    for _ in range(128):
        if f==0:
            yield draw()+(draw()<<32 if n==64 else 0)
            continue
        code=draw()%(2*n)
        x=sum((((code//2&j).bit_count()^code)&1)<<j for j in range(n))
        flips=0
        while flips.bit_count()<n//8:
            flips|=1<<(draw()%n)
        yield x^flips


def oracle(seed,n,r,f):
    h=2166136261
    changes=messages=0
    for x in cases(seed,n,r,f):
        p=stage([((x>>j)&1,1-((x>>j)&1)) for j in range(n)])
        k=best(p)%256//2
        base=sum(map(min,p))
        q=[(0,0)]*n
        q[k]=tuple(base+c-min(p[k]) for c in p[k])
        for _ in range(1,r):
            p,q=stage(p),stage(q)
        target,cut=best(p),best(q)
        changes+=target!=cut
        messages+=target%256!=cut%256
        for v in (x,target,cut):
            for part in (v&0xffffffff,v>>32):
                h=((h^part)*16777619)&0xffffffff
    return [h,0,0,changes,messages]


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    for n in (32,64):
        for r in (2,8):
            for f,label in enumerate(('uniform','planted')):
                row=list(map(int,next(lines).split()))
                assert len(row)==45 and row[:4]==[n,r,f,128]
                assert row[-5:]==oracle(boot['seed'],n,r,f),row[-5:]
                times=[(row[i]<<32)+row[i+1] for i in range(4,40,2)]
                assert min(times)>0
                yield f'16511-16516-{n}-{r}-{label}',(times[::3],times[1::3],times[2::3],row[-2],row[-1])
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
    assert (HERE/'defer_data.inc').read_text()==runpy.run_path(str(HERE/'defer_constants.py'))['generate']()
    rows,metrics={},{}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        times,checks,extra,controls,messages=zip(*blocks)
        complete=[[v+c for v,c in zip(t,a)] for t,a in zip(times,checks)]
        def ratios(vals):
            return [min(b[4:])/min(b[:3]) for b in vals]
        all_checks=[[u+v for u,v in zip(b,e)] for b,e in zip(complete,extra)]
        r=ratios(times)
        med=median(r)
        margin=max(abs(v-med) for v in r)
        stats={}
        for i,name in enumerate(NAMES):
            stats[name]=dict(ticks=median(b[i] for b in times)/128,
                audit=median(b[i] for b in checks)/128,
                audited_total=median(b[i] for b in complete)/128,
                internal_check=median(b[i] for b in extra)/128,
                with_internal=median(b[i] for b in all_checks)/128,
                wins=sum(b[i]==min(b[:3]+b[4:]) for b in times) if i!=3 else None)
        signal=sum(controls)/768
        metrics[key]=dict(arms=stats,ratio=med,margin=margin,ratios=r,
            audited=ratios(complete),all_checks=ratios(all_checks),
            forward=[b[4]/min(b[:3]) for b in times],inverse_included=[b[5]/min(b[:3]) for b in times],
            read_cost=[b[3]/b[1] for b in times],explicit_over_field=[b[0]/b[4] for b in times],
            changed=sum(controls),message_changed=sum(messages))
        print(key,round(med,3),round(margin,3),'wins',sum(v<1 for v in r),
              'return',round(median(metrics[key]['inverse_included']),3),'audited',round(median(ratios(complete)),3),
              'with internal',round(median(ratios(all_checks)),3),sum(controls),sum(messages))
        rows[key]=dict(baseline=dict(value=1,costs=resources),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=signal,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=list(NAMES[4:]),rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B defer.py --verify")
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
                       replay="python3 -B "+str((HERE/"defer.py").relative_to(LAB))+" --verify",
                       limits="Nested exact phase scoring with a single terminal decision, including separate full return. Six QEMU boots. Raw SHA256 "+sha(RAW)))
