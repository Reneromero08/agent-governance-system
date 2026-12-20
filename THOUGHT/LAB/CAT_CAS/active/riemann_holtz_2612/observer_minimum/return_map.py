"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B return_map.py --verify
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
PLAN = GATE / "015.plan.json"
RAW = HERE / "return_boots.json"
PAIRS = HERE / "return_pairs.json"
RESULT = GATE / "015.result.json"
SEEDS = range(15361,15367)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "return_costs.json"
NAMES=("tiled","reduced","fixed","forward","roundtrip","compiled")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/015")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("return_map.c","bend_constants.py","bend_data.inc","RETURN_PLAN.md","return_constants.py","return_data.inc","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","equal_stack.S","serial.h","return_map.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("inverse-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"return_map.c","-o",obj)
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
        assert [sized[k] for k in ("octets","trits","top4","top8")]==[4096,2048,162,13122]
        assert "route32" not in sized and "route64" not in sized
        assert sized["backward"]==6561
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


def bounds(stack):
    assert 16+max(stack[name] for name in NAMES[:3])<=224
    # Assembly checks below require tail jumps, with no nested frames.
    assert 128+16+max(stack[name] for name in (*NAMES[3:],"inverse_code","inverse_field"))<=224


def check_instructions(obj):
    import re
    blocks=command("objdump","-dr","--no-show-raw-insn",obj).split("\n\n")
    code={}
    for name in (*NAMES,"inverse_code","inverse_field"):
        body,=[b for b in blocks if f"<{name}>:" in b]
        assert 'call' not in body and '0x200000' not in body
        refs=sorted(set(re.findall(r'R_386_32\s+([.\w]+)',body)))
        if name=='inverse_code':
            assert refs==['.rodata','kernel_stack']
        if name=='inverse_field':
            assert refs==['kernel_stack']
        if name in ('roundtrip','compiled'):
            target='inverse_field' if name=='roundtrip' else 'inverse_code'
            assert re.search(r'jmp\s+\w+ <'+target+'>',body)
        code[name]=dict(assembly=hashlib.sha256(body.encode()).hexdigest(),references=refs)
    return code


def patterns(n):
    return [sum(((k&j).bit_count()%2)<<j for j in range(n)) for k in range(n)]


def field(x,n):
    # Rotate pairs literally, representing the two heights separately.
    q=[((x>>i)&1,1-((x>>i)&1)) for i in range(n)]
    def project(a,b):
        return min(a,b+2),min(b,a+2)
    for _ in range(n.bit_length()-1):
        lo,hi=[],[]
        for (u,v),(w,z) in zip(q[::2],q[1::2]):
            lo.append(project(u+w,v+z))
            hi.append(project(u+z,v+w))
        q=lo+hi
    return [c for row in q for c in row]


def cases(seed,n,f):
    state=seed+109*n+877*f
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    masks=patterns(n)
    for _ in range(512):
        if f==0:
            yield draw()+(draw()<<32 if n==64 else 0),-1
            continue
        code=draw()%(2*n)
        x=masks[code//2]^(((1<<n)-1) if code&1 else 0)
        if f==2:
            blocks=set()
            while len(blocks)<n//32:
                blocks.add(draw()%(n//8))
            for j in blocks:
                x^=255<<(8*j)
        flips=0
        while flips.bit_count()<n//(8 if f==1 else 16):
            flips|=1<<(draw()%n)
        yield x^flips,code


def oracle(seed,n,f):
    from return_constants import inverse,sign
    h=2166136261
    for job,(x,_) in enumerate(cases(seed,n,f)):
        costs=field(x,n)
        want=256*min(costs)+costs.index(min(costs))
        d=[sign(a-b) for a,b in zip(costs[::2],costs[1::2])]
        original=[2*((x>>i)&1)-1 for i in range(n)]
        assert inverse(d)==original
        d[job%n]=(d[job%n]+2)%3-1
        assert inverse(d)!=original
        for v in (x&0xffffffff,x>>32,want):
            h=((h^v)*16777619)&0xffffffff
    return [h,0,0,512,0,0]


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    for n in (32,64):
        for f,label in enumerate(('uniform','single','burst')):
            row=list(map(int,next(lines).split()))
            assert len(row)==45 and row[:3]==[n,f,512]
            assert row[-6:]==oracle(boot['seed'],n,f),row[-6:]
            times=[(row[i]<<32)+row[i+1] for i in range(3,39,2)]
            assert min(times)>0
            yield f'15361-15366-{n}-{label}',(times[::3],times[1::3],times[2::3],row[-3])
    assert list(lines)==['PASS']


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    assert (HERE/'bend_data.inc').read_text()==runpy.run_path(str(HERE/'bend_constants.py'))['generate']()
    plan=json.loads(PLAN.read_text())
    samples={k:[] for k in plan['holdouts']}
    for boot in data['boots']:
        for k,row in parse(boot):
            samples[k].append(row)
    assert (HERE/'return_data.inc').read_text()==runpy.run_path(str(HERE/'return_constants.py'))['generate']()
    rows,metrics={},{}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        times,checks,extra,controls=zip(*blocks)
        complete=[[v+c for v,c in zip(t,a)] for t,a in zip(times,checks)]
        def ratios(vals):
            return [min(b[4:])/min(b[:3]) for b in vals]
        all_checks=[[u+v for u,v in zip(b,e)] for b,e in zip(complete,extra)]
        r=ratios(times)
        med=median(r)
        margin=max(abs(v-med) for v in r)
        stats={}
        for i,name in enumerate(NAMES):
            stats[name]=dict(ticks=median(b[i] for b in times)/512,
                audit=median(b[i] for b in checks)/512,
                audited_total=median(b[i] for b in complete)/512,
                internal_check=median(b[i] for b in extra)/512,
                with_internal=median(b[i] for b in all_checks)/512,
                wins=sum(b[i]==min(b[:3]+b[4:]) for b in times) if i!=3 else None)
        signal=sum(controls)/3072
        metrics[key]=dict(arms=stats,ratio=med,margin=margin,ratios=r,
            audited=ratios(complete),all_checks=ratios(all_checks),
            full=[b[4]/min(b[:3]) for b in times],forward=[b[3]/min(b[:3]) for b in times],
            compiled=[b[5]/min(b[:3]) for b in times],detected=sum(controls))
        print(key,round(med,3),round(margin,3),'wins',sum(v<1 for v in r),
              'full',round(median(metrics[key]['full']),3),'audited',round(median(ratios(complete)),3),
              'with internal',round(median(ratios(all_checks)),3))
        rows[key]=dict(baseline=dict(value=1,costs=resources),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=signal,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=list(NAMES[4:]),rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B return_map.py --verify")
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
                       replay="python3 -B "+str((HERE/"return_map.py").relative_to(LAB))+" --verify",
                       limits="Reversible block decoder and compiled return on valid octets. Six QEMU boots. Raw SHA256 "+sha(RAW)))
