"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fuse.py --verify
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
PLAN = GATE / "010.plan.json"
RAW = HERE / "fuse_boots.json"
PAIRS = HERE / "fuse_pairs.json"
RESULT = GATE / "010.result.json"
SEEDS = range(10541,10547)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "fuse_costs.json"
NAMES=("arithmetic","lookup","unrolled","independent","split","full_xor","table_xor","full_add","table_add")



def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("fuse.c","fuse_table.inc","FUSE_PLAN.md","equal_stack.S","serial.h","fuse.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("tree-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"fuse.c","-o",obj)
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
        assert (sized["kernel_stack"],sized["table"])==(352,512)
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


def bounds(stack):
    assert 16+max(stack[name] for name in NAMES)<=224


def check_instructions(obj):
    import re
    blocks=command("objdump","-d","--no-show-raw-insn",obj).split("\n\n")
    code={}
    for name,refs,adds in zip(NAMES,(0,0,0,16,32,32,8,32,8),(0,0,0,0,0,0,0,8,2)):
        body,=[b for b in blocks if f"<{name}>:" in b]
        assert "call" not in body
        lines=[s.split(':',1)[1].strip() for s in body.splitlines()[1:] if ':' in s]
        assert body.count("0x200000")==refs and body.count('xadd')==adds
        if name.endswith('_xor'):
            mem=[i for i,line in enumerate(lines) if "0x200000" in line]
            for i in range(0,len(mem),4):
                a,b,c,d=mem[i:i+4]
                assert lines[a].startswith('xor') and lines[c].startswith('xor')
                assert lines[b].startswith('mov') and lines[d].startswith('mov')
                assert any(x.startswith("and") for x in lines[b+1:c])
        if adds:
            for j,instr in enumerate(lines):
                if instr.startswith("xadd"):
                    reg=re.search(r'xadd\s+(%[abcd][lh]),',instr).group(1)
                    assert any(f"{reg},0x200000" in x for x in lines[j+1:j+6])
        code[name]=dict(tape_sites=refs,xadd_sites=adds,listing=lines)
    return code


def truth(x):
    low=x & (x>>8)
    high=0
    for start,w,bit in ((0,2,0),(2,2,2),(4,2,4),(6,2,6),(0,4,1),(4,4,5),(0,8,3)):
        mask=((1<<w)-1)<<start
        if low&mask==mask:
            high|=1<<bit
    return low+256*high


TREE=[truth(i) for i in range(65536)]


def oracle(seed,n,chain,dense):
    state=seed+17*n+89*chain+127*dense
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    h=2166136261
    jobs=128 if n==64 else 16
    for _ in range(jobs):
        prev=0
        for _ in range(n):
            x=draw()
            if dense:
                x|=draw()|draw()
            prev=TREE[(x&65535)^(prev if chain else 0)]
            h=((h^prev)*16777619)&0xffffffff
        draw()
    return h,jobs


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    # Three zero-producing bit pairs at every position. A-D correction
    # returns the original value before XADD iff 2d equals an even product.
    expected=[256**3,(65536-3**8)*256,255*65536,256**3-2*3*16384,0]
    assert list(map(int,next(lines).split()))==expected
    for n in (64,4096):
        for c in range(2):
            for d in range(2):
                sig,jobs=oracle(boot['seed'],n,c,d)
                row=list(map(int,next(lines).split()))
                assert len(row)==26 and row[:4]==[n,c,d,jobs]
                assert row[-4:]==[sig,0,0,0],row[-4:]
                times=[(row[4+j*2]<<32)+row[5+j*2] for j in range(9)]
                assert min(times)>0
                key=f"10541-10546-{n}-{('independent','chain')[c]}-{('uniform','dense')[d]}"
                yield key,times
    assert list(lines)==['PASS']


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert list(map(int,(HERE/'fuse_table.inc').read_text().replace(',',' ').split()))==[TREE[i*257] for i in range(256)]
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
        jobs=128 if n==64 else 16
        ratios=[min(b[5:])/min(b[:3]) for b in blocks]
        med=median(ratios)
        margin=max(abs(v-med) for v in ratios)
        stats={}
        for i,name in enumerate(NAMES):
            times=[b[i] for b in blocks]
            stats[name]=dict(ticks=median(times)/jobs,per_tree=median(times)/jobs/n,
                             vs_direct=median(b[i]/min(b[:3]) for b in blocks),
                             wins=sum(b[i]==min(b) for b in blocks))
        metrics[key]=dict(arms=stats,ratio=med,margin=margin,ratios=ratios,
                          add_vs_split=median(b[7]/b[4] for b in blocks))
        print(key,round(med,3),round(margin,3),'fastest',min(stats,key=lambda k:stats[k]['ticks']),
              'fused/direct',sum(v<1 for v in ratios),'add/split',round(metrics[key]['add_vs_split'],3))
        rows[key]=dict(baseline=dict(value=1,costs=dict(resources,dirty_bits=0)),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=1,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=list(NAMES[5:]),rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B fuse.py --verify")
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
                       replay="python3 -B "+str((HERE/"fuse.py").relative_to(LAB))+" --verify",
                       limits="Exact AND-tree jobs with eight dirty bits, six QEMU boots. Raw SHA256 "+sha(RAW)))
