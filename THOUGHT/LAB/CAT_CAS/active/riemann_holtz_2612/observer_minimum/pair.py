"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pair.py --verify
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
PLAN = GATE / "012.plan.json"
RAW = HERE / "pair_boots.json"
PAIRS = HERE / "pair_pairs.json"
RESULT = GATE / "012.result.json"
SEEDS = range(12121,12127)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "pair_costs.json"
NAMES=("demand","ends","probe","selective","cache","member")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/012")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("pair.c","PAIR_PLAN.md","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","pair_cut.S","serial.h","pair.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("pair-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"pair.c","-o",obj)
        asm=work/"method.o"
        command(*FLAGS,"-c",HERE/"pair_cut.S","-o",asm)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",asm,obj,"-o",elf)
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
        machine=check_instructions(asm)
        sized={line.split()[-1]:int(line.split()[1],16) for line in command("nm","-S",obj).splitlines() if len(line.split())==4}
        assert sized["arena"]==352 and sized["early"]==520 and sized["late"]==1040
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


def check_instructions(obj):
    import re
    dis=command("objdump","-dr","--no-show-raw-insn",obj)
    body=dis.split('<demand>:',1)[1].split('<finish>:',1)[0]
    assert not re.search(r'\b(push|pop|call|ret|enter|leave)\w*\b|\(%esp',body)
    assert 'link_sp' not in body
    for name in NAMES:
        assert f'<cut_{name}>:' in body
    assert '0x200000' not in body.split('<flip>:')[0]
    receiver=body.split('<cut_member>:',1)[1]
    sender=body.split('<member>:')[1].split('<cut_member>:')[0]
    assert 'late' not in sender and 'rep movsl' in sender
    assert 'early' not in receiver and 'rep ' not in receiver
    assert set(re.findall(r'R_386_32\s+(\w+)',receiver))=={'late','arena'}
    assert receiver.count('R_386_32\tarena')==6*56
    assert receiver.count('0x200000')==10
    return dict(object=sha(obj),tape_sites=receiver.count('0x200000'),
                comparison_words=receiver.count('R_386_32\tarena'))


def oracle(seed,f):
    state=seed+797*f
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    h=2166136261
    changed=signal=0
    probes=[[] for _ in NAMES]
    for _ in range(1024):
        q=[[draw() for _ in range(64)]+[draw()&1] for j in range(4)]
        if f==1:
            for row in q[1:]:
                row[:63]=q[0][:63]
        if f==2:
            for j in range(2):
                q[j+2]=q[j][:64]+[1-q[j][64]]
        assert len(set(map(tuple,q)))==4
        for row in q:
            for w in row:
                h=((h^w)*16777619)&0xffffffff
        side=draw()&1
        d=draw()&255
        h=((h^(256*side+d))*16777619)&0xffffffff
        x=q[2*side]
        z=q[2*side+(d&1)]
        changed+=(d&1)!=z[-1]
        assert divmod(q.index(z),2)==(side,d&1)
        if f==2:
            signal+=q.index(x[:-1]+[1-x[-1]])==2*(1-side)
        first=next((i for i in range(65) if x[i]!=q[0][i]),65)
        ends=(1 if x[64]!=q[0][64] else 2 if x[63]!=q[0][63] else 2+min(first+1,63))
        select=0 if any(x[i]!=q[0][i] for i in [0,64,63]) else min(first,62)
        pivot=next(i for i in range(65) if q[0][i]!=q[2][i])
        assert (x[pivot]!=q[0][pivot])==side
        for p,v in zip(probes,[min(first+1,65),ends,1,select,int(first>=64),0]):
            p.append(v)
    return [h,0,0,changed,signal],[(sum(p),max(p)) for p in probes]


def parse(boot):
    assert boot['ro']<=61568 and sum(boot['stack'].values())<16384
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK' and int(next(lines))==12288
    for f,label in enumerate(('uniform','prefix','twins')):
        row=list(map(int,next(lines).split()))
        expected,probes=oracle(boot['seed'],f)
        assert len(row)==31 and row[:2]==[f,1024] and row[-5:]==expected
        times=[(row[i]<<32)+row[i+1] for i in range(2,26,2)]
        assert min(times)>0
        yield '12121-12126-'+label,(times[::2],times[1::2],row[-2:],probes)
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
    signal=sum(r[2][1] for r in samples['12121-12126-twins'])/6144
    for key,blocks in samples.items():
        assert len(blocks)==6
        times,checks,controls,probes=zip(*blocks)
        complete=[[v+c for v,c in zip(t,a)] for t,a in zip(times,checks)]
        def ratios(vals):
            return [b[5]/min(b[:5]) for b in vals]
        r=ratios(times)
        med=median(r)
        margin=max(abs(v-med) for v in r)
        stats={}
        for i,name in enumerate(NAMES):
            stats[name]=dict(ticks=median(b[i] for b in times)/1024,
                audit=median(b[i] for b in checks)/1024,
                audited_total=median(b[i] for b in complete)/1024,
                mean_late_reads=sum(p[i][0] for p in probes)/6144,
                max_late_reads=max(p[i][1] for p in probes),
                wins=sum(b[i]==min(b) for b in times))
        metrics[key]=dict(arms=stats,ratio=med,margin=margin,ratios=r,
            audited=ratios(complete),controls=list(map(sum,zip(*controls))))
        print(key,round(med,3),round(margin,3),'fastest',min(stats,key=lambda k:stats[k]['ticks']),
              'wins',sum(v<1 for v in r),'with audit',round(median(ratios(complete)),3))
        rows[key]=dict(baseline=dict(value=1,costs=dict(resources,dirty_bits=0)),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=signal,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=['member'],rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B pair.py --verify")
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
                       replay="python3 -B "+str((HERE/"pair.py").relative_to(LAB))+" --verify",
                       limits="Promised disjoint pairs with stable order. Six QEMU boots. Raw SHA256 "+sha(RAW)))
