"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B late.py --verify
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
PLAN = GATE / "017.plan.json"
RAW = HERE / "late_boots.json"
PAIRS = HERE / "late_pairs.json"
RESULT = GATE / "017.result.json"
SEEDS = range(17621,17627)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O2","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "late_costs.json"
NAMES=("wait","tiles","keys","flat","field")
TYPES=("point","minimum","sum")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/017")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("late.c","defer.py","bend_constants.py","LATE_PLAN.md","defer_constants.py","defer_data.inc","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","equal_stack.S","serial.h","late.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("question-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"late.c","-o",obj)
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
        assert sized["query"]==24 and sized["answer"]==8
        assert sized["kernel_stack"]==352 and sized["src"]==8
        assert [sized[k] for k in ("all4","all8","top4","top8","weighted","counts")]==[
            324,26244,81,6561,512,256]
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        assert serial.splitlines()[-1]=="PASS"


def bounds(s):
    # Charge the prepare frame even at tail calls. Phase and cache
    # allocations alias the same storage at different times.
    paths={}
    for name,size in zip(NAMES[1:],(40,32,72,48)):
        paths[name]=16+max(24+s['prepare']+s['advance'],
                           size+s['prepare']+s['make_'+name],size+s['read_'+name])
    paths['wait']=paths['tiles']
    paths['inverse']=16+max(48+s['unpack'],24+s['undo']+s['restore']+s['advance'])
    assert max(paths.values())<=224
    return paths


def check_instructions(obj):
    import re
    blocks=command("objdump","-dr","--no-show-raw-insn",obj).split("\n\n")
    code={}
    edges={'prepare':['advance']+['make_'+k for k in NAMES[1:]],'undo':['restore'],'restore':['advance']}
    for name in ['prepare','advance','unpack','undo','restore']+[p+k for p in ('read_','make_') for k in NAMES[1:]]:
        body,=[b for b in blocks if f"<{name}>:" in b]
        assert '0x200000' not in body and not re.search(r'(call|jmp)\s+\*',body)
        jumps=set(re.findall(r'(?:call|jmp)\s+\w+ <(\w+)>',body))-{name}
        assert jumps==set(edges.get(name,[])),(name,jumps)
        refs=sorted(set(re.findall(r'R_386_32\s+([.\w]+)',body)))
        allowed={'.rodata','kernel_stack'}
        if name=='prepare':
            allowed.add('src')
        if name.startswith('read_'):
            allowed.update(('answer','query'))
        assert set(refs)<=allowed,(name,refs)
        code[name]=dict(assembly=hashlib.sha256(body.encode()).hexdigest(),references=refs,edges=sorted(jumps))
    return code


def stream(s):
    while True:
        s^=(s<<13)&0xffffffff
        s^=s>>17
        s^=(s<<5)&0xffffffff
        yield s


def fixtures(seed,n,r,f):
    data=stream(seed+n*149+r*467+f*1049)
    qs=stream(0xb394a863^(seed*719+n*901+r*2503+f*3719))
    alt=stream(0x762d181b+seed*937+n*7079+r*739+f*1223)
    for _ in range(384):
        if f:
            m=next(data)%(2*n)
            x=sum((((m//2&j).bit_count()+m)%2)<<j for j in range(n))
            bits=set()
            while len(bits)<n//8:
                bits.add(next(data)%n)
            x^=sum(1<<i for i in bits)
        else:
            x=next(data)+((next(data)<<32) if n==64 else 0)
        q=stream(next(qs))
        kind=next(q)%3
        questions=[]
        for src in (q,stream(next(alt))):
            k=next(src)%(2*n)
            masks=[next(src)%(1<<(n//4)) for j in range(8)]
            if not any(masks):
                masks[0]=1
            questions.append((k,masks))
        yield x,kind,questions


def evaluate(costs,kind,q):
    k,masks=q
    if not kind:
        return costs[k]
    chosen=[(v,t) for t,v in enumerate(costs) if masks[t//2%8]>>(2*(t//16)+t%2)&1]
    if kind==1:
        c,i=min(chosen)
        return c*256+i
    return sum(v for v,_ in chosen)


def reference(seed,n,r,f):
    from defer import stage
    h=2166136261
    tally=[[0,0,0] for _ in TYPES]
    for x,kind,pair in fixtures(seed,n,r,f):
        q=[((x>>j)&1,1-((x>>j)&1)) for j in range(n)]
        for _ in range(r):
            q=stage(q)
        costs=[v for row in q for v in row]
        answers=[evaluate(costs,kind,p) for p in pair]
        tally[kind][0]+=1
        tally[kind][1]+=answers[0]!=answers[1]
        tally[kind][2]+=answers[0]!=evaluate([min(costs)]*(2*n),kind,pair[0])
        values=[x]
        for (idx,masks),out in zip(pair,answers):
            values.append(kind+(idx<<32))
            values.extend(sum(masks[i+j]<<(16*j) for j in range(4)) for i in (0,4))
            values.append(out)
        for v in values:
            for part in (v&0xffffffff,v>>32):
                h=((h^part)*16777619)&0xffffffff
    return h,tally


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    for n in (32,64):
        for r in (2,8):
            for f,label in enumerate(('uniform','planted')):
                h,tally=reference(boot['seed'],n,r,f)
                batch=[]
                for i,(count,changed,wrong) in enumerate(tally):
                    row=list(map(int,next(lines).split()))
                    assert len(row)==52 and row[:5]==[n,r,f,i,count] and count>0
                    assert row[-5:]==[h,0,0,changed,wrong],row[-5:]
                    times=[(row[j]<<32)+row[j+1] for j in range(5,47,2)]
                    assert min(times)>0
                    batch.append([count,changed,wrong,*times])
                yield f'17621-17626-{n}-{r}-{label}',batch
    assert list(lines)==['PASS']


def metrics(batches):
    accum={k:[] for k in ('prep','delivery','late','checks','job','total')}
    for b in batches:
        vectors=[b[j:-1:4] for j in range(3,7)]
        for j,key in enumerate(('prep','delivery','late','checks')):
            accum[key].append(vectors[j])
        for key,length in [('job',3),('total',4)]:
            accum[key].append(list(map(sum,zip(*vectors[:length]))))
    paid=accum['total']
    details=dict(jobs=sum(b[0] for b in batches),changed=sum(b[1] for b in batches),
                 wrong=sum(b[2] for b in batches),inverse=median(b[-1]/b[0] for b in batches),
                 field_with_return=median((b[-1]+t[-1])/b[0] for b,t in zip(batches,paid)),
                 winner=[NAMES[t.index(min(t))] for t in paid],
                 direct=[NAMES[t.index(min(t[:-1]))] for t in paid],
                 ticks={key:[median(t[j]/b[0] for t,b in zip(group,batches)) for j in range(5)]
                        for key,group in accum.items()})
    for key in ('total','job','late'):
        group=accum[key]
        details[key]=[t[-1]/min(t[:-1]) for t in group]
        details[key+'_vs_tiles']=[t[-1]/t[1] for t in group]
        details[key+'_vs_keys']=[t[-1]/t[2] for t in group]
        details[key+'_vs_wait']=[t[-1]/t[0] for t in group]
    return details


def score():
    from defer_constants import generate
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    assert len({b['elf'] for b in data['boots']})==6
    assert (HERE/'defer_data.inc').read_text()==generate()
    plan=json.loads(PLAN.read_text())
    samples={k:[] for k in plan['holdouts']}
    for boot in data['boots']:
        for k,row in parse(boot):
            samples[k].append(row)
    rows,summary={},{}
    resources=dict(clean_bytes=256,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,blocks in samples.items():
        assert len(blocks)==6
        mixed=metrics([list(map(sum,zip(*b))) for b in blocks])
        summary[key]={'mixed':mixed,**{k:metrics(group) for k,group in zip(TYPES,zip(*blocks))}}
        ratios=mixed['total']
        med=median(ratios)
        margin=max(abs(v-med) for v in ratios)
        print(key,round(med,3),round(margin,3),'wins',sum(v<1 for v in ratios),
              'job',round(median(mixed['job']),3),'late',round(median(mixed['late']),3),mixed['winner'])
        rows[key]=dict(baseline=dict(value=1,costs=resources),
                       candidate=dict(value=med,costs=resources),uncertainty=margin,
                       valid=True,signal=mixed['changed']/mixed['jobs'],noise=0)
    return dict(plan_sha256=sha(PLAN),trials=['packed_columns'],rows=rows),summary


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B late.py --verify")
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
                       replay="python3 -B "+str((HERE/"late.py").relative_to(LAB))+" --verify",
                       limits="One question drawn after preparation. Common guard checks included. Six QEMU boots. Raw SHA256 "+sha(RAW)))
