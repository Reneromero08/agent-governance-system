"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B stack_guest.py --verify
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
PLAN = GATE / "008.plan.json"
RAW = HERE / "stack_boots.json"
PAIRS = HERE / "stack_pairs.json"
RESULT = GATE / "008.result.json"
SEEDS = range(9721,9727)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "stack_costs.json"
NAMES=("packed","last","mixed","tagged","stacks")
RATES=(0,4096)


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("stack_guest.c","cursor_cost.py","STACK_PLAN.md","equal_stack.S","serial.h","stack_guest.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"stack_guest.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",HERE/"equal_stack.S",obj,"-o",elf)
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
        bounds(stack)
        sized={line.split()[-1]:int(line.split()[1],16) for line in command("nm","-S",obj).splitlines() if len(line.split())==4}
        assert (sized["kernel_stack"],sized["mem"],sized["link"])==(352,320,176)
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        list(parse(data["boots"][-1]))


import cursor_cost
from functools import lru_cache

KINDS=('random','sweep','bounce','center','band')
PORTS=('pool','lru','side')
PANELS=10


def bounds(s):
    n=16+max(s[name] for name in NAMES)+s['get']+s['renew']
    assert n<=224
    return n


def digest(values,acc=2166136261):
    for v in values:
        acc=((acc^v)*16777619)&0xffffffff
    return acc


def fixtures(seed,kind):
    state=seed+31*kind
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    for b in range(PANELS):
        sign=(-1)**b
        offset=40+draw()%32
        xs=[draw()%1024 for _ in range(2048)]
        ds=[2*(draw()%2)-1 for _ in range(220)]
        if kind in (0,1) and b&2:
            xs[512:1024]=[x^512 for x in xs[:512]]
        if kind==1:
            ds=[sign]*220
        elif kind==2:
            xs=[(0 if sign>0 else 511)+512*((b//2)%2)]*2048
            ds=[sign,-sign]*110
        elif kind==3:
            xs[:1024]=[((-1-j//2 if j%2 else j//2)%512)+512*((j+b)%2)
                       for j in range(16)]*64
        elif kind==4:
            xs[:1536]=[(j if sign>0 else 511-j)+512*((j+b//2)%2)
                       for j in range(offset,offset+48)]*32
            ds=([sign]*offset+([sign]*48+[-sign]*48)*3)[:220]
        h=[0]*1024
        for i in xs:
            h[i]+=1
        yield h,ds


def traffic(trace):
    lru=[]
    side=[None,None]
    misses=reserved=0
    for i in trace:
        tag=i//16
        if tag in lru:
            lru.remove(tag)
        else:
            misses+=1
        lru=([tag]+lru)[:2]
        slot=tag//16%2
        if side[slot]!=tag:
            reserved+=1
            side[slot]=tag
    return len(trace),(len(trace)+15)//16,misses,reserved


@lru_cache(None)
def oracle(seed,kind):
    sig=encoded=2166136261
    totals=[[0]*4 for _ in NAMES]
    for h,ds in fixtures(seed,kind):
        trace=[list(range(512)) for _ in NAMES]
        seen=set()
        cache={}
        p=0
        last=None
        answer=sum(h[:512])
        outputs=[answer]
        for d in ds:
            e=p+min(d,0)
            i=e%512
            answer+=d*(h[(e+512)%1024]-h[e%1024])
            p+=d
            outputs.append(answer)
            j=2*e if e>=0 else -2*e-1
            for arm in range(4):
                cap=255 if arm==2 and j<72 else 15
                if i not in seen:
                    if h[i]>=cap:
                        trace[arm].append(i)
                    trace[arm].append(512+i)
                elif abs(h[i+512]-h[i])>cap//2 and (arm==0 or i!=last):
                    if arm!=3 or cache.get(j%12)!=j:
                        trace[arm].extend([i,512+i])
            if abs(h[i+512]-h[i])>7:
                cache[j%12]=j
            seen.add(i)
            last=i
        sig=digest(outputs,sig)
        for flip in (0,512):
            src=h[flip:]+h[:flip]
            addresses=[]
            def read(index):
                addresses.append(index)
                return src[index]
            state,v=cursor_cost.start(read)
            observed=[v]
            for d in ds:
                state,v=cursor_cost.move(state,d,read)
                observed.append(v)
            assert observed==([2048-x for x in outputs] if flip else outputs)
            encoded=digest(state[:245],encoded)
            assert len(addresses)==len(set(addresses))==512+len(seen)
            trace[4]=addresses
        for j,row in enumerate(trace):
            totals[j]=[a+b for a,b in zip(totals[j],traffic(row))]
    return sig,encoded,totals


def parse(boot):
    bounds(boot['stack'])
    assert boot['ro']<=61568
    lines=iter(boot['serial'].splitlines())
    assert next(lines)=='OK'
    for k,name in enumerate(KINDS):
        sig,encoded,totals=oracle(boot['seed'],k)
        for l,port in enumerate(PORTS):
            for rate in RATES:
                row=list(map(int,next(lines).split()))
                assert len(row)==49 and row[:3]==[k,l,rate]
                assert row[-6:]==[sig,encoded,0,0,0,0],(k,row[-6:],sig,encoded)
                block=[]
                for j in range(len(NAMES)):
                    hi,lo,wh,wl,sh,sl,n,g=row[3+8*j:11+8*j]
                    t,w,s=(hi<<32)+lo,(wh<<32)+wl,(sh<<32)+sl
                    assert (n,g)==(totals[j][0],totals[j][l+1]),(k,l,j,n,g,totals[j])
                    assert t>=g*16*rate and 0<s<t and 0<=w<t and (rate or not w)
                    block.append((t,w,s,n,g))
                yield port+'-'+name,rate,block
    assert list(lines)==['PASS']


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    samples={k:{r:[] for r in RATES} for k in json.loads(PLAN.read_text())['holdouts']}
    for boot in data['boots']:
        for k,r,block in parse(boot):
            samples[k][r].append(block)
    rows,metrics={},{}
    costs=dict(clean_bytes=624,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
    for key,cases in samples.items():
        metrics[key]={}
        for rate,blocks in cases.items():
            assert len(blocks)==6
            ratios=[b[-1][0]/min(x[0] for x in b[:-1]) for b in blocks]
            plain=[b[-1][0]/b[0][0] for b in blocks]
            med=median(ratios)
            margin=max(abs(v-med) for v in ratios)
            stats={}
            for j,name in enumerate(NAMES):
                ts,wait,setup,reads,grants=zip(*(b[j] for b in blocks))
                stats[name]=dict(ticks=median(ts)/PANELS,setup=median(setup)/PANELS,
                    online=median(t-s for t,s in zip(ts,setup))/PANELS,reads=sum(reads)/(6*PANELS),
                    grants=sum(grants)/(6*PANELS),wait_fraction=median(w/t for w,t in zip(wait,ts)),
                    wins=sum(b[j][0]==min(x[0] for x in b) for b in blocks))
            metrics[key][rate]=dict(arms=stats,ratio=med,margin=margin,ratios=ratios,
                                    vs_packed=median(plain),packed_ratios=plain)
            print(key,rate,round(med,3),round(margin,3),'vs packed',round(median(plain),3),
                  'wins',stats['stacks']['wins'])
            if rate:
                rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=med,costs=costs),
                               uncertainty=margin,valid=True,signal=1,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=['rice-stacks'],rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B stack_guest.py --verify")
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
                       replay="python3 -B "+str((HERE/"stack_guest.py").relative_to(LAB))+" --verify",
                       limits="Single 220-step walks, paired 624-byte caps. Six QEMU boots. Raw SHA256 "+sha(RAW)))
