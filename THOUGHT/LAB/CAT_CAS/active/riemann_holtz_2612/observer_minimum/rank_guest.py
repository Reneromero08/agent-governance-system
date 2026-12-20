"""Replay from raw serial logs by default. Use --measure only for a registered run.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B rank_guest.py --verify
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
PLAN = GATE / "007.plan.json"
RAW = HERE / "rank_boots.json"
PAIRS = HERE / "rank_pairs.json"
RESULT = GATE / "007.result.json"
SEEDS = range(9311,9317)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O3","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "rank_costs.json"
NAMES=("packed","mixed","stream","large_packed","full","rank")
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
    data = dict(sources={f:sha(HERE/f) for f in ("rank_guest.c","rank_exact.h","rank_stream.h","boundary_minimum.py","windows.py","RANK_PLAN.md","rank_stack.S","serial.h","rank_guest.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/str(seed)
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"rank_guest.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",HERE/"rank_stack.S",obj,"-o",elf)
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
        assert (sized["kernel_stack"],sized["mem"],sized["link"],sized["tmp"])==(640,320,176,3392)
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        list(parse(data["boots"][-1]))
        RAW.write_text(json.dumps(data,indent=2)+"\n")


from math import comb
from boundary_minimum import encode, decode

KINDS=("random","sweep","batch","heavy")
K=440


def bounds(s):
    port=s['get']+s['renew']
    strict=16+max(s['stream']+max(port,s['write_symbol'],s['read_symbol']),s['direct']+port)
    # Bound any exact call path by summing all distinct nonrecursive frames.
    large=16+sum(s[n] for n in ('rank_exact','build','unpack','subset','offset','split',
                                'times_choose','scale','cmp','add','sub','get','renew'))
    assert strict<=224 and large<=512
    return strict,large


def precision():
    # For each q the successive product ratio crosses one at this A.
    sizes=[]
    for q in range(K+1):
        a=min(2048,q*(2048+K-q+1)//K)
        def product(x):
            return comb(K,q)*comb(x,q)*comb(2048-x+K-q,K-q)
        assert a==2048 or product(a+1)<=product(a)
        assert a==q or product(a-1)<=product(a)
        sizes.append((product(a),q,a))
    maximum,q,a=max(sizes)
    # Bernoulli lower bound on the interval fraction after integer rounding.
    assert maximum*(1<<29) < (1<<2039)*((1<<29)-2928*2488)
    assert (q,a)==(197,1026)


def digest(values,acc=2166136261):
    for v in values:
        acc=((acc^v)*16777619)&0xffffffff
    return acc


def stream_code(vec,a):
    # Generate the subset memberships first, then serialize dyadic intervals.
    q=sum(x<0 for x in vec)
    need=[q,q,K-q]
    left=[K,a,2048-a+K-q]
    low,high,quarter=0,2**31,2**29
    code=q
    cursor=9
    pending=0
    for x in vec:
        decisions=[(0,x<0)]+[(1 if x<0 else 2,False)]*(abs(x)-(x<0))+[(1 if x<0 else 2,True)]
        for i,hit in decisions:
            mid=low+(high-low)*need[i]//left[i]
            if hit:
                high=mid
                need[i]-=1
            else:
                low=mid
            left[i]-=1
            assert high>low
            while True:
                if low>=2*quarter or high<=2*quarter:
                    bit=int(low>=2*quarter)
                    base=bit*2*quarter
                    code|=(bit if bit else (2**pending-1)*2)<<cursor
                    cursor+=1+pending
                    pending=0
                elif low>=quarter and high<=3*quarter:
                    pending+=1
                    base=quarter
                else:
                    break
                low,high=2*(low-base),2*(high-base)
    assert cursor+pending<2048 and need==[0,0,0]
    return (code|(1<<cursor)).to_bytes(256,'little')


def fixtures(seed,kind):
    state=seed+31*kind
    def draw():
        nonlocal state
        state^=(state<<13)&0xffffffff
        state^=state>>17
        state^=(state<<5)&0xffffffff
        return state
    for b in range(2):
        xs=[draw()%1024 for _ in range(2048)]
        if kind==3:
            xs[:1024]=[(-1-i//2 if i%2 else i//2)%512+512*((i+b)%2) for i in range(16)]*64
        elif b:
            xs[512:1024]=[i^512 for i in xs[:512]]
        h=[0]*1024
        for i in xs:
            h[i]+=1
        walks=[]
        for r in range(1 if kind<2 else 16):
            ds=[1-2*b if kind==1 else 2*(draw()%2)-1 for _ in range(220)]
            if kind==3:
                ds[::16]=[1 if (r+b)%2 else -1]*14
            walks.append(ds)
        yield h,walks


def transfers(trace):
    tags=[]
    fills=0
    for x in trace:
        tag=x//16
        if tag not in tags:
            fills+=1
        else:
            tags.remove(tag)
        tags=([tag]+tags)[:2]
    return len(trace),(len(trace)+15)//16,fills


def oracle(seed,kind):
    expected={}
    sig=2166136261
    totals=[[0,0,0] for _ in NAMES]
    indices=[i for j in range(220) for i in (j,511-j)]
    eager=[x for i in range(512) for x in ([i,i+512] if i<220 or i>=292 else [i])]
    second=[x for i in indices for x in (i,i+512)]
    for b,(h,walks) in enumerate(fixtures(seed,kind)):
        for flip in (0,1):
            vec=[(1-2*flip)*(h[i+512]-h[i]) for i in indices]
            a=sum(h[flip*512:(flip+1)*512])
            rank=encode(vec,a,2048-a)
            assert decode(K,a,2048-a,rank)==tuple(vec)
            hashes=[digest(stream_code(vec,a)),digest(rank.to_bytes(256,'little'))]
            for line in (0,1):
                for z in ((2,) if flip else (0,1)):
                    for arm,code in zip((2,5),hashes):
                        expected[b,line,z,arm]=code
        trace=[list(range(512)) for _ in NAMES]
        trace[2]=eager+second
        trace[5]=eager
        seen=set()
        for ds in walks:
            p=0
            v=sum(h[:512])
            sig=digest([v],sig)
            for d in ds:
                e=p+min(d,0)
                i=e%512
                v+=d*(h[(e+512)%1024]-h[e%1024])
                p+=d
                sig=digest([v],sig)
                for arm in (0,1,3,4):
                    limit=65535 if arm==4 else 255 if arm==1 and -36<=e<36 else 15
                    if i not in seen:
                        if h[i]>=limit:
                            trace[arm].append(i)
                        trace[arm].append(i+512)
                    elif abs(h[i+512]-h[i])>limit//2:
                        trace[arm].extend([i,i+512])
                seen.add(i)
        for j,addresses in enumerate(trace):
            totals[j]=[x+y for x,y in zip(totals[j],transfers(addresses))]
    return sig,expected,totals


def parse(boot):
    seed=boot["seed"]
    bounds(boot["stack"])
    assert boot["ro"]<=61568
    lines=iter(boot["serial"].splitlines())
    assert next(lines)=="OK"
    for kind in range(4):
        sig,checks,totals=oracle(seed,kind)
        for _ in range(len(checks)):
            flag,k,b,line,z,arm,code=map(int,next(lines).split())
            assert (flag,k)==(99,kind)
            assert checks.pop((b,line,z,arm))==code,(seed,kind,b,line,z,arm)
        assert not checks
        for line in (0,1):
            for rate in RATES:
                row=list(map(int,next(lines).split()))
                assert len(row)==56 and row[:3]==[kind,line,rate]
                assert row[-5:]==[sig,0,0,0,0],(seed,kind,row[-5:],sig)
                block=[]
                for j in range(6):
                    hi,lo,wh,wl,sh,sl,n,g=row[3+8*j:11+8*j]
                    elapsed,wait,setup=(hi<<32)+lo,(wh<<32)+wl,(sh<<32)+sl
                    assert (n,g)==(totals[j][0],totals[j][1+line]),(n,g,totals[j])
                    assert elapsed>=g*16*rate and 0<setup<elapsed and 0<=wait<=elapsed
                    assert rate or not wait
                    block.append((elapsed,wait,setup,n,g))
                yield KINDS[kind],('pool','line')[line],rate,block
    assert list(lines)==['PASS']


def score():
    data=json.loads(RAW.read_text())
    assert all(sha(HERE/f)==h for f,h in data['sources'].items())
    assert [b['seed'] for b in data['boots']]==list(SEEDS)
    samples={}
    for boot in data['boots']:
        for name,port,rate,block in parse(boot):
            for start in (0,3):
                key=f'{NAMES[start+2]}-{port}-{name}'
                samples.setdefault(key,{0:[],4096:[]})[rate].append(block[start:start+3])
    rows,metrics={},{}
    for key in json.loads(PLAN.read_text())['holdouts']:
        start=0 if key.startswith('stream') else 3
        cap=624 if not start else 4240
        costs=dict(clean_bytes=cap,dirty_bits=0,readonly_bytes=max(b['ro'] for b in data['boots']))
        metrics[key]={}
        for rate,blocks in samples[key].items():
            assert len(blocks)==6
            ratios=[c[0]/min(a[0],b[0]) for a,b,c in blocks]
            packed=[c[0]/a[0] for a,b,c in blocks]
            med=median(ratios)
            margin=max(abs(v-med) for v in ratios)
            stats={}
            for j in range(3):
                ts,wait,setup,reads,grants=zip(*(b[j] for b in blocks))
                stats[NAMES[start+j]]=dict(ticks=median(ts)/2,setup=median(setup)/2,
                    remaining=median(t-s for t,s in zip(ts,setup))/2,reads=sum(reads)/12,
                    grants=sum(grants)/12,wait_fraction=median(w/t for w,t in zip(wait,ts)),
                    wins=sum(b[j][0]==min(x[0] for x in b) for b in blocks))
            metrics[key][rate]=dict(arms=stats,ratio=med,margin=margin,ratios=ratios,
                                    vs_packed=median(packed),packed_ratios=packed)
            print(key,rate,round(med,3),round(margin,3),'vs packed',round(median(packed),3))
            if rate:
                rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=med,costs=costs),
                               uncertainty=margin,valid=True,signal=1,noise=0)
    return dict(plan_sha256=sha(PLAN),trials=['stream','rank'],rows=rows),metrics


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"]):
        raise SystemExit("use python3 -B rank_guest.py --verify")
    precision()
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
                       replay="python3 -B "+str((HERE/"rank_guest.py").relative_to(LAB))+" --verify",
                       limits="Two fixed workspace caps. Six headless QEMU boots. Raw SHA256 "+sha(RAW)))
