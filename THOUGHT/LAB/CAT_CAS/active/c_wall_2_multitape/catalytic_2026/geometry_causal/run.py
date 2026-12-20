"""Require causal dependence before scoring the recursive B5 guest.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
admission = SimpleNamespace(**runpy.run_path(str(HERE/"admission.py")))
CLIMB = HERE.parent / "geometry_climb"
c = SimpleNamespace(**runpy.run_path(str(HERE/"contract.py")))
require = c.require
PROFILE = ["qemu-system-x86_64","-kernel",None,"-display","none","-serial","stdio",
           "-monitor","none","-no-reboot","-device","isa-debug-exit,iobase=0xf4,iosize=0x04"]
CAP = 61568


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


require(sha(CLIMB/"run.py")=="ca20082dce13cf595e21950f308583e5d0edd1682b924540af0797df621a73c0"
        and sha(CLIMB/"step.h")=="c7a30de1f3d8efcd2992fc9213a473c98612c8a929b65f7499bc3d86ed20e67f",
        "previous evaluator changed")
prev = SimpleNamespace(**runpy.run_path(str(CLIMB/"run.py")))
require(prev.PROFILE==PROFILE, "profile drift")


def schedule():
    for arm in c.ARMS:
        yield arm, -1
    for block in c.BLOCKS:
        for i in (0,1,3,2):
            yield c.ARMS[(block+i)%4], block


def prepare(work):
    require(prev.tree["prepare"](work)==PROFILE,"unexpected Lab profile")
    return prev.tables(work)


def kernel(work,data,arm,audit):
    obj=work/(arm+("-audit" if audit else "")+".o")
    if arm!="direct":
        (work/"fixed").mkdir(exist_ok=True)
        prev.generate(work,data,rank=0 if arm=="uniform" else 3,compact=True,
                      direct=5 if arm=="table" else 6)
    flags=prev.fixed["FLAGS"]+prev.fixed["includes"](work,True)
    subprocess.run([*flags,"-fstack-usage",f"-DDIRECT_ARM={int(arm=='direct')}",
                    f"-DAUDIT={int(audit)}","-c",HERE/"tree.c","-o",obj],check=True)
    usage={}
    for row in obj.with_suffix(".su").read_text().splitlines():
        func,n,kind=row.split("\t")
        require(kind=="static" or kind=="dynamic,bounded","unbounded stack")
        usage[func.split(":")[-1]]=int(n)
    sizes=subprocess.check_output(["size","-A",obj],text=True)
    sections={r.split()[0]:int(r.split()[1]) for r in sizes.splitlines() if r.startswith(".")}
    require(sections.get(".rodata",0)==dict(direct=0,uniform=42752,split=45824,table=56064)[arm],
            "wrong object data size")
    if not audit:
        require(sections[".data"]==sections[".bss"]==0,"unexpected state")
    return obj,dict(sha=sha(obj),sections=sections,stack=usage)


def image(work,obj,arm,block):
    name=f"{arm}-{block}"
    elf=work/(name+".elf")
    flags=prev.fixed["FLAGS"]+prev.fixed["includes"](work,True)
    subprocess.run([*flags,"-nostdlib","-no-pie",f"-DAUDIT={int(block<0)}",
                    f"-DSTART={(c.SEEDS.start-65)//4+max(block,0)}",f"-DCOUNT={8 if block<0 else 1}",
                    "-T",work/"mb_link.ld",work/"mb_entry.S",obj,HERE/"guest.c","-o",elf],check=True)
    sizes=prev.fixed["sections"](elf)
    seg=subprocess.check_output(["readelf","-lW",elf],text=True)
    loads=[s.split() for s in seg.splitlines() if s.strip().startswith("LOAD ")]
    require(loads and "RWE" not in seg and
            all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads),"guest bounds")
    const=[r for r in loads if "W" not in "".join(r[6:-1])]
    start=min(int(r[2],16) for r in const)&~4095
    end=max(int(r[2],16)+int(r[5],16) for r in const)
    span=((end+4095)&~4095)-start
    require(span<=CAP,"page-rounded read-only cap")
    return elf,dict(loaded=prev.geometry["loaded_digest"](elf),span=span,rodata=sizes[".rodata"])


def boot(work,elf):
    cmd=PROFILE.copy()
    cmd[2]=str(elf)
    start=time.monotonic()
    result=subprocess.run(["nice","-n","10","ionice","-c","3",*cmd],cwd=work,
                          stdin=subprocess.DEVNULL,capture_output=True,timeout=45,text=True)
    elapsed=round(time.monotonic()-start,6)
    require(result.returncode==1 and not result.stderr and result.stdout.endswith("PASS\n"),
            f"guest failed {result.returncode} {result.stderr[-120:]} {result.stdout[-120:]}")
    return result.stdout,elapsed

def reference(seed,h,family):
    # The host computes the transition bottom up. Hash the same postorder
    # operands and answers as the separate observer build.
    rows=c.layers(seed,h,family)
    admission.check_tree(c,rows,family)
    sig=2166136261
    def walk(level,i):
        nonlocal sig
        if not level:
            return
        walk(level-1,2*i)
        walk(level-1,2*i+1)
        row=rows[level-1]
        x=c.argument(row[2*i],row[2*i+1],family)
        sig=(((sig^x)*16777619 ^ rows[level][i])*16777619)&0xffffffff
    walk(h,0)
    v=(seed*0x9e3779b9 ^ h*0x85ebca6b)&0xffffffff
    for _ in range((1<<h)+2):
        v=prev.sequence["step"](v)
    return sig,v&c.FULL


def fixtures(block):
    for seed in c.SEEDS:
        if block>=0 and (seed-c.SEEDS.start)//4!=block:
            continue
        for j in range(6):
            i=(j+seed)%6
            yield seed,c.HEIGHTS[i%3],i//3


def validate(log,block,expected,refs):
    lines=iter(log.splitlines())
    samples={}
    for key in fixtures(block):
        seed,h,family=key
        answers=expected[key]
        digest,reg=refs[key]
        if block<0:
            row=next(lines,"").split()
            require(row and row[0]=="A" and list(map(int,row[1:]))==
                    [*key,answers[0],digest,*answers[1:]],"clamp, trace or root mismatch")
        else:
            for k in range(3):
                which=(k+seed)%3
                r=(0,c.FULL,reg)[which]
                for rep in range(3):
                    row=next(lines,"").split()
                    require(len(row)==9 and row[0]=="T" and list(map(int,row[1:-1]))==
                            [*key,which,r,rep,answers[0]],"timing fixture or root mismatch")
                    ticks=int(row[-1])
                    require(0<ticks<=0xffffffff,"bad timer")
                    samples[seed,h,family,which,rep]=ticks
    require(list(lines)==["PASS"],"incomplete receipt")
    return samples


def qualified():
    stats,expected=c.qualify_all(c.SEEDS)
    for answers in expected.values():
        admission.check_contrasts(c,answers)
    admission.negative_controls(c,stats["cover-6"],expected[c.SEEDS.start,6,0])
    refs={k:reference(*k) for k in expected}
    require(len(expected)==192,"coverage changed")
    return stats,expected,refs


def experiment(work,data):
    stats,expected,refs=qualified()
    folder=work/"evidence"
    folder.mkdir()
    objects={}
    runs=[]
    for arm,block in schedule():
        # All four independent intervention builds must validate before
        # compiling or timing any performance arm.
        key=arm+("-audit" if block<0 else "")
        if key not in objects:
            objects[key]=kernel(work,data,arm,block<0)
        obj,info=objects[key]
        elf,meta=image(work,obj,arm,block)
        log,elapsed=boot(work,elf)
        path=folder/(elf.stem+".txt")
        path.write_text(log)
        validate(log,block,expected,refs)
        print(key,block,elapsed,flush=True)
        runs.append(dict(arm=arm,block=block,elapsed=elapsed,serial=sha(path),**meta))
    env=dict(first_seed=c.SEEDS.start,admission=sha(HERE/"admission.py"),
             runs=runs,objects={k:v[1] for k,v in objects.items()},profile=PROFILE,
             compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
             qemu=subprocess.check_output(["nice","-n","10","ionice","-c","3",PROFILE[0],"--version"],
                                          text=True).splitlines()[0],
             affinity=sorted(os.sched_getaffinity(0)),
             sources={n:sha(HERE/n) for n in ["tree.c","guest.c","contract.py"]})
    (folder/"environment.json").write_text(json.dumps(env,sort_keys=True,indent=2)+"\n")
    return folder

def compare(samples):
    med=statistics.median
    result={}
    for fam,name in enumerate(c.FAMILIES):
        for h in c.HEIGHTS:
            nodes=((1<<h)-1)*(1<<(11-h))
            keys=[k for k in samples["direct"] if k[1:3]==(h,fam)]
            require(len(keys)==288 and all(set(a)==set(samples["direct"]) for a in samples.values()),
                    "missing pairs")
            ticks={arm:round(med(samples[arm][k] for k in keys)/nodes,3) for arm in c.ARMS}
            ratios={}
            for old,new in (("uniform","split"),("uniform","table"),("split","table"),
                            ("table","direct"),("split","direct"),("uniform","direct")):
                blocks=[med(samples[old][k]/samples[new][k] for k in keys
                            if (k[0]-c.SEEDS.start)//4==block) for block in c.BLOCKS]
                ratios[old+"_over_"+new]=dict(median=round(med(blocks),5),
                    blocks=[round(v,5) for v in blocks],wins=sum(x>1 for x in blocks))
            result[f"{name}-{h}"]=dict(ticks=ticks,ratios=ratios)
    return result


def decision(comparisons,objects):
    # The external score is always relative to the ordinary recursive code.
    # An internal speedup cannot satisfy this condition.
    require(set(comparisons)=={f"{n}-{h}" for n in c.FAMILIES for h in c.HEIGHTS},
            "incomplete strata")
    def won(key,reverse=False):
        for row in comparisons.values():
            values=row["ratios"][key]["blocks"]
            require(len(values)==len(c.BLOCKS) and all(x>0 for x in values),"missing block")
            if reverse:
                values=[1/x for x in values]
            if statistics.median(values)<=1 or sum(x>1 for x in values)<6:
                return False
        return True
    geometry=won("uniform_over_split") and all(
        r["ratios"]["uniform_over_split"]["median"]>=c.GEOMETRY_GAIN
        for r in comparisons.values())
    gains=[arm for arm in c.ARMS[1:] if won(arm+"_over_direct",True)]
    direct_dominates=all(won(a+"_over_direct") for a in c.ARMS[1:])
    frames={a:objects[a]["stack"]["visit"] for a in c.ARMS}
    savings=[a for a in c.ARMS[1:] if frames[a]<frames["direct"]]
    if direct_dominates and not savings:
        status="STOP_LOCAL_TUNING"
    elif gains or savings:
        status="REVIEW_TRADEOFFS"
    else:
        status="INCONCLUSIVE"
    return dict(status=status,internal_geometry_gain=geometry,faster_than_direct=gains,
                smaller_recursive_frame=savings,visit_bytes=frames)


def report(folder,work=None):
    stats,expected,refs=qualified()
    env=json.loads((folder/"environment.json").read_text())
    sources={n:sha(HERE/n) for n in ["tree.c","guest.c","contract.py"]}
    if "first_seed" not in env:
        # Original host model before the lint fix (remove caching) and
        # explicit cohort argument. Keep the actual collected digest intact.
        require(c.SEEDS.start==65 and sources["contract.py"]==
                "4c0798976059f436c8e0722fc51f41761e91d6a6346afa09951f9de47893338e",
                "original replay requires the checked host revision")
        require(env["sources"]["contract.py"]==
                "6b1cd7efaf77e4133f403725b6924b1a83b741a38ea200d91d1db77e7ecab510",
                "wrong original contract receipt")
    else:
        require(env["first_seed"]==c.SEEDS.start and env["admission"]==sha(HERE/"admission.py"),
                "cohort or admission drift")
        require(sources["contract.py"]==env["sources"]["contract.py"],"contract changed")
    require(env["profile"]==PROFILE and all(sources[n]==env["sources"][n] for n in ("tree.c","guest.c")),
            "profile or guest source drift")
    require([(r["arm"],r["block"]) for r in env["runs"]]==list(schedule()),"schedule")
    samples={a:{} for a in c.ARMS}
    wall={a:[] for a in c.ARMS}
    objects=env["objects"]
    built={}
    if work is not None:
        data=prepare(work)
    for r in env["runs"]:
        arm,block=r["arm"],r["block"]
        key=arm+("-audit" if block<0 else "")
        info=objects[key]
        require(0<r["rodata"]<=r["span"]<=CAP and r["elapsed"]>0,"image or time")
        if block>=0:
            sec=info["sections"]
            require(sec[".data"]==sec[".bss"]==0 and sec.get(".rodata",0)+6==r["rodata"],
                    "state or budget")
            wall[arm].append(r["elapsed"])
        if work is not None:
            if key not in built:
                obj,actual=kernel(work,data,arm,block<0)
                require(actual==info,"kernel object mismatch")
                built[key]=obj
            _,meta=image(work,built[key],arm,block)
            require(all(r[k]==v for k,v in meta.items()),"image mismatch")
        path=folder/f"{arm}-{block}.txt"
        require(sha(path)==r["serial"],"altered guest receipt")
        samples[arm].update(validate(path.read_text(),block,expected,refs))
    comparisons=compare(samples)
    summary=dict(causal=stats,comparisons=comparisons,decision=decision(comparisons,objects),
                 launch_seconds={a:statistics.median(v) for a,v in wall.items()})
    return json.dumps(summary,sort_keys=True,indent=2)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true",help="check the saved receipts offline")
    mode.add_argument("--rebuild-check",action="store_true",help="also recompile every guest offline")
    parser.add_argument("--scratch",type=Path,default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu",type=int)
    parser.add_argument("--cohort",type=int,default=0,help="disjoint block of 32 seed numbers")
    args=parser.parse_args()
    if not 0<=args.cohort<=100000:
        parser.error("invalid cohort")
    start=65+32*args.cohort
    c.SEEDS=range(start,start+32)
    folder=HERE if args.cohort==0 else HERE/f"cohort{args.cohort}"
    if args.verify:
        summary=report(folder)
    else:
        if not __debug__ or not args.scratch or not args.scratch.is_dir():
            parser.error("provide managed disk scratch and enable assertions")
        root=args.scratch.resolve()
        fs=subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",root],text=True).strip()
        require(fs in ("ext4","xfs","btrfs") and re.fullmatch(r"[a-zA-Z0-9_./ -]+",str(root)),
                "managed disk scratch required")
        work=Path(tempfile.mkdtemp(prefix="causal-",dir=root))
        os.environ.update(TMPDIR=str(work),TMP=str(work),TEMP=str(work))
        if args.cpu is not None:
            os.sched_setaffinity(0,{args.cpu})
        print(work,flush=True)
        if args.rebuild_check:
            summary=report(folder,work)
        else:
            folder=experiment(work,prepare(work))
            summary=report(folder)
            (folder/"results.json").write_text(summary)
    require(summary==(folder/"results.json").read_text(),"results mismatch")
    print(folder)
    print(json.loads(summary)["decision"])


if __name__=="__main__":
    main()
