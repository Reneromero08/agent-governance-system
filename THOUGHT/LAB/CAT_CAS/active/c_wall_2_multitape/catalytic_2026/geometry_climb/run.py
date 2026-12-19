"""Hillclimb fixed-work readouts inside the 17-bit recursive guest.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, faster fixed-work B5 under a 61568-byte static data cap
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

HERE=Path(__file__).resolve().parent
FIX=HERE.parent/"geometry_fixed"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


PINS={"run.py":"9e2809ffc120b368fb270ec30c55248253385f08630fcf4a230ab66176cf5089",
      "degree.h":"d8e708576543d2667e6fc1cf629a787c987331f8044c0d46f613b558741c343b",
      "bench.c":"828cd98d116e7f99b087c051c2a54d6fe7bdf2c1041b4dd23d427b1db813c7fb",
      "truth.c":"cb7c164efb67211be86cd0058356ae4e26b2c3cfee1eeb8de87cc5b38471576f"}
for name,digest in PINS.items():
    require(sha(FIX/name)==digest,"fixed source changed: "+name)
fixed=runpy.run_path(str(FIX/"run.py"))
tree,geometry,sequence,host=fixed["sources"]()
CAP=fixed["CAP"]
BASE_SHA="b0606ebac6fd05a0e6f088766525a57ae1c2e574d8dda42ff5c1447f77fc2f51"


def array(text,name):
    raw=text.split(" "+name+"[",1)[1].split("=",1)[1].split(";",1)[0]
    return json.loads(raw.replace(",\n}","}").replace("{","[").replace("}","]"))


def tables(work):
    fixed["degree_tables"](work,True)
    src=(work/"degree.inc").read_text()
    data={k:array(src,k) for k in ["shared_high","shared_low","from_high","from_low"]}
    src=(work/"fixed.inc").read_text()
    for k in ["bits","shifts","mix6","mix9"]:
        data[k]=array(src,k)
    # The small bit permutations in step.h come directly from these rows.
    _,_,fwd,inv=geometry["read_tables"](work)
    for k,mat in enumerate([m for pair in zip(fwd,inv) for m in pair][:6]):
        n,d=[(17,0),(17,0),(10,5),(10,5),(15,5),(15,10)][k]
        require(mat==[1<<((b+d)%n if b<n else b) for b in range(17)],"permutation")
    return data


def factor(raw,width,rank):
    # Eliminate truth rows over GF(2). Store the coordinates of each row
    # in a 64-bit word, and the corresponding column of the basis opposite.
    data=bytes(raw)
    n=1<<(width-3)
    rows=[int.from_bytes(data[j:j+n],"little") for j in range(0,len(data),n)]
    basis=[]
    pivots={}
    coords=[]
    for row in rows:
        x,mask=row,0
        while x:
            k=x.bit_length()
            if k not in pivots:
                pivots[k]=len(basis)
                basis.append(x)
            i=pivots[k]
            x^=basis[i]
            mask^=1<<i
        coords.append(mask)
    require(len(basis)==rank<=64,"slot rank changed")
    columns=[sum(((x>>i)&1)<<j for j,x in enumerate(basis))
             for i in range(1<<width)]
    def words(vals):
        return [(v&0xffffffff,v>>32) for v in vals]
    a,b=(columns,coords) if width==8 else (coords,columns)
    return words(a),words(b)


def generate(work,data,direct=6,wide=False,split=True,rank=0,extra=-1,compact=False,pad=False):
    if rank:
        data=dict(data,from_high=data["from_high"][:],from_low=data["from_low"][:])
        for j in range(1,rank+1):
            high,low=factor(data["bits"][j],10-j,52 if j==1 else 63)
            data["from_high"][j],data["from_low"][j]=high,low
    require(0<=direct<=6 and (direct==6 or not wide),"unsupported layout")
    keep=[i for i in range(6) if i!=direct]
    if rank==3:
        require(direct!=3,"duplicate slot")
        keep.remove(3)
    fmt=host["array"]
    m=data["mix9" if wide else "mix6"][6:]
    with (work/"packed.inc").open("w") as out:
        print("#ifdef OBSERVE\n#define PAGE\n#else\n#define PAGE __attribute__((aligned(4096)))\n#endif",file=out)
        def emit(name,dims,rows,align=False):
            attr="PAGE " if align else ""
            print(f"static const U {attr}{name}{dims}={fmt(rows)};",file=out)
        print(f"#define DIRECT {direct}\n#define WIDE {int(wide)}\n#define SPLIT {int(split)}",file=out)
        if rank or extra>=0:
            print(f"#define RANKED {rank}\n#define EXTRA {extra}",file=out)
        if extra>=0:
            emit("wider","[768]",data["mix9"][6+extra])
            m=m[:extra]+m[extra+1:]
        emit("matrix",f"[{len(m)}][{len(m[0])}]",m)
        if rank==3:
            emit("hi3","[1024][2]",data["from_high"][3])
            emit("lo3","[128][2]",data["from_low"][3])
        if compact:
            require(data["shifts"][:3]==[[v<<(5*j) for v in range(32)] for j in range(3)],"shift")
            print("#define SIMPLE 1",file=out)
            emit("shifts","[2][32]",data["shifts"][3:])
        else:
            emit("shifts","[5][32]",data["shifts"])
        if pad:
            print("static const U unused[2560] __attribute__((used))={0};",file=out)
        if direct!=6:
            raw=bytes(data["bits"][direct])
            require(len(raw)==16384,"truth size")
            emit("bits","[4096]",[int.from_bytes(raw[i:i+4],"little") for i in range(0,len(raw),4)])
        for side,n in [("high",256),("low",512)]:
            key="shared_"+side
            emit(key,f"[{n}]",data[key])
            key="from_"+side
            emit(key,f"[{len(keep)}][{n}][2]",[data[key][j] for j in keep],side=="low")
    step=(HERE/"step.h").read_text()
    (work/"fixed/step.inc").write_text(step)
    src=(fixed["T"]/"tree.c").read_text()
    src=src.replace('return step17(t,x,y);','audit_begin(t,x); return step17(t,x,y);')
    (work/"fixed/audit-tree.inc").write_text('#pragma GCC optimize ("Os")\n#define OBSERVE\n'+src)


def build(work,data,label,ix=None):
    fixed["prepare_fixed"](work)
    if label!="base":
        generate(work,data,**PLANS[label])
    obj=fixed["kernel"](work,True)
    if label=="base":
        require(obj["sha256"]==BASE_SHA,"old fixed kernel changed")
    else:
        obj["tables"]=sha(work/"packed.inc")
    if ix==0:
        # The truth-only guest has a different section order. Pack its data
        # after compiling the timed object, without the optional page alignment.
        table=work/"packed.inc"
        table.write_text(table.read_text().replace("PAGE from_low","from_low"))
    return obj


PLANS={"base":{}, "light":{"split":False}, "split":{}, "wide":{"wide":True},
       **{f"slot{j}":{"direct":j} for j in range(6)}}

PROFILE=json.loads((FIX/"environment.json").read_text())["profile"]
LABELS=fixed["LABELS"]


def cases(path,seed):
    return fixed["parse"](path,2*seed,tree,sequence)


def run_one(work,data,folder,label,ix):
    obj=build(work,data,label,ix)
    record=fixed["boot"](work,PROFILE,ix)
    path=folder/f"{label}-{ix}.txt"
    with path.open("xb") as out:
        out.write((work/f"boot-{ix}.txt").read_bytes())
    if ix==0:
        fixed["check_truth"](path,work)
        require(fixed["sha"](path)==fixed["TRUTH_HASH"],"truth stream mismatch")
    if ix==1:
        require(path.read_bytes()==(FIX/"final-1.txt").read_bytes(),"audit mismatch")
    if ix>=2:
        cases(path,ix//2)
    return dict(label=label,object=obj,**record)


def batch(work,folder,title,order):
    data=tables(work)
    results=[]
    for label,ix in order:
        row=run_one(work,data,folder,label,ix)
        results.append(row)
        (folder/f"{title}.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")


def pilot():
    labels=list(PLANS)[:10]
    for seed,order in [(13,labels),(14,labels[::-1]),(15,labels[5:]+labels[:5])]:
        for label in order:
            yield label,2*seed

ROUND2={"short":{"rank":2}, "one":{"rank":1,"direct":0},
        **{f"rank{j}":{"rank":2,"direct":j} for j in (0,3,4,5)},
        **{f"mix{i}":{"rank":2,"direct":0,"extra":i} for i in range(4)}}
PLANS.update(ROUND2)


def refine():
    labels=["base","slot0",*ROUND2]
    for seed,order in [(16,labels),(17,labels[::-1]),(18,labels[6:]+labels[:6])]:
        for label in order:
            yield label,2*seed

ROUND3={**{f"three{j}":{"rank":3,"direct":j,"compact":True} for j in (0,4,5,6)},
        **{f"two{j}":{"rank":2,"direct":j,"compact":True} for j in (0,3,5,6)},
        **{f"full{j}":{"rank":2,"direct":j,"extra":2,"compact":True} for j in (0,3,5)}}
PLANS.update(ROUND3)


def tune():
    labels=["base","rank3","mix2",*ROUND3]
    for seed,order in [(19,labels),(20,labels[::-1]),(21,labels[7:]+labels[:7])]:
        for label in order:
            yield label,2*seed

WIN="three5"
PLANS["pad"]=dict(PLANS["three6"],pad=True)
ARMS=["base","three6","pad",WIN]
SEEDS=range(22,34)
# Before validation, require a gain on both workloads, with bounded density spread.
TARGETS=dict(base=1.05,three6=1.0,pad=1.0)
LIMITS=dict(high_span=1.05,low_span=1.05,total_span=1.05,grid_span=1.10)


def held():
    for label in [WIN,"three6"]:
        yield label,0
        yield label,1
    # Balance order and first-order carryover using a Williams design.
    for n,seed in enumerate(SEEDS):
        for i in (0,1,3,2):
            yield ARMS[(n+i)%4],2*seed

SWEEP="PASS SWEEP 393216\n"


def sweep(work,launch):
    obj=build(work,tables(work),WIN)
    elf=work/"sweep.elf"
    subprocess.run([*fixed["FLAGS"],*fixed["includes"](work,True),"-nostdlib","-no-pie",
                    "-T",work/"mb_link.ld",work/"mb_entry.S",work/"tree-fixed.o",HERE/"sweep.c",
                    "-o",elf],check=True)
    sizes=fixed["sections"](elf)
    segments=subprocess.check_output(["readelf","-lW",elf],text=True)
    loads=[s.split() for s in segments.splitlines() if s.strip().startswith("LOAD ")]
    require(loads and "RWE" not in segments and
            all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads),"sweep image bounds")
    const=[r for r in loads if "W" not in "".join(r[6:-1])]
    start=min(int(r[2],16) for r in const)&~4095
    end=max(int(r[2],16)+int(r[5],16) for r in const)
    span=((end+4095)&~4095)-start
    require(span<=CAP,"sweep footprint")
    record=dict(object=obj,loaded=geometry["loaded_digest"](elf),sections=sizes,pages_bytes=span)
    if launch:
        require(PROFILE==["qemu-system-x86_64","-kernel",None,"-display","none","-serial","stdio",
                          "-monitor","none","-no-reboot","-device","isa-debug-exit,iobase=0xf4,iosize=0x04"],
                "profile mismatch")
        command=PROFILE.copy()
        command[2]=str(elf)
        proc=subprocess.run(["nice","-n","10","ionice","-c","3",*command],cwd=work,
                            stdin=subprocess.DEVNULL,capture_output=True,timeout=25,text=True)
        require(proc.returncode==1 and not proc.stderr and proc.stdout==SWEEP,"gate sweep failed")
        record.update(serial=proc.stdout,status=proc.returncode)
    return record

def paired(data,summary):
    med=statistics.median
    final={}
    for k,case in enumerate(LABELS):
        cur=summary[WIN][case]
        passed=all(cur[key]<=bound for key,bound in LIMITS.items())
        comparisons={}
        for label,minimum in TARGETS.items():
            gains=[]
            for seed in SEEDS:
                a,b=data[label][seed],data[WIN][seed]
                gains.append(med(x/y for j in range(90*k,90*k+90)
                                 for x,y in zip(a[j],b[j],strict=True)))
            grid=[a/b for a,b in zip(summary[label][case]["grid"],cur["grid"],strict=True)]
            comparisons[label]=dict(gains=[round(x,6) for x in gains],median=round(med(gains),6),
                                    seed_wins=sum(g>1 for g in gains),grid_wins=sum(g>1 for g in grid),
                                    grid_min=round(min(grid),6),grid_max=round(max(grid),6))
            passed &= med(gains)>minimum
        final[case]=dict(passed=passed,vs=comparisons)
    return final


def summarize(data,wall):
    summary={}
    for label,runs in data.items():
        metrics={case:fixed["summarize"](list(runs.values()),k) for k,case in enumerate(LABELS)}
        metrics["wall_s"]=round(statistics.median(wall[label]),6)
        summary[label]=metrics
    return summary


STAGES=dict(pilot=pilot,refine=refine,tune=tune,held=held)


def linked_kernel(elf):
    # Compare the relocated kernel (including local calls) and all constant
    # bytes independently of the surrounding serial/test harness.
    names=subprocess.check_output(["nm","-S",elf],text=True)
    symbols={parts[3]:int(parts[0],16) for parts in map(str.split,names.splitlines())
             if len(parts)==4}
    raw=elf.read_bytes()
    segments=subprocess.check_output(["readelf","-lW",elf],text=True)
    loads=[s.split() for s in segments.splitlines() if s.strip().startswith("LOAD ")]
    def region(name,n):
        addr=symbols[name]
        for r in loads:
            pos=addr-int(r[2],16)
            if 0<=pos<=int(r[4],16)-n:
                start=int(r[1],16)+pos
                return hashlib.sha256(raw[start:start+n]).hexdigest()
        raise ValueError("kernel region outside file")
    return region("transpose",1611),region("from_low",56064)


def rebuild(work,env):
    data=tables(work)
    grouped={}
    for stage in env["stages"].values():
        for r in stage:
            grouped.setdefault(r["label"],[]).append(r)
    count=0
    timed=[]
    for label,rows in grouped.items():
        obj=build(work,data,label)
        for row in rows:
            ix=row["index"]
            require(obj==row["object"],f"object differs for {label}")
            if ix==0:
                build(work,data,label,ix)
            elf,sizes,ro=fixed["build_image"](work,ix)
            require(geometry["loaded_digest"](elf)==row["loaded"] and
                    ro==row["read_only_load"] and sizes[".rodata"]==row["rodata"],
                    f"linked image differs for {label} {ix}")
            if label==WIN and ix>=2:
                timed.append(linked_kernel(elf))
            if ix==0:
                build(work,data,label)
            count+=1
    sw=sweep(work,False)
    require(dict(sw,serial=SWEEP,status=1)==env["sweep"],"sweep digest")
    target=linked_kernel(work/"sweep.elf")
    require(len(timed)==len(SEEDS)+3,"expected three tuning and twelve validation images")
    require(all(k==target for k in timed),"linked kernel drift")
    print(count+1,"guest images reproduced. Timed and swept kernel hashes",*target)


def environment(folder):
    return dict(stages={name:json.loads((folder/f"{name}.json").read_text()) for name in STAGES},
                sweep=json.loads((folder/"sweep.json").read_text()),profile=PROFILE,
                sources={n:sha(HERE/n) for n in ["step.h","sweep.c"]},
                compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
                qemu=subprocess.check_output(["nice","-n","10","ionice","-c","3",PROFILE[0],"--version"],
                                             text=True).splitlines()[0],
                affinity=sorted(os.sched_getaffinity(0)))


class Serial:
    def __init__(self,text):
        self.text=text

    def read_text(self):
        return self.text


def report(folder,work=None):
    env=json.loads((folder/"environment.json").read_text())
    require(env["profile"]==PROFILE and env["sources"]=={n:sha(HERE/n) for n in ["step.h","sweep.c"]},
            "profile or source mismatch")
    require(set(env["stages"])==set(STAGES),"missing stage")
    objects={}
    result={}
    for stage,order in STAGES.items():
        meta=env["stages"][stage]
        require([(r["label"],r["index"]) for r in meta]==list(order()),"trial order")
        raw=(folder/f"{stage}.txt").read_text().split(">>> ")
        require(raw[0]=="" and len(raw)==len(meta)+1,"log length")
        data,wall={},{}
        for row,entry in zip(meta,raw[1:],strict=True):
            label,ix=row["label"],row["index"]
            header,log=entry.split("\n",1)
            require(header==f"{label} {ix}" and hashlib.sha256(log.encode()).hexdigest()==row["serial"]
                    and row["status"]==1 and row["elapsed"]>0,"changed receipt")
            obj=row["object"]
            require(objects.setdefault(label,obj)==obj,"object drift")
            sizes=obj["sections"]
            require(sizes[".data"]==sizes[".bss"]==0 and 0<sizes[".rodata"]<=CAP
                    and 0<row["rodata"]<=row["read_only_load"]<=CAP,"budget")
            if ix==0:
                require(row["serial"]==fixed["TRUTH_HASH"],"truth stream")
                if work is not None:
                    fixed["check_truth"](Serial(log),work)
            elif ix==1:
                require(log==("BEGIN AUDIT\nPASS AUDIT 11308 1023 512 6138 10240 "
                              +sequence["tape_digest"]()+"\n"),"audit")
            else:
                require(row["rodata"]==sizes[".rodata"],"linked table size mismatch")
                data.setdefault(label,{})[ix//2]=cases(Serial(log),ix//2)
                wall.setdefault(label,[]).append(row["elapsed"])
        sm=summarize(data,wall)
        if stage=="held":
            result["paired"]=paired(data,sm)
        else:
            for arm in sm.values():
                for case in LABELS:
                    for key in ("grid","high","low","total"):
                        del arm[case][key]
        result[stage]=sm
    sw=env["sweep"]
    require(sw["serial"]==SWEEP and sw["object"]==objects[WIN] and sw["status"]==1
            and sw["pages_bytes"]<=CAP,"timed object sweep")
    require(objects["base"]["sha256"]==BASE_SHA,"fixed baseline")
    result["rodata"]={k:v["sections"][".rodata"] for k,v in objects.items()}
    require([result["rodata"][k] for k in ARMS]==[46976,45824,56064,56064],"control sizes")
    return json.dumps(result,indent=2,sort_keys=True)+"\n"


def collect(folder,dest):
    env=environment(folder)
    dest.mkdir()
    for name,rows in env["stages"].items():
        with (dest/f"{name}.txt").open("x") as out:
            for r in rows:
                label,ix=r["label"],r["index"]
                out.write(f">>> {label} {ix}\n")
                out.write((folder/f"{label}-{ix}.txt").read_text())
    (dest/"environment.json").write_text(json.dumps(env,indent=2,sort_keys=True)+"\n")
    (dest/"results.json").write_text(report(dest))


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true",help="validate saved serial logs offline")
    group.add_argument("--rebuild-check",action="store_true",help="rebuild every recorded load image offline")
    group.add_argument("--build-only",action="store_true",help="build the winning freestanding object")
    parser.add_argument("--scratch",type=Path,default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu",type=int)
    args=parser.parse_args()
    if args.verify:
        require(report(HERE)==(HERE/"results.json").read_text(),"saved results differ")
        print("Verified all 161 QEMU receipts and derived measurements")
        return
    if not __debug__ or not args.scratch or not args.scratch.is_dir():
        parser.error("provide managed disk scratch and enable Python assertions")
    root=args.scratch.resolve()
    fs=subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",root],text=True).strip()
    require(fs in ("ext4","xfs","btrfs") and re.fullmatch(r"[a-zA-Z0-9_./ -]+",str(root)),
            "expected managed disk scratch")
    work=Path(tempfile.mkdtemp(prefix="climb-",dir=root))
    os.environ.update(TMPDIR=str(work),TMP=str(work),TEMP=str(work))
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    print(work,flush=True)
    require(tree["prepare"](work)==PROFILE,"profile changed")
    if args.build_only:
        print(build(work,tables(work),WIN))
        print(work/"tree-fixed.o")
    elif args.rebuild_check:
        require(report(HERE,work)==(HERE/"results.json").read_text(),"saved results differ")
        rebuild(work,json.loads((HERE/"environment.json").read_text()))
    else:
        logs=work/"measure"
        logs.mkdir()
        for title,order in STAGES.items():
            batch(work,logs,title,order())
        (logs/"sweep.json").write_text(json.dumps(sweep(work,True)))
        dest=work/"evidence"
        collect(logs,dest)
        results=json.loads((dest/"results.json").read_text())
        print(dest)
        for case,result in results["paired"].items():
            print(case,result["passed"],result["vs"]["base"]["median"])
        require(all(v["passed"] for v in results["paired"].values()),"performance threshold missed")


if __name__=="__main__":
    main()
