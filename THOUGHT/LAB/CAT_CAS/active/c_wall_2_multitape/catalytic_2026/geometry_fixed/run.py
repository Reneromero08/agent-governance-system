"""Factor the six B5 readouts and verify fixed-work recursive evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-work B5 under a 61568-byte static data cap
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

HERE = Path(__file__).resolve().parent
T = HERE.parent / "geometry_tree"
G = HERE.parent / "geometry_17"
CAP = 61568
PINS = {
    "run.py":"4cec80e197f0d4b4c118525b322b905d07632b74343fec503c8082475d37548a",
    "tree.c":"ba0f2189bf62e37d1d47a9a5a0a7097f486b0fc632613f5b946ce27279078e2d",
    "tree.h":"249340f36b37e86e22f5ae66480b5db7aa7ca080da2dcd088ce76f04b9cd0e78",
    "audit.c":"86c6e0ab0fb6af6e5c4d2de816886e4a215c293b17100ed4d863d59a4160f926",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sources():
    for file,digest in PINS.items():
        require(sha(T/file)==digest, "source changed: "+file)
    t=runpy.run_path(str(T/"run.py"))
    return t,*t["sources"]()


def degree_tables(work,aligned):
    _,g,_,host=sources()
    polys,*_=g["read_tables"](work)
    hm=[v for v in range(256) if v.bit_count()<=2]
    lm=[v for v in range(512) if v.bit_count()<=2]
    require((len(hm),len(lm))==(37,46), "degree split")

    def flags(masks,n):
        return [sum(1<<i for i,m in enumerate(masks) if v&m==m) for v in range(n)]

    def coefficient_values(coeff,width):
        # Coefficient i gets bit i of each word. Evaluate in parallel
        # by a subset transform in the remaining coordinates.
        out=[0]*(1<<width)
        for i,terms in enumerate(coeff):
            for m in terms:
                out[m]^=1<<i
        for bit in range(width):
            for v in range(len(out)):
                if v&(1<<bit):
                    out[v]^=out[v^(1<<bit)]
        return out

    hf,lf=flags(hm,256),flags(lm,512)
    # H degree <= 2 gets priority. Otherwise degree <= 5 forces L degree <= 2.
    # The tail word stores H indicators at 0..4 and L indicators at 5..18
    # on opposite sides of the dot product, paired with evaluated functions.
    high,low=[],[]
    for poly in polys:
        hc,lc=[[] for _ in hm],[[] for _ in lm]
        for m in poly:
            h,l=divmod(m,512)
            require(m.bit_count()<=5 and h<256,"degree or width changed")
            if h in hm:
                hc[hm.index(h)].append(l)
            else:
                lc[lm.index(l)].append(h)
        ah=coefficient_values(lc,8)
        bl=coefficient_values(hc,9)
        high.append([(a&0xffffffff, (u>>32)|((a>>32)<<5)) for a,u in zip(ah,hf)])
        low.append([(b&0xffffffff, (b>>32)|((v>>32)<<5)) for b,v in zip(bl,lf)])
    fmt=host["array"]
    with (work/"degree.inc").open("w") as out:
        for name,dim,data in [("shared_high","[256]",[x&0xffffffff for x in hf]),
                              ("shared_low","[512]",[x&0xffffffff for x in lf]),
                              ("from_high","[6][256][2]",high),("from_low","[6][512][2]",low)]:
            align="__attribute__((aligned(4096))) " if aligned and name=="from_low" else ""
            print(f"static const U {align}{name}{dim}={fmt(data)};",file=out)


def prepare_fixed(work,aligned=True,unrolled=True):
    degree_tables(work,aligned)
    # Keep the pinned recursion, GL schedule, six calls, shifts and inverse.
    old=(G/"optimized.h").read_text()
    a,b=old.index("INLINE U lookup("),old.index("INLINE U linear(")
    opt=old[:a]+'#include "degree.h"\n\n'+old[b:]
    require(opt.count("    if (width==6)")==1 and "return mix9" in opt, "matrix path changed")
    opt=opt.replace("    if (width==6)","    (void)width;")
    opt=re.sub(r"    return mix9[^;]*;","",opt)
    prefix=(work/"step.inc").read_text()
    require(prefix.count('#include "optimized.h"')==1,"missing step include")
    if unrolled:
        require("fast_step(t,x,y,9,6,1,0,0)" in prefix, "missing compact call")
        prefix=prefix.replace("fast_step(t,x,y,9,6,1,0,0)","fast_step(t,x,y,9,6,1,0,1)")
    fixed=work/"fixed"
    fixed.mkdir(exist_ok=True)
    (fixed/"step.inc").write_text(prefix.replace('#include "optimized.h"',opt))
    # Only the two matrix/shift arrays used by the tree are needed.
    text=(work/"fixed.inc").read_text()
    keep=[]
    for name in ["mix6","shifts"]:
        start=text.index("static const U "+name+"[")
        keep.append(text[start:text.index("};",start)+2])
    (fixed/"fixed.inc").write_text("\n".join(keep)+"\n")

FLAGS=["gcc","-m32","-ffreestanding","-O2","-fno-pie","-Wall","-Wextra","-Werror",
       "-Wno-unused-function","-fno-asynchronous-unwind-tables","-fno-unwind-tables"]


def includes(work,fixed):
    return ([f"-I{work/'fixed'}"] if fixed else [])+[f"-I{work}",f"-I{G}",f"-I{HERE}"]


def sections(path):
    text=subprocess.check_output(["size","-A",path],text=True)
    sizes={row.split()[0]:int(row.split()[1]) for row in text.splitlines() if row.startswith(".")}
    require(0<sizes[".rodata"]<=CAP,"read-only cap exceeded: "+str(sizes))
    return sizes


def kernel(work,fixed):
    obj=work/("tree-fixed.o" if fixed else "tree-compact.o")
    subprocess.run([*FLAGS,*includes(work,fixed),"-c",T/"tree.c","-o",obj],check=True)
    sizes=sections(obj)
    require(sizes[".data"]==sizes[".bss"]==0,"unexpected mutable kernel storage")
    return dict(sections=sizes,sha256=sha(obj))


def build_image(work,index):
    fixed = index<2 or index%2==0
    if index==0:
        source,args=HERE/"truth.c",[]
    elif index==1:
        source,args=T/"audit.c",[]
    else:
        source=HERE/"bench.c"
        args=[work/("tree-fixed.o" if fixed else "tree-compact.o")]
    elf=work/f"run-{index}.elf"
    subprocess.run([*FLAGS,*includes(work,fixed),"-nostdlib","-no-pie",f"-DSEED={index//2}",
                    "-T",work/"mb_link.ld",work/"mb_entry.S",source,*args,"-o",elf],check=True)
    sizes=sections(elf)
    segments = subprocess.check_output(["readelf","-lW",elf],text=True)
    loads=[s.split() for s in segments.splitlines() if s.strip().startswith("LOAD ")]
    require(loads and "RWE" not in segments and
            all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads),"image bounds")
    read_only=sum(int(r[4],16) for r in loads if "W" not in "".join(r[6:-1]))
    if fixed:
        # Count alignment holes and round up through the last occupied page.
        const=[r for r in loads if "W" not in "".join(r[6:-1])]
        start=min(int(r[2],16) for r in const) & ~4095
        end=max(int(r[2],16)+int(r[5],16) for r in const)
        require(read_only<=CAP and ((end+4095)&~4095)-start<=CAP,
                "fixed read-only load exceeds cap after page rounding")
    return elf, sizes, read_only


def boot(work,profile,index):
    require(profile==["qemu-system-x86_64","-kernel",None,"-display","none",
                      "-serial","stdio","-monitor","none","-no-reboot",
                      "-device","isa-debug-exit,iobase=0xf4,iosize=0x04"], "Lab profile mismatch")
    elf,sizes,ro=build_image(work,index)
    command=list(profile)
    command[2]=str(elf)
    start=time.monotonic()
    proc=subprocess.run(["nice","-n","10","ionice","-c","3",*command], cwd=work,
                        stdin=subprocess.DEVNULL,capture_output=True,timeout=25,text=True)
    elapsed=round(time.monotonic()-start,5)
    log=work/f"boot-{index}.txt"
    log.write_text(proc.stdout)
    require(proc.returncode==1 and not proc.stderr and proc.stdout.splitlines()[-1].startswith("P"),
            f"boot {index}: {proc.returncode} {proc.stderr[-200:]} {proc.stdout[-120:]}")
    print(index, elapsed, sizes[".rodata"], ro, proc.stdout.splitlines()[-1],flush=True)
    return dict(index=index,elapsed=elapsed,serial=sha(log),status=proc.returncode,
                rodata=sizes[".rodata"],read_only_load=ro,loaded=sources()[1]["loaded_digest"](elf))


def audit_source(work):
    # Only the audit firmware sees observers, never the timed kernel.
    src=(work/"fixed/step.inc").read_text()
    degree=(HERE/"degree.h").read_text().replace("    (void)kind;", "    (void)kind; audit_read(j,v);")
    decl="""static void audit_before(Cell *,U);
static void audit_after(Cell *);
static void audit_begin(Cell *,U);
static void audit_read(U,U);
"""
    src=src.replace('#include "degree.h"',decl+degree)
    src=src.replace("    if (cells) phase_xor_tape","    audit_before(t,delta);\n    if (cells) phase_xor_tape")
    src=src.replace("else group_phase_xor_tape(t,0,17,delta);",
                    "else group_phase_xor_tape(t,0,17,delta);\n    audit_after(t);")
    tree=(T/"tree.c").read_text().replace('#include "step.inc"',src)
    tree=tree.replace("    return step17(t,x,y);","    audit_begin(t,x);\n    return step17(t,x,y);")
    (work/"fixed/audit-tree.inc").write_text(tree)


def check_truth(path,work):
    g=sources()[1]
    polys,*_=g["read_tables"](work)
    lines=path.read_text().splitlines()
    require(len(lines)==7 and lines[-1]=="P", "truth receipt count")
    for slot,poly in enumerate(polys):
        tag,label,encoded=lines[slot].split()
        require(tag=="F" and int(label)==slot and len(encoded)==32768, "truth ordering")
        # Independent packed Boolean enumeration of the original monomial tests.
        full=(1<<131072)-1
        variables=[(full//((1<<(1<<i))+1))<<(1<<i) for i in range(17)]
        result=0
        for m in poly:
            term=full
            while m:
                bit=m & -m
                term &= variables[bit.bit_length()-1]
                m ^= bit
            result ^= term
        actual=bytes.fromhex(encoded)
        require(result==int.from_bytes(actual,"little"),f"slot {slot} differs from ANF")


PILOT=[2,3,5,4,6,7,9,8,10,11]
ALIGN=[2,4,6,8,10]
HELD=[12,13,15,14,16,17,19,18,20,21,23,22,24,25]

def stage(root, label, profile):
    # Keep build products and paired receipts separate across layout trials.
    work=root/label
    work.mkdir()
    for name in ["mb_link.ld","mb_entry.S","b5_tables.h","recursive.inc","original.inc",
                 "grouped.inc","fixed.inc","step.inc"]:
        (work/name).write_bytes((root/name).read_bytes())
    prepare_fixed(work,aligned=label!="plain",unrolled=label=="final")
    audit_source(work)
    objects={"fixed":kernel(work,True),"compact":kernel(work,False)}
    if label=="final":
        order=[0,1]+HELD
    else:
        order=PILOT if label=="plain" else ALIGN
    runs=[]
    for ix in order:
        runs.append(boot(work,profile,ix))
        if ix==0:
            check_truth(work/"boot-0.txt",work)
    record=dict(kernels=objects,runs=runs,degree_sha=sha(work/"degree.inc"))
    (work/"stage.json").write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
    return record


TRUTH_HASH="4d078020797e392cfcbaceaddbbc2bbddfdb07b06e3469cf57e87fe730f3907e"
FILES=["degree.h","truth.c","bench.c"]
MASK=0xffffffff
LABELS=["inactive","dense"]


def ordered_cases(seed,tree,seq):
    # Recreate both fixture trees, all permutations and every input register.
    step,shuffle=seq["step"],seq["permute"]
    v=0x754ca4b1 ^ ((seed*0x9e3779b9)&MASK)
    trees=[[],[]]
    for i in range(1024):
        v=step(v)
        trees[0].append(v&131071)
        if i%8<2:
            trees[1].append(131071)
        else:
            v=step(v)
            trees[1].append(131040|(v&31))
    refs=[tree["reference"](leaves) for leaves in trees]
    require([ref[1] for ref in refs]==[0,512],"fixture branch mix changed")
    v=salt=step(v)
    cases=list(range(180))
    yield salt
    for rep in range(4):
        v=shuffle(cases,v)
        for case in cases:
            high,low=divmod(case%90,10)
            bits=list(range(8))
            v=shuffle(bits,v)
            r=sum(1<<(9+i) for i in bits[:high])
            bits=list(range(9))
            v=shuffle(bits,v)
            r+=sum(1<<i for i in bits[:low])
            if rep:
                yield [rep,case,r,refs[case//90][0]]


def parse(path,index,tree,seq):
    lines=path.read_text().splitlines()
    cases=ordered_cases(index//2,tree,seq)
    require(len(lines)==542 and lines[0]==f"B {index//2} {next(cases)}"
            and lines[-1]=="P", "bad timing receipt")
    result=[[] for _ in range(180)]
    for raw,case in zip(lines[1:-1],cases,strict=True):
        row=raw.split()
        require(len(row)==6 and row[0]=="T" and list(map(int,row[1:5]))==case,
                "register, tree, order or reference root mismatch")
        ticks=int(row[5])
        require(0<ticks<=MASK,"invalid elapsed time")
        result[case[1]].append(ticks)
    return result


def summarize(runs,kind):
    med=statistics.median
    values=[[value/1023 for run in runs for value in run[90*kind+cell]] for cell in range(90)]
    def by(div):
        return [med(x for i,row in enumerate(values) if div(i)==n for x in row)
                for n in range(1+max(map(div,range(90))))]
    high=by(lambda x:x//10)
    low=by(lambda x:x%10)
    total=by(lambda x:x//10+x%10)
    grid=[med(row) for row in values]
    def span(v):
        return round(max(v)/min(v),6)
    def rounded(v):
        return [round(x,3) for x in v]
    return dict(high=rounded(high),low=rounded(low),total=rounded(total),grid=rounded(grid),
                high_span=span(high),low_span=span(low),total_span=span(total),
                grid_span=span(grid),median_ticks=round(med(x for v in values for x in v),3))


def report(root):
    tree,g,seq,host=sources()
    env=json.loads((root/"environment.json").read_text())
    require(env["sources"]=={name:sha(HERE/name) for name in FILES}, "source mismatch")
    result={}
    for label,order in [("plain",PILOT),("aligned",ALIGN),("final",[0,1]+HELD)]:
        meta=env["stages"][label]
        require([v["index"] for v in meta["runs"]]==order,"stage order")
        require(set(meta["kernels"])=={"fixed","compact"},"missing kernel")
        for name,info in meta["kernels"].items():
            sections=info["sections"]
            require(sections[".rodata"]==(46976 if name=="fixed" else CAP) and
                    sections[".bss"]==sections[".data"]==0,"standalone footprint mismatch")
        data,elapsed={},{}
        for row in meta["runs"]:
            ix=row["index"]
            path=root/f"{label}-{ix}.txt"
            require(sha(path)==row["serial"] and row["status"]==1 and row["elapsed"]>0,
                    "guest receipt mismatch")
            require(row["rodata"]<=CAP and (ix%2==1 and ix>1 or row["read_only_load"]<=CAP),
                    "image cap failed")
            if ix==0:
                require(sha(path)==TRUTH_HASH,"truth stream differs from exhaustive reference")
            elif ix==1:
                digest=seq["tape_digest"]()
                require(path.read_text().splitlines()==["BEGIN AUDIT",
                        f"PASS AUDIT 11308 1023 512 6138 10240 {digest}"],"audit failed")
            else:
                data[ix]=parse(path,ix,tree,seq)
                elapsed[ix]=row["elapsed"]
        even=sorted(i for i in data if i%2==0)
        variants={"fixed":[data[i] for i in even]}
        if label!="aligned":
            variants["compact"]=[data[i+1] for i in even]
        result[label]={}
        for name,runs in variants.items():
            result[label][name]={case:summarize(runs,k) for k,case in enumerate(LABELS)}
            result[label][name]["wall_s"]=statistics.median(
                elapsed[i+(name=="compact")] for i in even)
        if label=="final":
            for k,case in enumerate(LABELS):
                by_seed=[]
                for i in even:
                    by_seed.append(statistics.median(x/y for j in range(90*k,90*(k+1))
                        for x,y in zip(data[i+1][j],data[i][j],strict=True)))
                result[label]["fixed"][case]["speed_by_seed"]=[round(x,5) for x in by_seed]
                result[label]["fixed"][case]["paired_speed"]=round(statistics.median(by_seed),5)
                f=result[label]["fixed"][case]
                print(case, "high, low, whole-grid ratios and speedup",
                      f["high_span"],f["low_span"],f["grid_span"],f["paired_speed"])
    return json.dumps(result,indent=2,sort_keys=True)+"\n"


def collect(root, stages, profile):
    evidence=root/"evidence"
    evidence.mkdir()
    for label,stage_info in stages.items():
        for record in stage_info["runs"]:
            i=record["index"]
            path=root/label/f"boot-{i}.txt"
            (evidence/f"{label}-{i}.txt").write_bytes(path.read_bytes())
    env=dict(profile=profile,affinity=sorted(os.sched_getaffinity(0)),stages=stages,
             compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
             qemu=subprocess.check_output(["nice","-n","10","ionice","-c","3",profile[0],"--version"],
                                          text=True).splitlines()[0],
             sources={name:sha(HERE/name) for name in FILES})
    (evidence/"environment.json").write_text(json.dumps(env,sort_keys=True,indent=2)+"\n")
    (evidence/"results.json").write_text(report(evidence))

def controls(work):
    # Mutate in memory only. Exercise semantic checks independently of log hashes.
    class Sample:
        def __init__(self,lines):
            self.lines=lines

        def read_text(self):
            return "\n".join(self.lines)+"\n"

    def reject(check, reason):
        try:
            check()
        except ValueError as exc:
            require(str(exc)==reason,"wrong rejection: "+str(exc))
        else:
            raise ValueError("accepted a corrupted receipt")

    tree,_,seq,_=sources()
    for slot in range(6):
        lines=(HERE/"final-0.txt").read_text().splitlines()
        row=lines[slot]
        lines[slot]=row[:-1]+format(int(row[-1],16)^8,"x")
        reject(lambda:check_truth(Sample(lines),work),f"slot {slot} differs from ANF")
    for col in range(1,6):
        lines=(HERE/"final-12.txt").read_text().splitlines()
        row=lines[1].split()
        row[col]=str(int(row[col])^1) if col!=5 else "0"
        lines[1]=" ".join(row)
        reject(lambda:parse(Sample(lines),12,tree,seq),
               "invalid elapsed time" if col==5 else "register, tree, order or reference root mismatch")
    print("Rejected six truth flips and five altered timing fields")


def replay_build(work,profile):
    env=json.loads((HERE/"environment.json").read_text())
    require(profile==env["profile"],"changed profile")
    g=sources()[1]
    for label,meta in env["stages"].items():
        prepare_fixed(work,aligned=label!="plain",unrolled=label=="final")
        audit_source(work)
        require(sha(work/"degree.inc")==meta["degree_sha"],"table mismatch")
        for name in ["compact","fixed"]:
            require(kernel(work,name=="fixed")==meta["kernels"][name], "kernel mismatch")
        for row in meta["runs"]:
            elf,sizes,ro=build_image(work,row["index"])
            require(sizes[".rodata"]==row["rodata"] and ro==row["read_only_load"]
                    and g["loaded_digest"](elf)==row["loaded"],"image mismatch")
    check_truth(HERE/"final-0.txt",work)
    controls(work)
    print("All 31 images rebuilt and all six functions checked against their polynomials")


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true",help="verify saved measurements offline")
    mode.add_argument("--rebuild-check",action="store_true",help="also rebuild every image offline")
    mode.add_argument("--build-only",action="store_true",help="build the fixed recursive object")
    parser.add_argument("--scratch",type=Path,default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu",type=int)
    args=parser.parse_args()
    if args.verify or args.rebuild_check:
        require(report(HERE)==(HERE/"results.json").read_text(),"saved results differ")
        print("All 31 saved QEMU receipts and derived summaries verified")
        if args.verify:
            return
    if not __debug__ or not args.scratch or not args.scratch.is_dir():
        parser.error("provide managed disk scratch and enable Python assertions")
    root=args.scratch.resolve()
    fs=subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",root],text=True).strip()
    require(fs in ("ext4","xfs","btrfs") and re.fullmatch(r"[a-zA-Z0-9_./ -]+",str(root)),
            "expected managed disk scratch")
    work=Path(tempfile.mkdtemp(prefix="density-",dir=root))
    os.environ.update(TMPDIR=str(work),TMP=str(work),TEMP=str(work))
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    print(work,flush=True)
    profile=sources()[0]["prepare"](work)
    if args.rebuild_check:
        return replay_build(work,profile)
    if args.build_only:
        prepare_fixed(work)
        print(kernel(work,True))
        print(work/"tree-fixed.o")
        return
    stages={label:stage(work,label,profile) for label in ("plain","aligned","final")}
    collect(work,stages,profile)
    print(work/"evidence")


if __name__=="__main__":
    main()
