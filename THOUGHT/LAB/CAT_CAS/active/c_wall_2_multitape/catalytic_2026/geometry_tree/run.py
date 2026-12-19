"""Build the recursive B5 kernel and compare it with the original guest.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import struct
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
G = HERE.parent / "geometry_17"
PINS = {
    "run.py":"7f80e49272046e40b743d8d3ab8f6d3d7005a6ea61ac833cc36a89650567a573",
    "kernel.c":"88adab9b8f1537a1a5e84a5634e98d0648cc46c05eed9f954f9a82041d956c60",
    "optimized.h":"c65cc26fcef42bea70a96b381e8c07523ebe55e9c6e442ef3cafbe62a8252565",
    "results.json":"2f6f9f2e26063a4c3124dc387cccea78524ccec5cbdefb614f869d9cb4340b0a",
}
ARMS = ["original", "prior", "compact", "legacy_compact", "node_compact",
        "flat_prior", "flat_compact", "repeat", "native"]
CASES = ["original_ones", "original_mix", "root_active", "random", "dense"]
HEIGHTS = [3,3,6,10,10]
COPIES = [32,32,4,1,1]
MASK = 0xffffffff
PASSES = 5
BOOTS = 5
SWEEP = [6,7,8]
WALL = [12,13,14,16,17,15,20,18,19]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sources():
    for name, digest in PINS.items():
        require(sha(G/name)==digest, f"pinned source changed: {name}")
    g = runpy.run_path(str(G/"run.py"))
    seq, host = g["sources"]()
    return g, seq, host


def prepare(work):
    g, seq, host = sources()
    profile = seq["generate"](work)
    g["emit_tables"](work, host)
    src = host["GUEST"].read_text()
    prefix = (G/"kernel.c").read_text().split("/* t points at 17 live words.",1)[0]
    require("static NOINLINE U step17(" in prefix and "U b5_chain(" not in prefix, "kernel split")
    (work/"step.inc").write_text(prefix)
    old = src[src.index("static uint32_t tree_eval_b5_qemu("):src.index("static uint32_t prng_state")]
    (work/"legacy.inc").write_text(old)
    # Preserve both recursive calls, the entire parent expression and call counter.
    # Only factor out the gate and its address. A checked copy observes each return.
    tree = old.replace("tree_eval_b5_qemu", "visit")
    address = "(height * 32U) % (TAPE_CELLS - 32U)"
    call = "exec_b5_on_phase_tape(tape, base, combined, &o_cell, 0, 0);"
    require(tree.count(call)==tree.count(address)==tree.count("return parent;")==1,
            "recursive call site changed")
    tree = tree.replace(address, "BASE(height)").replace(call, "o_cell = gate(tape+base,combined,o_cell);")
    tree = tree.replace("return parent;", """#ifdef TRACE
    tree_check(MODE,height,node_id,left,right,combined,o_cell,parent,base,tape+base);
#endif
    return parent;""")
    (work/"recursive.inc").write_text(tree)
    leaves = src[src.index("uint32_t leaves_all1[8]"):src.index("uint32_t tree_calls1")]
    (work/"leaves.inc").write_text("static const " + leaves.replace("uint32_t leaves_mix", "static const uint32_t leaves_mix"))
    return profile

FLAGS = ["gcc","-m32","-ffreestanding","-O2","-fno-pie","-Wall","-Wextra","-Werror",
         "-Wno-unused-function"]


def build(work):
    info = {}
    for mode, name in enumerate(ARMS[:5]):
        for checked in [False, True]:
            if not checked and not mode:
                continue
            symbol = "trace_"+name if checked else name
            defines = ["-DTRACE"] if checked else []
            if not checked and mode in (1,2):
                defines.append("-DFLAT=flat_"+name)
            obj = work/(symbol+".o")
            subprocess.run([*FLAGS, f"-I{work}", f"-I{G}", f"-DMODE={mode}", f"-DENTRY={symbol}",
                            *defines, "-c", HERE/"tree.c","-o",obj],check=True)
    for mode, name in [(1,"grouped"),(2,"compact"),(3,"legacy")]:
        obj = work/f"kernel-{name}.o"
        subprocess.run([*FLAGS, f"-I{work}", f"-I{G}", f"-DMODE={mode}",
                        "-c", HERE/"tree.c","-o",obj],check=True)
        text = subprocess.check_output(["size","-A",obj],text=True)
        parts = {v.split()[0]:int(v.split()[1]) for v in text.splitlines() if v.startswith(".")}
        require(parts[".data"]==parts[".bss"]==0, "unexpected writable kernel storage")
        info[name]=dict(sections=parts, sha256=sha(obj))
    return info


def compile_guest(work, index):
    wall = index>=12
    elf = work/f"tree-{index}.elf"
    if index==9:
        audit_source(work)
        objects = []
    elif index in SWEEP:
        objects = [work/"prior.o",work/"compact.o"]
    elif wall:
        objects = [work/("kernel-"+("legacy","grouped","compact")[index%3]+".o")] if index%3 else []
    else:
        objects = [work/(n+".o") for n in [*ARMS[1:5], *["trace_"+k for k in ARMS[:5]]]]
    subprocess.run([*FLAGS,"-nostdlib","-no-pie", f"-DBOOT={index}", f"-DREPEATS={PASSES}",
                    f"-I{work}", f"-I{G}", "-T",work/"mb_link.ld",work/"mb_entry.S",
                    HERE/("audit.c" if index==9 else "sweep.c" if index in SWEEP else "wall.c" if wall else "bench.c"), *objects,"-o",elf],check=True)
    segments = subprocess.check_output(["readelf","-lW",elf],text=True)
    loads = [row.split() for row in segments.splitlines() if row.strip().startswith("LOAD ")]
    require(loads and "RWE" not in segments and
            all(int(row[2],16)+int(row[5],16)<=0x200000 for row in loads), "load bounds")
    return elf


def boot(work, profile, index):
    require(profile==["qemu-system-x86_64","-kernel",None,"-display","none",
                      "-serial","stdio","-monitor","none","-no-reboot",
                      "-device","isa-debug-exit,iobase=0xf4,iosize=0x04"], "Lab profile mismatch")
    elf = compile_guest(work,index)
    command = list(profile)
    command[2] = str(elf)
    start = time.monotonic()
    proc = subprocess.run(["nice","-n","10","ionice","-c","3",*command],
                          cwd=work, stdin=subprocess.DEVNULL,capture_output=True,
                          timeout=25,text=True)
    elapsed = round(time.monotonic()-start,5)
    log = work/f"boot-{index}.txt"
    log.write_text(proc.stdout)
    require(proc.returncode==1 and not proc.stderr and proc.stdout.startswith("BEGIN ")
            and proc.stdout.splitlines()[-1].startswith("PASS "),
            f"boot {index} failed: {proc.returncode} {proc.stderr[-250:]} {proc.stdout[-350:]}")
    print(index, elapsed, proc.stdout.splitlines()[-1], flush=True)
    return dict(index=index, elapsed=elapsed, status=proc.returncode, serial=sha(log), elf=sha(elf),
                loaded=sources()[0]["loaded_digest"](elf))

def lcg(seed):
    words = []
    for _ in range(1024):
        seed = (1664525*seed+1013904223)&MASK
        words.append(seed)
    return words


def tape_hash(words):
    return hashlib.sha256(struct.pack("<1024I", *words)).hexdigest()


def reference(leaves):
    # Independent level reduction. Visit heap indices later for the trace hash.
    layer = leaves
    layers, operands = [layer], []
    while len(layer)>1:
        pairs = list(zip(layer[::2],layer[1::2]))
        operands.append([l&r for l,r in pairs])
        layer = [((l ^ (2*r)) & 131070) + int(l==r==131071) for l,r in pairs]
        layers.append(layer)
    signature = 2166136261

    def walk(h,i):
        nonlocal signature
        if h:
            walk(h-1,2*i)
            walk(h-1,2*i+1)
            for value in [operands[h-1][i],layers[h][i]]:
                signature = (signature ^ value)*16777619 & MASK
    walk(len(operands),0)
    active = [sum(x>=131040 for x in a) for a in operands]
    hits = sum(a.count(131071) for a in operands)
    return [layer[0],sum(active),sum(active[1:]),hits,signature]


def fixture(which, seed, step):
    full = 131071
    if which==0:
        return [full]*8
    if which==1:
        return [full,full,0x15a3c,full,0x0c3a1,full,full,0x19e71]
    if which==2:
        return ([131040]+[0]*31)*2
    a = []
    for i in range(1024):
        if which==4 and i%8<2:
            a.append(full)
        else:
            seed=step(seed)
            a.append(seed&full if which==3 else 131040+(seed%32))
    return a


def parse_tree(index, lines, step, permute):
    count = (PASSES+1)*7*sum((1<<h)-1 for h in HEIGHTS)
    require(lines[0]==f"BEGIN {index}" and lines[-1]==f"PASS {count}", "tree bounds")
    stream = 0x98452731 ^ ((index*0x9e3779b9)&MASK)
    cases = list(range(5))
    pos = 1
    out = {k:[] for k in CASES}
    for rep in range(PASSES+1):
        stream = step(stream)
        salt = 0xc0ffee42 if (index,rep)==(1,1) else stream
        words = lcg(salt)
        stream = permute(cases,stream)
        for c in cases:
            stream=step(stream)
            if not rep:
                continue
            row=lines[pos].split()
            pos += 1
            require(row[0]=="TREE" and len(row)==26, "invalid timing row")
            values=list(map(int,row[1:]))
            expect=reference(fixture(c,stream,step))
            require(values[:7]==[rep,c,*expect],"bad root, activity, or postorder digest")
            order=list(range(len(ARMS)))
            permute(order,stream)
            require(order==values[7::2] and all(0<x<=MASK for x in values[8::2]),"arm order or time")
            out[CASES[c]].append(dict(zip([ARMS[i] for i in order],values[8::2])))
        require(lines[pos]==f"SHA {rep} {salt} {tape_hash(words)}","whole tape mismatch")
        pos += 1
    require(pos==len(lines)-1,"extra tree records")
    return out


def parse_sweep(index,lines,step,permute):
    v=0xc0b55 ^ ((index*0x9e3779b9)&MASK)
    tree=[]
    for _ in range(1024):
        v=step(v)
        tree.append(v & 131071)
    root, active, *_ = reference(tree)
    require(active==0 and lines[0]==f"BEGIN SWEEP {index} {root}" and
            lines[-1]=="PASS SWEEP" and len(lines)==29, "sweep fixture")
    weights, order = list(range(9)),list(range(4))
    pos=1
    out=[[] for _ in weights]
    for rep in range(4):
        v=permute(weights,v)
        for w in weights:
            v=permute(order,v)
            if not rep:
                continue
            row=lines[pos].split()
            pos += 1
            words=lcg(0xc0ffee42)
            for b in range(8):
                words[41+b]=(words[41+b]&0x7fffffff) | (int((b+index)%8<w)<<31)
            require(row[0]=="WEIGHT" and row[-1]==tape_hash(words) and len(row)==12,"sweep tape")
            vals=list(map(int,row[1:-1]))
            require(vals[:2]==[rep,w] and vals[2::2]==order and all(0<t<=MASK for t in vals[3::2]),
                    "sweep timing")
            times=dict(zip(order,vals[3::2]))
            out[w].append([times[i] for i in range(4)])
    return out


def wall_reference(step):
    v, digest, roots = 0x4c7eaa31,2166136261,[]
    for k in range(64):
        words, leaves = [], []
        for i in range(1024):
            v=step(v)
            words.append(v)
            v=step(v)
            leaves.append((131071 if i%8<2 else 131040+(v%32)) if k%2 else v%131072)
        root=reference(leaves)[0]
        roots.append(root)
        digest=(digest^root)*16777619 & MASK
    return roots, f"PASS WALL 392832 {digest} {tape_hash(words)}"

def audit_source(work):
    # Only the separate audit image gets these observers.
    opt = (G/"optimized.h").read_text()
    opt = opt.replace("    if (kind==0)", "    audit_read(j,v);\n    if (kind==0)")
    opt = opt.replace("    if (cells) phase_xor_tape", "    audit_before(t,delta);\n    if (cells) phase_xor_tape")
    opt = opt.replace("else group_phase_xor_tape(t,0,17,delta);",
                      "else group_phase_xor_tape(t,0,17,delta);\n    audit_after(t);")
    decl = """static void audit_before(Cell *,U);
static void audit_after(Cell *);
static void audit_read(U,U);
static void audit_begin(Cell *,U);
"""
    prefix = (work/"step.inc").read_text().replace('#include "optimized.h"',decl+opt)
    src = (HERE/"tree.c").read_text().replace('#include "step.inc"',prefix)
    src = src.replace("    return step17(t,x,y);", "    audit_begin(t,x);\n    return step17(t,x,y);")
    (work/"audit-tree.inc").write_text(src)

FILES = ["tree.h","tree.c","bench.c","sweep.c","wall.c","audit.c"]
ORDER = list(range(1,BOOTS+1))+SWEEP+[9]+WALL


def measures(rows):
    ratios = {
        "vs_original":lambda t:t["original"]/t["compact"],
        "same_addresses":lambda t:t["original"]/t["legacy_compact"],
        "vs_grouped":lambda t:t["prior"]/t["compact"],
        "flat":lambda t:t["flat_prior"]/t["flat_compact"],
        "retained":lambda t:(t["prior"]/t["compact"])/(t["flat_prior"]/t["flat_compact"]),
        "repeat":lambda t:t["compact"]/t["repeat"],
        "per_node_over_once":lambda t:t["node_compact"]/t["compact"],
        "prior_over_native":lambda t:t["prior"]/t["native"],
    }
    med=statistics.median
    result={}
    for label,fn in ratios.items():
        values=[med(fn(t) for t in block) for block in rows]
        result[label]=dict(median=round(med(values),5),boots=[round(v,5) for v in values])
    return result


def report(work):
    env=json.loads((work/"environment.json").read_text())
    require(env["sources"]=={f:sha(HERE/f) for f in FILES},"source digests")
    require([b["index"] for b in env["boots"]]==ORDER,"boot set")
    _,seq,_=sources()
    step,permute=seq["step"],seq["permute"]
    med=statistics.median
    roots,wall_end=wall_reference(step)
    logs,stress,wall=[],[],[[],[],[]]
    for record in env["boots"]:
        i=record["index"]
        path=work/f"boot-{i}.txt"
        require(record["serial"]==sha(path) and record["status"]==1 and record["elapsed"]>0,
                "receipt mismatch")
        lines=path.read_text().splitlines()
        if i in WALL:
            require(len(lines)==3 and lines[0]==f"BEGIN WALL {i%3}" and lines[-1]==wall_end
                    and list(map(int,lines[1].split()))==roots,"wall-clock tree mismatch")
            wall[i%3].append(record["elapsed"])
        elif i==9:
            a=[131071 if j%8<2 else 131040+(j%32) for j in range(1024)]
            r,active,*_=reference(a)
            require(lines==["BEGIN AUDIT",
                           f"PASS AUDIT {r} 1023 {active} 6138 {20*active} {tape_hash(lcg(0xc0ffee42))}"],
                    "gate audit")
        elif i in SWEEP:
            stress.append(parse_sweep(i,lines,step,permute))
        else:
            logs.append(parse_tree(i,lines,step,permute))
    result=dict(checked_parents=BOOTS*(PASSES+1)*7*sum((1<<h)-1 for h in HEIGHTS),
                wall_seconds=wall,wall_medians=list(map(med,wall)),
                wall_speed_vs_grouped=round(med(wall[1])/med(wall[2]),4),
                wall_speed_vs_original=round(med(wall[0])/med(wall[2]),4), cases={}, sweep={})
    for i,key in enumerate(CASES):
        rows=[data[key] for data in logs]
        stats=measures(rows)
        nodes=(1<<HEIGHTS[i])-1
        stats.update(height=HEIGHTS[i],parents=nodes,trees_per_batch=COPIES[i],
                     ticks_per_parent={arm:round(med(t[arm] for b in rows for t in b)/nodes/COPIES[i],3)
                                       for arm in ARMS})
        result["cases"][key]=stats
        print(key, *(stats[k]["median"] for k in ("vs_original","vs_grouped","flat","retained")))
    for w in range(9):
        times=[dict(zip(["prior","compact","flat_prior","flat_compact"],row))
               for data in stress for row in data[w]]
        result["sweep"][w]=dict(speed=round(med(t["prior"]/t["compact"] for t in times),4),
                                ticks_per_node=round(med(t["compact"] for t in times)/1023,3),
                                retention=round(med(t["prior"]*t["flat_compact"]/
                                                    (t["compact"]*t["flat_prior"]) for t in times),5))
    print("Whole QEMU launches vs grouped",result["wall_speed_vs_grouped"])
    return json.dumps(result,indent=2,sort_keys=True)+"\n"


def metadata(work,objects,profile,boots):
    meta=dict(profile=profile, sources={f:sha(HERE/f) for f in FILES}, inputs=PINS,
              kernels=objects, affinity=sorted(os.sched_getaffinity(0)), boots=boots,
              compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
              qemu=subprocess.check_output(["nice","-n","10","ionice","-c","3",profile[0],"--version"],
                                           text=True).splitlines()[0],
              generated={f.name:sha(f) for f in sorted(work.glob("*.inc"))})
    (work/"environment.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    (work/"results.json").write_text(report(work))


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true",help="check saved results without launching QEMU")
    group.add_argument("--build-only",action="store_true",help="emit standalone objects into scratch")
    parser.add_argument("--scratch",type=Path,default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu",type=int)
    args=parser.parse_args()
    if args.verify:
        require(report(HERE)==(HERE/"results.json").read_text(),"saved results differ")
        print("All 18 QEMU receipts and derived summaries verified")
        return
    if not __debug__ or not args.scratch or not args.scratch.is_dir():
        parser.error("provide managed disk scratch and enable Python assertions")
    root=args.scratch.resolve()
    fs=subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",root],text=True).strip()
    require(fs in ("ext4","xfs","btrfs") and re.fullmatch(r"[a-zA-Z0-9_./ -]+",str(root)),
            "expected managed disk scratch")
    work=Path(tempfile.mkdtemp(prefix="recursive-",dir=root))
    os.environ.update(TMPDIR=str(work),TMP=str(work),TEMP=str(work))
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    print(work,flush=True)
    profile=prepare(work)
    objects=build(work)
    if args.build_only:
        print("Compact tree:",work/"kernel-compact.o")
        return
    boots=[boot(work,profile,i) for i in ORDER]
    metadata(work,objects,profile,boots)


if __name__=="__main__":
    main()
