"""Two-exec QEMU broker and trace accounting for observer-minimum/032.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B cliff.py --verify
OFF_MOONSHOT: finite clean checkpoint between fresh jobs
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import re
from struct import Struct, pack
import subprocess as sp
import sys
from time import perf_counter_ns as clock

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
PLAN = LAB / "_research/gates/observer-minimum/032.plan.json"
PIN = "9b72d5d43b544b3d707bcaa9213ce334a69c626df936104384a14407c42dc768"
FROZEN = "3304914c0512acde9761a2a9550f0d6045984543"
RAW = HERE / "cliff_runs.json"
MASK = (1 << 63)-1
FULL = 2*MASK + 1
REQ = Struct("<QQIBBBB")
RESP = Struct("<QBB")
ARMS = ("direct","early","parity","snapshot","retarget","replay","orientation","cheap")
SCHEDULE = ("normal","unroll")
CAPS = (62,63,64)
LOW = ["ionice","-c","3","nice","-n","15"]
FLAGS = ("-O3 -march=x86-64-v2 -static -no-pie -fno-pie -nostdlib -ffreestanding "
         "-mno-red-zone -fno-stack-protector -fno-asynchronous-unwind-tables "
         "-fstack-usage -Wl,--build-id=none -Wall -Wextra -Werror").split()
COLS = ["instructions","source_bytes","source_loads","loan_stores",
        "memory_operands","stack_ops","branches","syscalls"]
CAL = """.global _start
_start:
 mov $7,%ecx
1:
 dec %ecx
 jne 1b
 mov $60,%eax
 xor %edi,%edi
 syscall
"""


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def inputs():
    names = ("CLIFF_PLAN.md","cliff.c","cliff_run.py","settle_meter.c")
    return {k:digest((HERE/k).read_bytes()) for k in names}


def put(file, obj, compact=False):
    with file.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=None if compact else 2, allow_nan=False)
        f.write("\n")


def plan():
    check(digest(PLAN.read_bytes()) == PIN, "wrong frozen plan")
    return json.loads(PLAN.read_bytes())


def arms(cap):
    return ARMS if cap == 63 else ARMS[:6]


def variants(kind):
    return {f"{kind}-{a}-{s}":(a,s) for a,s in product(ARMS,SCHEDULE)}


def panels():
    for group in plan()["holdouts"]:
        kind, n, seed = group.split("-")
        for j in range(8):
            rng = Random(int(seed)+j)
            words = [rng.getrandbits(64) for _ in range(int(n)-1)]
            field = ((j & 3) << 61) | rng.getrandbits(61)
            yield group,j,kind,words,field,j >> 2,rng.getrandbits(63)


def fixture(spec, root=None):
    group,j,kind,words,f,g,q = spec
    s = 0
    for w in words:
        if kind == "xor":
            s ^= w
        else:
            v = (s+w) & FULL
            s = ((v << 17) & FULL) | (v >> 47)
    goal = f ^ (FULL if g else 0)
    last = s ^ goal if kind == "xor" else (((goal >> 17) | (goal << 47))-s) & FULL
    n = len(words)+1
    raw = pack(f"<{n}Q",*words,last)
    if root:
        folder = root/group/str(j)
        folder.mkdir(parents=True)
        with (folder/"rows").open("xb") as file:
            file.write(raw)
        (folder/"rows").chmod(0o444)
    return dict(n=n, kind=kind, F=f, g=g, first=words[0] >> 63, q=q, sha256=digest(raw))


def oracle(row, d, cap, arm):
    f,g,h = row["F"],row["g"],row["first"]
    debt = dict(parity=g, snapshot=g, retarget=f&1, orientation=g, cheap=h).get(arm,0)
    high = dict(parity=g, snapshot=d).get(arm,0)
    target = (f | high << 63) if arm != "replay" else 0
    code = min(target, (1 << cap)-1)
    width = 64 if arm in ("parity","snapshot") else 63
    escape = cap < width and code == (1 << cap)-1
    tag = int(arm=="replay" or escape)
    if arm == "orientation":
        tag = 2 if row["kind"] == "xor" else 1
    if arm == "cheap":
        tag = 3
    return RESP.pack(code, d ^ debt, f.bit_count()), RESP.pack(f ^ row["q"],d,tag)


def compile_guest(work, name, kind, arm, schedule):
    path = work/name
    defs = [f"-DARM={ARMS.index(arm)}",f"-DUNROLL={SCHEDULE.index(schedule)}",
            f"-DCARRY={int(kind=='carry')}"]
    t = clock()
    sp.run([*LOW,"gcc",*FLAGS,*defs,"cliff.c","-o",path], cwd=HERE, check=True)
    elapsed = clock()-t
    sizes = sp.check_output(["size","-A",path], text=True)
    sections = {k:int(v) for k,v in re.findall(r"^(\.\S+)\s+(\d+)\s+",sizes,re.M)}
    listing = sp.check_output(["objdump","-d","-Mintel","--no-show-raw-insn",path], text=True)
    inst = {int(k,16):s.strip() for k,s in
            re.findall(r"^\s*([a-f0-9]+):\s+([^\n]+)",listing,re.M)}
    usage = (work/(name+"-cliff.su")).read_text().splitlines()
    check(usage and all(row.endswith("\tstatic") for row in usage), "dynamic stack")
    stack = sum(int(row.split("\t")[1]) for row in usage)
    check(sections[".bss"] == 40 and not sections.get(".data",0), "guest state")
    # 16 GPR, flags, 16 XMM. Static packet/reply including all padding.
    ro = sum(v for k,v in sections.items() if k not in (".bss",".comment"))
    meta = dict(sha256=digest(path.read_bytes()), text=sections[".text"], stack=stack,
                transient_clean_bytes=stack+392+sections[".bss"], ro=ro,
                dirty_bits=int(arm not in ("direct","replay")),
                compile_ns=elapsed, file_bytes=path.stat().st_size)
    return meta,inst


def tally(lines, asm):
    total = int(lines[0])
    reads = loads = stores = mem = stack = branches = syscalls = seen = 0
    for row in lines[1:]:
        pc, n = row.split()
        n = int(n)
        seen += n
        op = asm[int(pc,16)]
        ins = op.split()[0]
        branches += n*ins.startswith("j")
        syscalls += n*(ins=="syscall")
        stack += n*(ins in ("call","ret","push","pop"))
        if "PTR" not in op or "nop" in op:
            continue
        mem += n
        dest = op.partition(" ")[2].split(",")[0]
        if "[rip" in op:
            stores += n*("<packet+0x16>" in op and "PTR" in dest)
        elif "[rsp" in op:
            stack += n
        else:
            check("PTR" not in dest, ("unexpected nonlocal store",op))
            width = {"BYTE":1,"QWORD":8,"XMMWORD":16}[op.split(" PTR")[0].rsplit(",",1)[-1].strip()]
            reads += n*width
            loads += n
    check(total == seen, "incomplete PC histogram")
    return [total,reads,loads,stores,mem,stack,branches,syscalls]


def invoke(cmd, folder, packet, meter=None, asm=None):
    if meter is None:
        return sp.run(cmd,cwd=folder,input=packet,stdout=sp.PIPE,check=True).stdout,None
    trace = [*cmd[:-1],"-one-insn-per-tb","-d","exec,nochain",cmd[-1]]
    with sp.Popen(trace,cwd=folder,stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE) as proc:
        with sp.Popen([*LOW,meter],stdin=proc.stderr,stdout=sp.PIPE) as audit:
            proc.stderr.close()
            proc.stdin.write(packet)
            proc.stdin.close()
            out = proc.stdout.read()
            lines = audit.communicate()[0].decode().splitlines()
            check(proc.wait() == audit.returncode == 0 and lines, ("meter",cmd[-1]))
    return out, tally(lines,asm) if asm else int(lines[0])


def broker(cmd,folder,row,d,cap,expected,meter=None,asm=None):
    # Only the code and z cross the cut. Never forward the population,
    # the old loan, the trace, the timing or a comparison result.
    start = clock()
    first,a = invoke(cmd,folder,REQ.pack(0,0,row["n"],cap,0,d,0),meter,asm)
    code,z,_ = RESP.unpack(first)
    check(code < (1 << cap) and z <= 1, "checkpoint padding")
    msg = REQ.pack(code,row["q"],row["n"],cap,1,z,0)
    second,b = invoke(cmd,folder,msg,meter,asm)
    check((first,second) == expected, (cmd[-1],first,second,expected))
    return [first.hex(),second.hex(),a,b],clock()-start


def edge_checks(emu,work,root):
    # Exact escape boundaries, both orientations, adverse later questions.
    blob = bytearray()
    count = reject = 0
    for kind in ("xor","carry"):
        for i,(g,f) in enumerate(product((0,1),(0,(1<<62)-2,(1<<62)-1,1<<62,MASK))):
            group = "edge-"+kind
            row = fixture((group,i,kind,[FULL]*63,f,g,MASK if g else 0),root)
            folder = root/group/str(i)
            for d,c in product((0,1),CAPS):
                for arm in arms(c):
                    cmd = [*emu,work/f"{kind}-{arm}-{SCHEDULE[(i+d+c)%2]}"]
                    data,_ = broker(cmd,folder,row,d,c,oracle(row,d,c,arm))
                    blob.extend(bytes.fromhex(data[0]+data[1]))
                    count += 1
        for name in variants(kind):
            for code,q,z,pad in ((1<<63,0,1,0),(0,1<<63,0,0),(0,0,2,0),(0,0,1,1)):
                bad = REQ.pack(code,q,64,63,1,z,pad)
                p = sp.run([*emu,work/name],cwd=folder,input=bad,stdout=sp.PIPE)
                check(p.returncode == 2 and not p.stdout,"accepted noncanonical bits")
                reject += 1
    return dict(pairs=count, rejected=reject, sha256=digest(blob))


def measure(qemu,work,root,*,timing):
    check(not work.exists() and not root.exists(),"use new build and input directories")
    work.mkdir()
    root.mkdir()
    start = clock()
    emu = [*LOW,qemu,"-cpu","max"]
    meter = work/"meter"
    sp.run([*LOW,"gcc","-O2","-Wall","-Wextra","-Werror",HERE/"settle_meter.c",
            "-o",meter],check=True)
    sp.run([*LOW,"gcc","-static","-nostdlib","-no-pie","-x","assembler","-",
            "-o",work/"calibration"],text=True,input=CAL,check=True)
    check(invoke([*emu,work/"calibration"],work,b"",meter)==(b"",18),"calibration")
    raw = dict(sources=inputs(), frozen=FROZEN, plan_sha256=PIN, columns=COLS,
               versions=dict(qemu=sp.check_output([*LOW,qemu,"--version"],text=True).splitlines()[0],
                             emulator_sha256=digest(qemu.read_bytes()),
                             gcc=sp.check_output(["gcc","--version"],text=True).splitlines()[0],
                             python=sys.version.split()[0], flags=FLAGS),
               meter=18, setup_ns=clock()-start, guests={}, fixtures={}, counts={}, timing={})
    asm = {}
    for kind in ("xor","carry"):
        for name,(arm,schedule) in variants(kind).items():
            raw["guests"][name],asm[name] = compile_guest(work,name,kind,arm,schedule)
    print("32 guests built, meter calibrated",flush=True)
    t = clock()
    raw["edges"] = edge_checks(emu,work,root)
    raw["edges_ns"] = clock()-t
    t = clock()
    jobs = []
    for spec in panels():
        group,j,kind = spec[:3]
        row = fixture(spec,root)
        raw["fixtures"].setdefault(group,[]).append(row)
        folder = root/group/str(j)
        for c,d in product(CAPS,(0,1)):
            block = []
            for a,s in product(arms(c),SCHEDULE):
                name = f"{kind}-{a}-{s}"
                key = f"{group}/{j}/{d}/{c}/{a}/{s}"
                inputs_ = ([*emu,work/name],folder,row,d,c,oracle(row,d,c,a))
                block.append((key,name,inputs_))
            jobs.append(block)
    raw["fixture_oracle_ns"] = clock()-t
    print("Boundary and padding checks",raw["edges"],flush=True)
    def count(item):
        key,name,params = item
        data,_ = broker(*params,meter,asm[name])
        return key,data
    t = clock()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key,data in pool.map(count,(item for block in jobs for item in block)):
            raw["counts"][key] = data
    raw["trace_ns"] = clock()-t
    print("Traced",len(raw["counts"]),"complete pairs",flush=True)
    if timing:
        # No competing jobs from this harness. Rotate within each input,
        # alternating forward and reverse order. Include launch and checking.
        t = clock()
        for r in range(3):
            for b,block in enumerate(jobs):
                k = (b+5*r)%len(block)
                seq = block[k:]+block[:k]
                for key,_,params in (seq if (b+r)%2 == 0 else reversed(seq)):
                    _,ns = broker(*params)
                    raw["timing"].setdefault(key,[]).append(ns)
            print("Untraced pass",r+1,flush=True)
        raw["timing_ns"] = clock()-t
    for group,rows in raw["fixtures"].items():
        for j,row in enumerate(rows):
            check(digest((root/group/str(j)/"rows").read_bytes())==row["sha256"],"input changed")
    check(raw["sources"] == inputs(),"source drift")
    raw["overall_ns"] = clock()-start
    return raw
