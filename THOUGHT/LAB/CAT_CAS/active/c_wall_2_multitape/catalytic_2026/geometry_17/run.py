"""Measure the readout bottleneck and verify optimized B5 chains in QEMU.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs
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

HERE = Path(__file__).resolve().parent
SEQ = HERE.parent / "geometry_sequence"
HOST = HERE.parent / "geometry_speed/run.py"
PINS = {
    SEQ / "run.py": "3b80f7e9a20ffc87f5952191684193c2752100ffd4788e7d99474a26629500de",
    SEQ / "guest.c": "e224b03124ed89fadc18a30f1db8a93fefe1616bdebdce6e35e63e4f868d0d7b",
    SEQ / "sequence.h": "a040638fbd76edf8eb85f57bdd6712aacd04797fe84a6cac165aaaa912396d9d",
    HOST: "fc944b33474c8369d4212047f95259f1f02aff65f6abe8b7a6c926c2a1aff807",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sources():
    for path, digest in PINS.items():
        require(sha(path)==digest, f"input changed: {path}")
    return runpy.run_path(str(SEQ / "run.py")), runpy.run_path(str(HOST))


def read_tables(work):
    text = (work / "b5_tables.h").read_text()

    def field(key):
        body = text.split(" B5_" + key + "[")[1].split("=", 1)[1].split(";")[0]
        return json.loads(body.replace("{", "[").replace("}", "]"))
    off, flat = field("F_OFF"), field("F_MONS")
    polys = [flat[i:j] for i, j in zip(off, off[1:])]
    require(list(map(len, polys)) == [4005, 1090, 1867, 2487, 3173, 3884], "ANF counts")
    return polys, field("A"), field("GL_FWD"), field("GL_INV")

def map_rows(rows, x):
    return sum(((v & x).bit_count() & 1) << i for i, v in enumerate(rows))


def emit_tables(work, host):
    polys, a, forward, inverse = read_tables(work)
    matrices = [m for pair in zip(forward, inverse) for m in pair]
    sizes = {}
    with (work / "fixed.inc").open("w") as out:
        def table(name, kind, rows):
            n = len(rows[0])
            require(all(len(row)==n for row in rows), "row shape")
            sizes[name] = len(rows)*n*{"U":4, "uint16_t":2, "uint8_t":1}[kind]
            print(f"static const {kind} {name}[][{n}] = {{", file=out)
            for row in rows:
                print("{" + ",".join(map(str, row)) + "},", file=out)
            print("};", file=out)
        truth = [host["truth"](17, f) for f in polys]
        table("bits", "uint8_t", truth)
        for lo in (7, 8, 9):
            # Each high monomial owns a polynomial on the low coordinates.
            # Share identical low polynomials across all slots and high masks.
            library, ids = {}, []
            for f in polys:
                rows = [0]*(1 << (17-lo))
                for m in f:
                    rows[m >> lo] ^= 1 << (m % (1<<lo))
                ids.append([library.setdefault(row, len(library)) for row in rows])
            require(len(library) < 65536, "index size")
            table(f"id{lo}", "uint16_t", ids)
            table(f"coef{lo}", "uint8_t",
                  [host["truth"](lo, list(host["masks"](v))) for v in library])
        for width, chunks in [(6, (6, 6, 5)), (9, (9, 8))]:
            rows = []
            for mat in matrices:
                parts, offset = [], 0
                for d in chunks:
                    parts.extend(map_rows(mat, x<<offset) for x in range(1<<d))
                    offset += d
                rows.append(parts)
            table(f"mix{width}", "U", rows)
        shifts = []
        for cols in a:
            row = []
            for x in range(32):
                v = 0
                for i,c in enumerate(cols):
                    if x & (1<<i):
                        v ^= c
                row.append(v)
            shifts.append(row)
        table("shifts", "U", shifts)
    return sizes


def compile_guest(work, index, source, flags=()):
    elf = work / f"guest-{index}.elf"
    subprocess.run(["gcc", "-m32", "-ffreestanding", "-O2", "-nostdlib", "-fno-pie", "-no-pie",
                    "-Wall", "-Wextra", "-Werror", f"-DBOOT={index}", "-DREPEATS=7", *flags,
                    f"-I{work}", "-T", work / "mb_link.ld", work / "mb_entry.S", HERE / source,
                    "-o", elf], check=True)
    segments = subprocess.check_output(["readelf", "-lW", elf], text=True)
    loads = [line.split() for line in segments.splitlines() if line.strip().startswith("LOAD ")]
    require(loads and "RWE" not in segments and
            all(int(row[2],16)+int(row[5],16)<=0x200000 for row in loads), "segment bounds")
    return elf


def loaded_digest(elf):
    # Linker string tables can contain per-build temporary assembler filenames.
    raw = elf.read_bytes()
    require(raw[:6]==b"\x7fELF\x01\x01", "expected little-endian ELF32")
    entry, start = struct.unpack_from("<II",raw,24)
    stride, count = struct.unpack_from("<HH",raw,42)
    digest = hashlib.sha256(struct.pack("<I",entry))
    for k in range(count):
        hdr = raw[start+k*stride:start+(k+1)*stride]
        kind, off, _, _, n = struct.unpack_from("<IIIII",hdr)
        if kind==1:
            digest.update(hdr)
            digest.update(raw[off:off+n])
    return digest.hexdigest()


def boot(work, profile, index):
    import time
    require(profile==["qemu-system-x86_64", "-kernel", None, "-display", "none",
                      "-serial", "stdio", "-monitor", "none", "-no-reboot",
                      "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"], "Lab profile mismatch")
    if index>=10:
        plan = index%3
        elf = compile_guest(work,index,"wall.c",(f"-DPLAN={plan}",work/f"kernel-{plan}.o"))
    else:
        elf = compile_guest(work, index, "verify.c" if index==0 else "bench.c")
    cmd = list(profile)
    cmd[2] = str(elf)
    before = time.monotonic()
    p = subprocess.run(["nice", "-n", "10", "ionice", "-c", "3", *cmd],
                       cwd=work, stdin=subprocess.DEVNULL, capture_output=True, timeout=25, text=True)
    secs = round(time.monotonic()-before, 4)
    log = work / f"boot-{index}.txt"
    log.write_text(p.stdout)
    require(p.returncode==1 and not p.stderr and p.stdout.startswith("BEGIN ")
            and p.stdout.splitlines()[-1].startswith("PASS "),
            f"guest {index}: {p.returncode} {p.stderr[-250:]} {p.stdout[-250:]}")
    print(index, secs, p.stdout.splitlines()[-1], flush=True)
    return dict(index=index, elapsed_s=secs, elf=sha(elf), loaded=loaded_digest(elf), serial=sha(log), status=p.returncode)


# Values after the label are readout split, GL chunk, shift table, original
# physical layout, unroll. Repeated controls share the same compiled function.
ARMS = [
    ("cells",),
    ("prior",),
    ("duplicate",),
    ("mix_only", 0, 6, 0, 0, 0,),
    ("read_only", 17, 0, 0, 0, 0,),
    ("both", 17, 6, 0, 0, 0,),
    ("shift", 17, 6, 1, 0, 0,),
    ("wide", 17, 9, 1, 0, 0,),
    ("expand6", 17, 6, 1, 0, 1,),
    ("expand9", 17, 9, 1, 0, 1,),
    ("compact7", 7, 6, 1, 0, 0,),
    ("compact8", 8, 6, 1, 0, 0,),
    ("compact9", 9, 6, 1, 0, 0,),
    ("compact9u", 9, 6, 1, 0, 1,),
    ("original_fast", 17, 6, 1, 1, 0,),
    ("strict_native", 17, 9, 1, 0, 1,),
    ("prior_native",),
    ("check_fast", 17, 9, 1, 0, 1,),
]
NAMES = [arm[0] for arm in ARMS]
CASES = ["active", "mixed", "inactive"]


def variants(work):
    aliases = {"duplicate":"prior", "check_fast":"expand9",
               "strict_native":"expand9", "prior_native":"prior"}
    code = []
    for name, *args in ARMS:
        if args and name not in aliases:
            code.append(f"VARIANT({name},{','.join(map(str, args))})")
    funcs = [aliases.get(n,n) for n in NAMES]
    layout = [0 if n in ("cells", "original_fast") else 2 if n.endswith("_native") else 1
              for n in NAMES]
    code.append(f"#define COUNT {len(NAMES)}")
    code.append("static operation const functions[COUNT]={" + ",".join(funcs) + "};")
    code.append("static const U layout[COUNT]={" + ",".join(map(str,layout)) + "};")
    (work / "variants.inc").write_text("\n".join(code)+"\n")

def standalone(work):
    sizes = {}
    for plan in range(3):
        obj = work / f"kernel-{plan}.o"
        subprocess.run(["gcc", "-m32", "-ffreestanding", "-O2", "-fno-pie", "-Wall", "-Wextra",
                        "-Werror", "-Wno-unused-function", f"-DPLAN={plan}", f"-I{work}", "-c",
                        HERE / "kernel.c", "-o", obj], check=True)
        sections = subprocess.check_output(["size", "-A", obj], text=True)
        rows = {s.split()[0]:int(s.split()[1]) for s in sections.splitlines() if s.startswith(".")}
        require(rows[".data"]==rows[".bss"]==0, "unexpected mutable storage")
        sizes[plan] = dict(sections=rows, sha256=sha(obj))
    return sizes


WALL = [12, 13, 14, 16, 17, 15, 20, 18, 19]
FILES = ("kernel.c", "bench.c", "optimized.h", "verify.c", "wall.c")
MASK = (1<<32)-1


def parse(index, lines, seq):
    digest = seq["tape_digest"]()
    require(lines[0]==f"BEGIN {index} {digest}" and len(lines)==23, "start or length")
    tail = lines[-1].split()
    require(len(tail)==4 and tail[:2]==["PASS", str(8*3*len(ARMS)*256)]
            and tail[-1]==digest, "prefix count or whole-tape SHA")
    cases, seed, cursor = [2,3,4], 0xd31f75b1 ^ ((index*0x9e3779b9)&MASK), 1
    out = {name:[] for name in CASES}
    flips = {name:0 for name in CASES}
    for rep in range(8):
        seed = seq["permute"](cases,seed)
        for sc in cases:
            seed = seq["step"](seed)
            if not rep:
                continue
            fields = lines[cursor].split()
            cursor += 1
            require(fields[0]=="PAIR" and len(fields)==7+2*len(ARMS), "bad timing row")
            v = list(map(int,fields[1:]))
            local, expected, count = seq["oracle"](sc, seed)
            name = CASES[sc-2]
            flips[name] += count
            require(v[:6]==[sc,rep,*expected], "reference, order or input mismatch")
            order = list(range(len(ARMS)))
            seq["permute"](order,local)
            require(order==v[6::2] and all(0<x<=MASK for x in v[7::2]), "invalid arm or ticks")
            out[name].append({NAMES[i]:t for i,t in zip(order,v[7::2])})
    return out, flips, int(tail[2])


def compare(runs):
    med = statistics.median
    out = {}
    for name in CASES:
        groups = [run[name] for run in runs]
        rows = [r for group in groups for r in group]
        summary = out[name] = {}
        for arm in NAMES:
            times = [r[arm]/256 for r in rows]
            v = summary[arm] = dict(ticks=round(med(times),3))
            for ref in ["prior","cells","prior_native","expand9","read_only","shift"]:
                by_boot = [med(r[ref]/r[arm] for r in group) for group in groups]
                all_pairs = [r[ref]/r[arm] for r in rows]
                q = statistics.quantiles(all_pairs,method="inclusive")
                fields = dict(ratio=round(med(by_boot),5), boots=[round(x,5) for x in by_boot],
                              iqr=[round(q[0],5),round(q[2],5)])
                if ref=="prior" or (ref,arm) in [
                    ("cells","original_fast"),("prior_native","strict_native"),
                    ("expand9","check_fast"),("read_only","both"),("shift","expand9"),
                    ("cells","expand9"),("cells","compact9")]:
                    v[ref+"_over_arm"] = fields
    return out


def report(work):
    seq, _ = sources()
    env = json.loads((work/"environment.json").read_text())
    require(env["sources"]=={name:sha(HERE/name) for name in FILES}, "guest source mismatch")
    digest = seq["tape_digest"]()
    boots, wall, timers, counts = [], [[],[],[]], [], []
    require([b["index"] for b in env["boots"]]==list(range(9))+WALL,"boot order")
    state, control = 0x97014b23, 2166136261
    for _ in range(256):
        state, fields, _ = seq["oracle"](2,seq["step"](state))
        for value in (fields[3],fields[2]):
            control = ((control^value)*16777619)&MASK
    for b in env["boots"]:
        ix = b["index"]
        path = work/f"boot-{ix}.txt"
        require(b["status"]==1 and sha(path)==b["serial"], "serial receipt")
        lines = path.read_text().splitlines()
        if ix==0:
            require(lines==["BEGIN VERIFY",f"PASS VERIFY 786432 1310720 160 372912 {digest}"],
                    "exhaustive verification failed")
        elif ix in WALL:
            require(lines==[f"BEGIN WALL {ix%3}",f"PASS WALL 65536 {control} {digest}"],
                    "host clock series mismatch")
            require(b["elapsed_s"]>0, "bad elapsed time")
            wall[ix%3].append(b["elapsed_s"])
        else:
            data, flips, timer = parse(ix,lines,seq)
            boots.append(data)
            timers.append(timer)
            counts.append(flips)
    require(all(sum(row[c] for row in counts[3:])>0 for c in CASES[:2]), "no positive cases")
    med = statistics.median
    result = dict(sha256=digest, empty_ticks=timers, flips=counts,
                  smallest_batch=min(t for b in boots for case in b.values() for row in case
                                     for t in row.values()), pilot=compare(boots[:3]),
                  confirmation=compare(boots[3:]), wall_seconds=wall,
                  wall_medians=[med(values) for values in wall],
                  wall_speedup=[round(med(wall[0])/med(values),4) for values in wall])
    for case, d in result["confirmation"].items():
        print(case, {k:d[k]["prior_over_arm"]["ratio"] for k in
                     ("duplicate","read_only","compact9","expand9")})
    print("End-to-end ratios",result["wall_speedup"])
    return json.dumps(result,sort_keys=True,indent=2)+"\n"


def metadata(work, profile, tables, sizes, boots):
    env = dict(profile=profile, affinity=sorted(os.sched_getaffinity(0)),
               compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
               qemu=subprocess.check_output(["nice","-n","10","ionice","-c","3",
                                             profile[0],"--version"],text=True).splitlines()[0],
               sources={name:sha(HERE/name) for name in FILES}, boots=boots, tables=tables,
               kernels=sizes, generated={f:sha(work/f) for f in
                                        ["b5_tables.h","fixed.inc","variants.inc","grouped.inc","original.inc"]})
    (work/"environment.json").write_text(json.dumps(env,indent=2,sort_keys=True)+"\n")
    (work/"results.json").write_text(report(work))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="Replay the saved logs without QEMU")
    parser.add_argument("--scratch", type=Path, default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--build-only", action="store_true", help="Build all three standalone objects")
    args = parser.parse_args()
    if args.verify:
        require(report(HERE)==(HERE/"results.json").read_text(), "summary mismatch")
        print("Checked 18 serial records and all timing summaries")
        return
    if not __debug__ or not args.scratch or not args.scratch.is_dir():
        parser.error("use managed disk scratch with Python assertions enabled")
    root = args.scratch.resolve()
    fs = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",root],text=True).strip()
    require(fs in ("ext4","xfs","btrfs") and re.fullmatch(r"[a-zA-Z0-9_./ -]+",str(root)),
            "expected managed local disk scratch")
    work = Path(tempfile.mkdtemp(prefix="b5-",dir=root))
    os.environ.update(TMPDIR=str(work), TMP=str(work), TEMP=str(work))
    if args.cpu is not None:
        os.sched_setaffinity(0,{args.cpu})
    print(work,flush=True)
    seq, host = sources()
    profile = seq["generate"](work)
    tables = emit_tables(work,host)
    variants(work)
    sizes = standalone(work)
    if args.build_only:
        print(json.dumps(sizes,indent=2))
        return
    boots = [boot(work,profile,i) for i in list(range(9))+WALL]
    metadata(work,profile,tables,sizes,boots)


if __name__=="__main__":
    main()
