"""Test the portable R601 stage expressions with a 32-bit constant evaluator.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: close every borrowed pair and compare the C chain to interpreter checkpoints
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 routable dirty words and a 96-word protected suffix
TAPE-NATIVE LOOP: conjugate an input translation, extract a pair, invert and check each word
REPRO: python3 -B v16/check_reversible.py
HARDWARE DEPENDENCY: none
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
from reversible import HERE, initial, payload, require

HEADER = HERE / "reversible.h"
MODEL = HERE / "reversible_receipt.json"
ARGS = ["nice", "-n", "15", "ionice", "-c", "3", "g++", "-pipe", "-m32", "-std=c++20",
        "-ffreestanding", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c++",
        "-fconstexpr-ops-limit=1800000000", "-fconstexpr-loop-limit=1100000",
        "-fconstexpr-cache-depth=1", "-"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bound():
    resource.setrlimit(resource.RLIMIT_AS, (1024**3,1024**3))


def evaluate(code):
    subprocess.run(ARGS, input=code, text=True, preexec_fn=bound, timeout=180, check=True)
    return digest(code.encode())


def source():
    # Only the constant evaluator removes volatile. Production must observe
    # actual reads and writes when recovering a value from the tape.
    text = HEADER.read_text().replace("volatile ", "")
    return re.sub("^static ", "static constexpr ", text, flags=re.MULTILINE)


def controls():
    code = source()
    stage = code[code.index("static constexpr int r60_stage"):code.index("#endif")]
    omit_undo = "    *u=*u-x;\n    *v=*v-y;"
    omit_input = "    *u=*u+x;\n    *v=*v+y;"
    require(stage.count(omit_undo)==stage.count(omit_input)==1,"Missing fault site")
    damaged = stage.replace(omit_undo, "")
    code += "\n"+damaged.replace("r60_stage", "no_undo")
    code += damaged.replace(omit_input, "").replace("r60_stage", "no_translation")
    return evaluate(code+r"""
constexpr bool checks() {
    uint32_t a=0xffffffffU,b=0x80000000U;
    R60Pair pair={3,5};
    R60Map m={1,2,3,7};
    uint8_t empty[1]={};
    if (r60_compile(empty,0,&m) || r60_compile(empty,129,&m)) return false;
    if (r60_stage(&a,&a,m,&pair) || r60_stage(&a,&b,{0,0,0,0},&pair)) return false;
    if (no_undo(&a,&b,m,&pair) || a!=0xffffffffU || b!=0x80000000U ||
        pair.x!=3 || pair.y!=5) return false;
    if (no_translation(&a,&b,m,&pair) || a!=0xffffffffU || b!=0x80000000U ||
        pair.x!=3 || pair.y!=5) return false;
    return r60_stage(&a,&b,m,&pair) && a==0xffffffffU && b==0x80000000U &&
           pair.x==13 && pair.y==44;
}
static_assert(checks());
static_assert(sizeof(R60Map)==16 && sizeof(R60Pair)==8 && sizeof(R60Route)==12);
""")


def chain(blocks):
    record = json.loads(MODEL.read_bytes())
    for name in ("reversible.py","reversible.h"):
        require(digest((HERE/name).read_bytes())==record["sources"][name],"Source drift")
    r = record["result"]
    seed,length,steps = r["seed"],r["length"],r["steps"]
    blob = payload(seed,length,steps)
    require((seed,length,steps)==(0x601ca71,32,1_000_000) and
            digest(blob)==r["workload_sha256"] and r["before"]==r["after"],"Workload drift")
    start = list(initial(seed,length)[0])
    points = [[0,*start],*r["checkpoints"]]
    require(r["initial"]==r["reverse"]==start and points[-1][1:]==r["last"] and
            [p[0] for p in points]==list(range(0,steps+1,50_000)), "Bad trace")
    code = source()+"\nconstexpr uint8_t bytes[]={"+",".join(map(str,blob))+"};\n"
    code += "struct Point { uint32_t k,s,x,y; };\nconstexpr Point points[]={\n"
    code += "".join("{"+",".join(str(w)+"U" for w in p)+"},\n" for p in points)+"};\n"
    code += f"constexpr uint32_t seed={seed}U;\n"
    code += r"""
constexpr bool run(uint32_t first, uint32_t end) {
    R60Map maps[16]={};
    uint32_t n=r60_load(bytes+8);
    if (r60_load(bytes+4)!=points[20].k || r60_load(bytes+12)!=points[0].s ||
        r60_load(bytes+16)!=points[0].x || r60_load(bytes+20)!=points[0].y) return false;
    for (uint32_t p=0; p<16; ++p)
        if (!r60_compile(bytes+24+4*n*p,n,&maps[p])) return false;
    uint32_t tape[4096]={}, z=seed;
    for (unsigned i=0; i<4096; ++i) tape[i]=z=z*1664525U+1013904223U;
    uint32_t s=points[first].s, k=points[first].k;
    R60Pair v={points[first].x,points[first].y};
    for (unsigned p=first+1; p<=end; ++p) {
        while (k<points[p].k) {
            s=r60_next(s);
            R60Route r=r60_route(s);
            if (r.i>=4000 || r.j>=4000 || r.program>=16 ||
                !r60_stage(&tape[r.i],&tape[r.j],maps[r.program],&v)) return false;
            ++k;
        }
        if (s!=points[p].s || v.x!=points[p].x || v.y!=points[p].y) return false;
    }
    z=seed;
    for (unsigned i=0; i<4096; ++i) {
        z=z*1664525U+1013904223U;
        if (tape[i]!=z) return false;
    }
    return true;
}
"""
    units = []
    for block in range(blocks):
        first,end = block*(20//blocks),(block+1)*(20//blocks)
        units.append(evaluate(code+f"static_assert(run({first},{end}));\n"))
    return units


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, choices=(1,2,4,5,10,20), default=20)
    opts = parser.parse_args()
    report = dict(scope="G++ C++20 constant evaluation of C expressions without volatile. No executable.",
                  tool=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                  sources={p.name:digest(p.read_bytes()) for p in
                           [Path(__file__),HEADER,HERE/"reversible.py",MODEL]},
                  controls_sha256=controls(), assertions=["length 0","length 129","alias","singular",
                  "suppress undo","suppress translation","successful recovery"],
                  blocks=opts.blocks,steps_per_block=1_000_000//opts.blocks,
                  checkpoint_stride=50_000, inputs_sha256=chain(opts.blocks))
    print(json.dumps(report,indent=2,sort_keys=True))
