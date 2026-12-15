"""Expose the public response matrix to a deterministic, bounded tree builder.

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
import os
import subprocess
import numpy as np
from source65 import HERE,require
from school65 import weight

FIELDS = "ok ref root nodes visits tests labels tried copies cuts discarded rejected exhausted cap".split()
LAYOUT = {"base":1,"fixed":2,"early":3,"alternate":4}


def compile_engine():
    path = Path(os.environ["AGS_LAB_SCRATCH"]).resolve(strict=True)
    fs = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(path)],text=True).strip()
    require(fs and fs not in ("ramfs","tmpfs"),"managed disk Scratch required")
    exe = path/("questions65-"+str(os.getpid()))
    require(not exe.exists(),"occupied")
    subprocess.run(["g++","-std=c++20","-O3","-Wall","-Wextra","-Werror","-march=native",
                    str(HERE/"solver65.cpp"),"-o",str(exe)],check=True)
    return exe


def prepare(W,deck,code):
    require(code["pulse"]==1 and code["base"]==[1,1,2] and code["edit"]==[2,1,2],"hardware")
    bit = (np.array(W,dtype=np.int64)[:,None,None]>>np.array(deck))&1
    p = np.hstack([bit@np.asarray(code[name]) for name in ("base","edit")])
    raw = np.stack((p,-p),axis=1).reshape(2*len(W),-1)%4
    buf = np.full((raw.size,2),32,dtype=np.uint8)
    buf[:,0] = 48+raw.ravel()
    return buf.tobytes()


def build(exe,payload,m,n,k,program,arm):
    require(2<=k<=12 and len(payload)==m*2*n*2,"matrix")
    width = 1 if arm in ("greedy","greedy_six","greedy_size","greedy_peak") else 3
    layout = LAYOUT.get(arm,0)
    trust = int(arm=="trusted")
    screen = int(arm!="no_cap")
    square = program[-1]
    prices = [weight(program,4,t) for t in range(k)]
    if arm in ("six","greedy_six","size","greedy_size"):
        prices = [6 if arm.endswith("six") else 1]*k
        square = 1
    elif arm in ("peak","greedy_peak"):
        prices = [3*t for t in range(k)]
        square = 0
    elif arm=="dual":
        prices = [3*t for t in range(k)]
        square = 2
    # Three visits per padded leaf, matched across methods on each panel.
    budget = 3*m*(4+3*k)
    header = [m,n,k,width,layout,trust,square,screen,budget]+prices
    data = (" ".join(map(str,header))+"\n").encode()+payload
    out = subprocess.check_output([str(exe)],input=data)
    first,rest = out.split(b"\n",1)
    meta = dict(zip(FIELDS,map(int,first.split()),strict=True))
    require(meta["root"]==meta["ok"]==int(meta["nodes"]>0) and
            meta["visits"]<=budget and meta["nodes"]+meta["discarded"]==meta["tried"],
            "decoder contract")
    tree = np.zeros((1+meta["nodes"],5),dtype=np.int32)
    if rest:
        tree[1:] = np.fromstring(rest,sep=" ",dtype=np.int32).reshape(meta["nodes"],5)
    work = dict(meta,layout=layout,visit_limit=budget,values=2*m*n,anchor_scores=m*n,
                relabeled=2*m*n,tree_bytes=20*meta["nodes"],binary_input=len(data),output=len(out))
    return work,tree,sha256(out).hexdigest()


def validate_limits(program):
    # Small free-split game with anonymous rows. No trusted formula
    # enters the enumeration of admissible match counts here.
    cap = [1]
    exact = [1]
    for r in range(11):
        a = min(4*cap[-1],4**r)
        while a+3*r*((a+3)//4)>4**r:
            a -= 1
        cap.append(a)
        if r<4:
            # The earlier exact frontier for fixed x allows B spent
            # rows through 4^r-(1+3r)*x. Replay all splits of the clean
            # rows and require the four forced discrepancy counts fit.
            allowed = set()
            for parts in product(range(exact[-1]+1),repeat=4):
                total = sum(parts)
                if all(total-x<=4**r-(1+3*r)*x for x in parts):
                    allowed.add(total)
            require(allowed==set(range(a+1)),"relaxation")
            exact.append(a)
    require(all(weight(program,q,t)==(q-1)*t for t in range(12)
                for q in range(2,13)),"price extrapolation")
    return cap
