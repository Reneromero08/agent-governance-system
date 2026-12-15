"""Compile an instrumented version of the frozen engine without writing its source.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np
from source66 import parent,require,pin,PARENT
from plan65 import FIELDS
from school65 import weight
from school66 import need

ENGINE = "3109a4b7abc8a0f096340784182c61ed9c18b35f58ee29b3a8b0d6c96a00d993"


def extension():
    src = PARENT/"solver65.cpp"
    require(pin(src)==ENGINE,"solver drift")
    program = src.read_text()

    def patch(a,b):
        nonlocal program
        require(program.count(a)==1,"anchor drift")
        program = program.replace(a,b)

    patch("    vector<int> used;", """    vector<int> used;
    vector<Cost> losses;
    vector<int> priority;
    Cost conflicts=0, exposed=0;
    int cc=0,cs=0,ss=0,adjust=0;""")
    patch("        limits();", """        losses.resize(m);
        priority.resize(m);
        if(!(cin>>cc>>cs>>ss>>adjust)) return 5;
        for(int& w:priority) if(!(cin>>w) || w<1 || w>64) return 6;
        limits();""")
    # Count how often each message is trapped with competing
    # hypotheses. A tie under a bounded search is not an impossibility.
    patch("        int count=min(width,int(best.size()));", """        if(best.empty()){
            ++conflicts;
            exposed+=a+b;
            for(int v:s.clean) losses[v]+=cc*(a-1)+cs*b;
            for(int v:s.spent) losses[v/4]+=ss*(b-1)+cs*a;
        }
        int count=min(width,int(best.size()));""")
    patch("        vector<Split> hist(2*n);", """        vector<Split> hist(2*n);
        vector<Split> credit;
        if(adjust){
            credit.resize(2*n);
            for(int i:s.clean)
                for(int j=0;j<2*n;j++) credit[j].clean[values[i][j]]+=priority[i];
            for(int u:s.spent)
                for(int j=0;j<2*n;j++) credit[j].spent[(values[u/4][j]+(u&3))&3]+=priority[u/4];
        }""")
    # Scores can change. Legality, depth, volume and validation cannot.
    patch("                Cost d=Cost(pressure[r])*x+z;", """                Cost d=Cost(pressure[r])*x+z;
                if(adjust) d=Cost(pressure[r])*credit[j].clean[y]+credit[j].spent[y];""")
    patch("        return 0;", """        cerr<<conflicts<<" "<<exposed;
        for(Cost x:losses) cerr<<" "<<x;
        cerr<<"\\n";
        return 0;""")
    return program.encode()


def compile_engine():
    path = Path(os.environ["AGS_LAB_SCRATCH"]).resolve(strict=True)
    fs = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(path)],text=True).strip()
    require(fs and fs not in ("ramfs","tmpfs"),"managed disk Scratch required")
    exe = path/("repair66-"+str(os.getpid()))
    require(not exe.exists(),"occupied")
    subprocess.run(["g++","-std=c++20","-O3","-Wall","-Wextra","-Werror","-march=native",
                    "-x","c++","-","-o",str(exe)],check=True,input=extension())
    return exe


def trial(exe,payload,m,n,k,rank,law,alpha=None,arm="learn",width=3):
    require(2<=k<=12 and len(payload)==m*2*n*2 and m<=8192,"matrix")
    prices = [weight(rank,4,t) for t in range(k)]
    square = rank[-1]
    if arm=="peak":
        square = 0
    if arm=="six":
        prices = [6]*k
        square = 1
    budget = 3*m*(4+3*k)
    header = [m,n,k,width,0,0,square,1,budget]+prices
    pairs = [need(law,i,j) for i,j in ((1,1),(1,2),(2,2))]
    obs = pairs+[int(alpha is not None)]+([1]*m if alpha is None else alpha)
    def line(v):
        return (" ".join(map(str,v))+"\n").encode()
    incoming = line(header)+payload+line(obs)
    p = subprocess.run([str(exe)],input=incoming,check=True,capture_output=True)
    first,rest = p.stdout.split(b"\n",1)
    meta = dict(zip(FIELDS,map(int,first.split()),strict=True))
    require(meta["root"]==meta["ok"]==int(meta["nodes"]>0) and
            meta["visits"]<=budget and meta["nodes"]+meta["discarded"]==meta["tried"],
            "solver")
    tree = np.zeros((1+meta["nodes"],5),dtype=np.int32)
    if rest:
        tree[1:] = np.fromstring(rest,sep=" ",dtype=np.int32).reshape(meta["nodes"],5)
    conflicts,exposed,*loss = map(int,p.stderr.split())
    require(len(loss)==m and min(loss)>=0,"failure telemetry")
    work = dict(meta,visit_limit=budget,values=2*m*n,anchor_scores=m*n,relabeled=2*m*n,
                tree_bytes=20*meta["nodes"],binary_input=len(incoming),output=len(p.stdout)+len(p.stderr),
                conflicts=conflicts,exposed=exposed,extra=meta["labels"]*int(alpha is not None))
    return work,tree,hashlib.sha256(p.stdout).hexdigest(),loss


def boost(loss,scale=8):
    # Price repeated collisions relative to this run's largest exposure.
    peak = max(1,max(loss))
    return [1+(scale*x+peak//2)//peak for x in loss]
