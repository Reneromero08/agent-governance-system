"""Compile guarded subtree relabeling into the frozen, instrumented engine.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import numpy as np
from source68 import require
import search67
from law68 import match

# The only search hooks are the move limit and an exact conjugacy.
# Drive the quotient by a checked table. Never supply a winning subtree.
def extension():
    raw = search67.extension()
    def patch(a,b):
        nonlocal raw
        require(raw.count(a)==1,"new hook drift")
        raw = raw.replace(a,b)

    patch(b"vector<Cost> ends;",b"""vector<Cost> ends;
    int high=3,low=3,threshold=2,fold=0;
    Bin perm{}, shift{};
    vector<int> mate;
    Cost copies68=0,aliases=0,checks=0,images=0;
    int image(int root){
        if(fold==2 && visits+images>=budget){exhausted=true;return 0;}
        ++images;
        if(root==0) return 0;
        if(root<0) return -1-mate[-1-root];
        Node old=nodes[root-1];  // vector may reallocate
        int v=int(nodes.size());
        nodes.push_back({old[0],0,0,0,0});
        ++copies68;
        for(int y=0;y<4;y++){
            int w=image(old[1+y]);
            nodes[v][1+perm[y]]=w;
        }
        return v+1;
    }
    void validate(){
        for(int v=0;v<4;v++){
            if(perm[v]<0 || perm[v]>=4 || shift[v]<0 || shift[v]>=4) throw 11;
        }
        for(int y=0;y<4;y++){
            if(perm[perm[y]]!=y || shift[shift[y]]!=y || shift[0]!=0) throw 12;
            for(int c=0;c<4;c++){
                if(perm[(y+c)&3]!=((perm[y]+shift[c])&3)) throw 13;
            }
        }
        for(int i=0;i<m;i++){
            int u=mate[i];
            if(u<0 || u>=m || mate[u]!=i) throw 14;
            for(int j=0;j<2*n;j++){
                ++checks;
                if(values[u][j]!=perm[values[i][j]]) throw 15;
            }
        }
    }""")
    patch(b"used[a]=1;",b"""if(!(cin>>high>>low>>threshold>>fold)) throw 16;
        if(fold){
            for(int &y:perm) if(!(cin>>y)) throw 17;
            for(int &u:shift) if(!(cin>>u)) throw 18;
            mate.resize(m);
            for(int &x:mate) if(!(cin>>x)) throw 19;
            validate();
        }
        used[a]=1;""")
    patch(b"if(visits>=budget)",b"if(visits+(fold==2?images:0)>=budget)")
    patch(b"int t,int& root){",b"int t,int& root,bool invariant){")
    patch(b"int count=min(width,int(best.size()));",b"""int limit=(t==k ? width : (t<=threshold ? low : high));
        int count=min(limit,int(best.size()));""")
    patch(b"            for(int y:order){",b"""            Bin solved{};
            for(int y:order){""")
    patch(b"if(!solve(child[y],r,id)){ok=false;break;}",b"""if(invariant && solved[perm[y]]){
                    id=image(nodes[pos][1+perm[y]]);
                    ++aliases;
                    if(exhausted){ok=false;break;}
                }else if(!solve(child[y],r,id,invariant && perm[y]==y)){
                    ok=false;break;
                }
                solved[y]=1;""")
    patch(b"solve(initial,k,root);",b"solve(initial,k,root,fold!=0);")
    patch(b"cerr<<conflicts",b"""cerr<<copies68<<" "<<aliases<<" "<<checks<<" "<<images<<" ";
        cerr<<conflicts""")
    return raw


def compile_engine():
    path = Path(os.environ["AGS_LAB_SCRATCH"]).resolve(strict=True)
    kind = subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(path)],text=True).strip()
    require(kind and kind not in ("tmpfs","ramfs"),"managed scratch")
    exe = path/("walk68-"+str(os.getpid()))
    require(not exe.exists(),"occupied")
    subprocess.run(["g++","-std=c++20","-O3","-march=native","-Wall","-Wextra","-Werror",
                    "-x","c++","-","-o",str(exe)],input=extension(),check=True)
    return exe


def certify(rows,law):
    p = law["replies"]
    shifts = law["offsets"]
    require(sorted(p)==list(range(4)) and sorted(shifts)==list(range(4)) and shifts[0]==0
            and all(p[p[y]]==y and p[(y+d)%4]==(p[y]+shifts[d])%4
                    for y in range(4) for d in range(4)),"invalid relabeling")
    mates = match(rows.tolist(),p)
    if mates is None:
        return []
    require(np.array_equal(rows[mates],np.asarray(p)[rows]),"row mismatch")
    return [*p,*shifts,*mates]


def solve(job,a,seq,profile,table,strict=True):
    top,tail,depth = profile
    require(0<=a<job.n and len(set(seq))==len(seq) and 1<=min(top,tail)<=max(top,tail)<=256,
            "profile")
    mode = (2 if strict else 1) if table else 0
    data = job.prefix+search67.line([a,len(seq),*seq,top,tail,depth,mode,*table])
    p = subprocess.run([str(job.exe)],input=data,capture_output=True,check=True)
    first,rest = p.stdout.split(b"\n",1)
    w = dict(zip(search67.FIELDS,map(int,first.split()),strict=True))
    tree = np.zeros((1+w["nodes"],5),dtype=np.int32)
    if rest:
        tree[1:] = np.fromstring(rest,sep=" ",dtype=np.int32).reshape(w["nodes"],5)
    log = list(map(int,p.stderr.split()))
    cut = len(log)-job.m-6
    made,folds,checks,images,dead,exposed = log[cut:cut+6]
    tried,ends = log[:cut:2],log[1:cut:2]
    require(a==w["ref"] and w["root"]==w["ok"]==int(w["nodes"]>0) and
            w["visits"]+strict*images<=job.budget and w["tried"]+made==w["nodes"]+w["discarded"]
            and (not seq or tried==list(seq[:len(tried)])) and
            (not ends or ends[-1]==w["visits"]),"accounting")
    w.update(made=made,folds=folds,checks=checks,images=images,dead=dead,exposed=exposed,
             relative=job.m*2*job.n,anchor_scores=job.m*job.n,
             bytes_in=len(data),bytes_out=len(p.stdout)+len(p.stderr))
    events = job.check(a,tree) if w["ok"] else {}
    return dict(work=w,events=events,tried=tried,ends=ends,plan=sha256(p.stdout).hexdigest()),tree
