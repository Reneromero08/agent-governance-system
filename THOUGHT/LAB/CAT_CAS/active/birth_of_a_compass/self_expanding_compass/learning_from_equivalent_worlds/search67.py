"""Expose only the order of legal opening moves in the inherited planner.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from hashlib import sha256
from types import FunctionType
import subprocess
import numpy as np
from source67 import require
import origin66
from school65 import weight
from school66 import need
from plan65 import FIELDS,prepare
from replay65 import replay


def extension():
    raw = origin66.extension()
    def patch(a,b):
        nonlocal raw
        require(raw.count(a)==1,"opening hook")
        raw = raw.replace(a,b)
    patch(b"vector<int> used;", b"""vector<int> used, opening, attempted;
    vector<Cost> ends;""")
    patch(b"if(requested>=0) a=requested;", b"""if(requested>=0) a=requested;
        int l;
        if(!(cin>>l) || l<0 || l>2*n) throw 2;
        while(l--){
            int j;
            if(!(cin>>j) || j<0 || j>=2*n) throw 3;
            opening.push_back(j);
        }""")
    patch(b"partial_sort(best.begin(),best.begin()+count,best.end());",
          b"""if(t==k && !opening.empty()){
            vector<Key> chosen;
            for(int j:opening){
                auto it=find_if(best.begin(),best.end(),[j](const Key& x){return get<3>(x)==j;});
                if(it==best.end()) throw 4;
                chosen.push_back(*it);
            }
            best=chosen;
            count=int(best.size());
        }else partial_sort(best.begin(),best.begin()+count,best.end());""")
    patch(b"tried++;",b"""tried++;
            if(t==k) attempted.push_back(j);""")
    patch(b"used[j%n]=0;",b"""used[j%n]=0;
            if(t==k) ends.push_back(visits);""")
    patch(b"cerr<<conflicts",b"""for(size_t i=0;i<attempted.size();++i)
            cerr<<attempted[i]<<" "<<ends[i]<<" ";
        cerr<<conflicts""")
    return raw


compile_engine = FunctionType(origin66.compile_engine.__code__,
                              dict(origin66.compile_engine.__globals__,extension=extension))


def line(x):
    return (" ".join(map(str,x))+"\n").encode()


class Job:
    def __init__(self,engine,W,D,k):
        exe,code,rank,law,lut = engine
        self.exe,self.W,self.D,self.k,self.lut = exe,W,D,k,lut
        self.m,m = (len(W)*2,)*2
        self.n,n = (len(D),)*2
        self.budget = 3*m*(4+3*k)
        self.payload = prepare(W,D,code)
        self.raw = (np.frombuffer(self.payload,dtype=np.uint8)[::2].reshape(m,2*n)-48).astype(int)
        prices = [weight(rank,4,t) for t in range(k)]
        require(prices==[3*t for t in range(k)] and rank[-1]==1,"pressure")
        header = [m,n,k,3,0,0,rank[-1],1,self.budget]+prices
        pairs = [need(law,i,j) for i,j in ((1,1),(1,2),(2,2))]
        self.prefix = line(header)+self.payload+line(pairs+[0]+[1]*m)

    def check(self,a,tree):
        return replay(self.lut,self.W,self.D,self.k,a,tree,0,"full")

    def solve(self,a,order=()):
        require(len(order)==len(set(order)) and 0<=a<self.n,"invalid opening")
        data = self.prefix+line([a,len(order),*order])
        p = subprocess.run([str(self.exe)],input=data,capture_output=True,check=True)
        first,rest = p.stdout.split(b"\n",1)
        z = dict(zip(FIELDS,map(int,first.split()),strict=True))
        require(a==z["ref"] and z["root"]==z["ok"]==int(z["nodes"]>0) and
                z["visits"]<=self.budget and z["tried"]==z["nodes"]+z["discarded"],"execution")
        tree = np.zeros((1+z["nodes"],5),dtype=np.int32)
        if rest:
            tree[1:] = np.fromstring(rest,sep=" ",dtype=np.int32).reshape(z["nodes"],5)
        log = list(map(int,p.stderr.split()))
        tried,ends = log[:-self.m-2:2],log[1:-self.m-2:2]
        require(len(tried)==len(ends) and (not order or list(order[:len(tried)])==tried)
                and (not ends or ends[-1]==z["visits"]),"trace")
        z.update(dead=log[-self.m-2],exposed=log[-self.m-1],anchor_scores=self.m*self.n,
                 relative=2*self.m*self.n,bytes_in=len(data),bytes_out=len(p.stdout)+len(p.stderr))
        out = self.check(a,tree) if z["ok"] else {}
        return dict(work=z,tried=tried,ends=ends,plan=sha256(p.stdout).hexdigest(),events=out),tree
