"""Extract small recursively reusable proofs from the measured exceptions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh core265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from whole265 import families,N,SRC as BASE
from grade254 import load,check
from peel227 import need,mode,lock,encoded,digest,save

SRC = BASE+("CORE265.md","whole265.json","core265.py")
LIMIT = 200000


class Limit(Exception):
    pass


def bits(groups):
    return [sum(1<<j for j in g) for g in groups]


def first(x):
    return (x & -x).bit_length()-1


class Extractor:
    def __init__(self,groups,limit=LIMIT):
        self.order = sorted(range(len(groups)),key=lambda i:(len(groups[i]),i))
        self.sites = bits(groups)
        self.initial = (1<<len(groups))-1
        self.remove = [0]*N
        for i,k in enumerate(self.order):
            for j in groups[k]:
                self.remove[j] |= 1<<i
        self.memo = {}
        self.nodes = []
        self.ink = []
        self.found = {}
        self.visits = 0
        self.limit = limit

    def issue(self,parent,kids):
        token = (parent,tuple(kids))
        if token not in self.found:
            self.found[token] = len(self.nodes)
            mask = self.sites[parent]
            for kid in kids:
                mask |= self.ink[kid]
            self.ink.append(mask)
            self.nodes.append([parent,*kids])
        return self.found[token]

    def branch(self,rem,depth):
        if not rem:
            return None,[]
        p = self.order[first(rem)]
        if depth==1:
            return self.issue(p,[]),None
        key = rem,depth
        if key in self.memo:
            return self.memo[key],None
        if self.visits>=self.limit:
            raise Limit
        self.visits += 1
        pending = self.sites[p]
        subs = []
        while pending:
            j = first(pending)
            child,ans = self.branch(rem&~self.remove[j],depth-1)
            if child is None:
                return None,[j]+ans
            need(not (self.ink[child]>>j)&1,"Missed site")
            pending &= self.ink[child]
            subs.append(child)
        node = self.issue(p,subs)
        self.memo[key] = node
        return node,None

    def prove(self,depth):
        root,ans = None,None
        try:
            root,ans = self.branch(self.initial,depth)
        except Limit:
            status = "incomplete"
        else:
            status = "list" if ans is not None else "proof"
        used = sorted({node[0] for node in self.nodes})
        return dict(status=status,visits=self.visits,limit=self.limit,nodes=self.nodes,
                    used=used,root=root,answer=ans,depth=depth)


def run():
    groups = families()["active"]
    p = Extractor(groups).prove(7)
    if p["answer"] is not None:
        need(all(set(p["answer"]).intersection(q) for q in groups),"Bad list")
    print(p["status"],p["visits"],len(p["nodes"]),len(p["used"]),p["answer"],flush=True)
    return dict(groups=digest(encoded(groups)),**p)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("core265.json",encoded(dict(inputs=src,**run())),write)
