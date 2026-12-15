"""When a list covers all known failures, ask the wave model for a new one.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh live265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import base64
import json
import zlib
from core265 import Extractor,first,Limit,SRC as BASE
from whole265 import families
from compact265 import setup
from pack265 import candidate
from judge265 import integer,Frame
from peel227 import lock,need,digest,encoded,save,mode

SRC = BASE+("LIVE265.md","live265.py","audit265.json","core265.json")
BUDGET,STATES = 192,240000


def compress(data):
    raw = json.dumps(data,separators=(",",":"),ensure_ascii=True).encode("ascii")
    return dict(payload=base64.b64encode(zlib.compress(raw,6)).decode("ascii"),sha=digest(raw),
                bytes=len(raw))


def expand(data):
    raw = zlib.decompress(base64.b64decode(data["payload"],validate=True))
    need(digest(raw)==data["sha"],"Node serialization")
    return json.loads(raw)


class More(Exception):
    pass


class Builder(Extractor):
    def __init__(self,groups,A,T,cs):
        super().__init__(groups,STATES)
        self.groups,self.A,self.T,self.cs = groups,A,T,cs
        self.calls = []
        self.old = len(groups)
        self.rank = list(range(self.old))
        self.seen = set(groups)

    def ask(self,P):
        if len(self.calls)>=BUDGET:
            raise More
        options = []
        trace = []
        for k,c in self.cs.items():
            q,r = candidate(self.A,self.T,c,set(P),k)
            if r:
                options.append((len(r),len(trace),r,q["q"]))
            trace.append([k,q["status"],len(r),q["log"]])
        result = dict(guard=P,trials=trace,chosen=None)
        self.calls.append(result)
        if not options:
            return None
        _,i,r,q = min(options)
        need(r not in self.seen and set(P).isdisjoint(r),"New mask")
        self.seen.add(r)
        idx = len(self.groups)
        result.update(index=idx,chosen=i,q=q,mask=digest(encoded(r)),size=len(r))
        self.groups.append(r)
        self.sites.append(sum(1<<j for j in r))
        self.order.append(idx)
        self.rank.append(idx)
        self.rank.sort(key=lambda x:(len(self.groups[self.order[x]]),self.order[x]))
        self.initial |= 1<<idx
        for j in r:
            self.remove[j] |= 1<<idx
        if len(self.calls)%25==0:
            print("New requests",len(self.calls),self.visits,len(self.nodes),len(r),flush=True)
        return idx

    def search(self,P,d):
        rem = self.initial
        for j in P:
            rem &= ~self.remove[j]
        if rem==0:
            p = self.ask(P)
            if p is None:
                return None,P
            rem = 1<<p
        else:
            p = self.order[next(i for i in self.rank if (rem>>i)&1)]
        if d==1:
            return self.issue(p,[]),None
        key = rem,d
        if key in self.memo:
            return self.memo[key],None
        if self.visits>=self.limit:
            raise Limit
        self.visits += 1
        # Masks can be added below us. A cached proof is reused
        # only if the added supports are disjoint from the path.
        snap = len(self.groups)
        pending = self.sites[p]
        children = []
        while pending:
            j = first(pending)
            sub,ans = self.search(P+(j,),d-1)
            if sub is None:
                return None,ans
            need(not (self.ink[sub]>>j)&1,"Child did not cover chosen time")
            children.append(sub)
            pending &= self.ink[sub]
        node = self.issue(p,children)
        if len(self.groups)==snap:
            self.memo[key] = node
        return node,None

    def trial(self,d):
        root = answer = None
        try:
            root,answer = self.search((),d)
            status = "list" if root is None else "proof"
        except More:
            status = "requests"
        except Limit:
            status = "states"
        if answer is not None:
            need(len(set(answer))==len(answer)<d and all(set(answer).intersection(s)
                 for s in self.groups),"List")
        return dict(root=root,depth=d,answer=answer,status=status,requests=len(self.calls),
                    start=self.old,end=len(self.groups),visits=self.visits,work=self.calls,
                    count=len(self.nodes),dag=compress(self.nodes),groups=digest(encoded(self.groups)))


def run():
    groups = families()["active"]
    A,cs,_ = setup()
    T = integer(Frame())
    original = digest(T.tobytes())
    trials = []
    for d in range(8,11):
        p = Builder(groups,A,T,cs).trial(d)
        trials.append(p)
        print(d,p["status"],p["requests"],p["visits"],p["answer"],p["count"],flush=True)
        if p["status"]!="proof":
            break
    need(original==digest(T.tobytes()),"Returned")
    return dict(trials=trials,cap=STATES,questions=BUDGET)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("live265.json",encoded(dict(inputs=pins,**run())),write)
