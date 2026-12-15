"""Run the controller from public inputs and evaluate only completed trees.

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
from source68 import require,digest
from contest67 import charge,move
from audit67 import numbers
from fold68 import solve
from policy68 import route,reside,view,loss,DEFAULT,PILOT
from search67 import Job


class Arena:
    def __init__(self,job,p,law,work):
        self.job = job
        self.exchange,self.law,self.work = p,law,work
        self.views,self.cache = {},{}
        self.inputs = digest([job.raw.tolist(),job.k])

    def run(self,a,seq=(),profile=DEFAULT[-3:],fold=False,strict=True):
        key = (a,tuple(seq),tuple(profile),fold,strict)
        if key not in self.cache:
            cert = self.inspect(a)[1] if fold else []
            data,T = solve(self.job,a,seq,profile,cert,strict)
            charge(self.work,data)
            self.cache[key] = (data,T)
        return self.cache[key]

    def inspect(self,a):
        if a not in self.views:
            self.views[a] = view(self.job,a,self.law)
            self.work.update(view=1,rank_labels=self.job.m*2*self.job.n,
                             map_labels=self.job.m*2*self.job.n)
        return self.views[a]

    def convert(self,a,data,T):
        return move(self.work,self.job,a,T,self.exchange,data["events"])

    def action(self,a,h,program,variant,failed=None,previous=None,step=0):
        j = self.job
        n = j.n
        legal,table = self.inspect(a)
        if failed is not None:
            require(legal[:len(failed["tried"])]==failed["tried"],"first rank")
        seed = int(self.inputs,16)+31*a+1009*step
        q = route(legal,n,h,program,variant,seed,failed,previous)
        profile = program[-3:]
        extra = 0
        if variant=="reciprocal":
            reverse = {b:numbers(j.raw,b,j.k).index(a) if b<n else 2*n for b in q}
            extra = sum(b<n for b in q)*j.m*2*n
            self.work.update(reverse_labels=extra)
            q = sorted(q,key=reverse.get)[:3]
        if variant in ("forward","wide","reciprocal","flat","just_fold"):
            profile = DEFAULT[-3:]
        if variant=="pilot":
            profile = PILOT[-3:]
        folding = variant not in ("forward","wide","unfolded","reciprocal")
        use = bool(folding and table)
        labels = j.m*2*n*(1+folding)+extra
        record = dict(a=a,proposed=q,profile=profile,memory=digest(h),fold=int(use),
                      eligible=len(legal),setup=labels,ok=0,work=0,labels=labels)
        if not q:
            return record,None,None
        data,T = self.run(a,q,profile,use)
        z = data["work"]
        bill = z["visits"]+z["images"]
        require(bill<=j.budget,"charged limit")
        record.update(ok=z["ok"],work=bill,labels=labels+z["checks"]+z["labels"],
                      visits=z["visits"],images=z["images"],charged_tests=z["tests"],tried=data["tried"],
                      nodes=z["nodes"],events=data["events"].get("events",0),plan=data["plan"],
                      spent=z["exhausted"],shifted=z["folds"])
        if z["ok"]:
            record.update(opening=int(T[1,0]))
        return record,data,T

    def repair(self,a,first,program,variant):
        require(not first["work"]["ok"],"backup already solved")
        h = loss(first,self.job.n)
        if variant=="just_fold":
            program = DEFAULT
        rec,_,_ = self.action(a,h,program,variant,first)
        return rec

    def explore(self,a,b,program,variant,steps):
        # At the new anchor the observation is just a frequency
        # vector of previously visited references. No plans or labels.
        visited = [a]
        known = {tuple(sorted((a,b)))}
        sequence = []
        for i in range(steps):
            loc = b
            h = reside(visited,self.job.n)
            r,data,T = self.action(loc,h,program,variant,previous=visited[-1],step=i)
            sequence.append(r)
            if not r["ok"] or r["opening"]>=self.job.n:
                break
            b,proof = self.convert(loc,data,T)
            edge = tuple(sorted((loc,b)))
            r.update(transfer=proof["converted"],novel=int(edge not in known),
                     instant=int(b==visited[-1]),new_site=int(b not in visited and b!=loc))
            known.add(edge)
            visited.append(loc)
        return sequence


def new(engine,case,p,law,work):
    W,D,k,a,_ = case
    arena = Arena(Job(engine,W,D,k),p,law,work)
    first,T = arena.run(a)
    return arena,first,T


def score(code,problems,steps):
    repair = walk = novel = work = labels = calls = 0
    for arena,first,a,b in problems:
        if b is None:
            rows = [arena.repair(a,first,code,"policy")]
            repair += rows[0]["ok"]
        else:
            rows = arena.explore(a,b,code,"policy",steps)
            walk += sum(x["ok"] for x in rows)
        calls += len(rows)
        novel += sum(x.get("novel",0) for x in rows)
        work += sum(x["work"] for x in rows)
        labels += sum(x["labels"] for x in rows)
    return dict(solves=repair,walk=walk,novel=novel,work=work,labels=labels,calls=calls)
