"""Make every terminal branch a direct proof by intersection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh meet265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from live265 import Builder,Limit,first,STATES,BUDGET
from confirm265 import SRC as BASE
from judge265 import Frame,integer
from compact265 import setup
from grade254 import load,check
from whole265 import families
from peel227 import mode,save,encoded,need,digest,lock
from judge265 import mask

SRC = BASE+("confirm265.json","meet265.py","MEET265.md")
NODES = 240000


def previous(T):
    r = load("confirm265.json")
    check(r["inputs"])
    need(r["admissible"],"Unverified bank")
    groups = families()["active"]
    for trial in load("live265.json")["trials"]:
        for b in trial["work"]:
            if b["chosen"] is not None:
                groups.append(tuple(mask(T,b["q"]["point"])))
    need(len(groups)==577 and digest(encoded(groups))==r["groups"],"Earlier bank")
    return groups


class Intersect(Builder):
    pairs = 0
    truncated = False

    def issue(self,p,kids):
        if len(self.nodes)>=NODES:
            self.truncated = True
            raise Limit
        return super().issue(p,kids)

    def search(self,P,d):
        if d>2:
            return super().search(P,d)
        need(d==2,"Unexpected demand")
        self.pairs += 1
        rem = self.initial
        for j in P:
            rem &= ~self.remove[j]
        used = []
        common = (1<<10240)-1
        if not rem:
            idx = self.ask(P)
            if idx is None:
                return None,P
            rem = 1<<idx
        for i in self.rank:
            if (rem>>i)&1:
                idx = self.order[i]
                meet = common&self.sites[idx]
                if meet<common:
                    used.append(idx)
                    common = meet
                    if not common:
                        break
        while common:
            j = first(common)
            idx = self.ask(P+(j,))
            if idx is None:
                return None,P+(j,)
            used.append(idx)
            common &= self.sites[idx]
        return self.issue(used[0],[self.issue(i,[]) for i in used[1:]]),None

    def trial(self,d):
        r = super().trial(d)
        if self.truncated:
            r["status"] = "nodes"
        return dict(r,pairs=self.pairs)


def run():
    A,cs,_ = setup()
    T = integer(Frame())
    h = digest(T.tobytes())
    g = previous(T)
    out = []
    for d in range(8,10):
        r = Intersect(g,A,T,cs).trial(d)
        out.append(r)
        print(d,r["status"],r["requests"],r["visits"],r["pairs"],r["count"],flush=True)
        if r["status"]!="proof":
            break
    need(h==digest(T.tobytes()),"Restored")
    return dict(trials=out,questions=BUDGET,cap=STATES,capacity=NODES)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("meet265.json",encoded(dict(inputs=src,**run())),write)
