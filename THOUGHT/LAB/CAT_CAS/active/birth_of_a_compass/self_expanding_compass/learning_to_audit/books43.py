"""Independent comparison with the sealed books and the later peer controllers.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
SEC = HERE.parent
PREV = SEC/"learning_to_revise_strategy"
PEER = SEC.parent/"neon_compass_aids"/"knowability_bridge"
sys.path.insert(1,str(PREV))
sys.path.insert(2,str(PEER))
import bench42 as b
from bench42 import require
from feedback39 import decode
from trust40 import decode as policy_decode
from lag40 import serve

PIN30 = "05d14379fe94b9cfb55ae3ccf4721a5f4c50b1e53eff8bdcbd994f610acb681c"
PIN31 = "4f59f7adf33c075061b178eeb0e67af9156d84767b3198e14397290baa5cdadb"
P42 = "cbce9da6083e3d21e2568a2e79d60a789629006bfbd499e5f8cf20fc10a9e94b"
M30 = "compass_reader42_zeroqueue_resonance_join"
M31 = "compass_reader43_voi_zeroqueue_strict_audit"


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def historical():
    def get(name):
        return json.loads((SEC/name).read_bytes())["geometry"]["coordinates"]
    code = tuple(get("learning_to_distinguish/discovery38.holo")["trial"]["code"])
    rule = decode(get("learning_when_to_change/fit39.holo")["experiment"]["payload"])[0]
    policy = policy_decode(get("learning_when_to_trust/fit40.holo")["trial"]["program"])
    return code,rule,policy,(10,48,8,0,1)


def peers():
    require(pin(PEER/(M30+".py"))==PIN30 and pin(PEER/(M31+".py"))==PIN31,"peer drift")
    from compass_reader42_zeroqueue_resonance_join import run_zeroqueue_resonance_compass
    from compass_reader43_voi_zeroqueue_strict_audit import run_voi_zeroqueue_ring_compass
    return run_zeroqueue_resonance_compass,run_voi_zeroqueue_ring_compass


class Only:
    """Pass a peer nothing except the fee and site of the first arm it touches."""
    def __init__(self,values,arm):
        self.values,self.arm = values,arm

    def __getitem__(self,key):
        require(key in (16,17) and (not self.arm or key==self.arm[0]),"unchosen lookup")
        if not self.arm:
            self.arm.append(key)
        return self.values[key]


def metered(book,fn,*args):
    choices = [[] for _ in book]
    blind = [(None,None,Only(f,a),Only(s,a)) for a,(_,_,f,s) in zip(choices,book,strict=True)]
    r = fn(blind,*args)
    require(all(len(a)==1 for a in choices),"missing decision")
    arms = [a[0] for a in choices]
    require(b.bill(book,arms)==r["unpriced"] and
            r["priced"]==r["unpriced"]+r["extra_lag_fees"],"peer action bill")
    return r


def halves(seed,length,code,rule,lo=7,hi=11):
    jobs = list(b.session("front",seed,length,lo,hi))
    flip = [(v[::-1],q,k) for v,q,k in jobs]
    return [(j,b.paired(j,code,rule)) for j in (jobs,flip)]


def pick(halves,sides):
    return tuple([halves[s][part][t] for t,s in enumerate(sides)] for part in (0,1))


def join(book):
    arms = [17]
    for _,_,_,sites in book[:-1]:
        a = arms[-1]
        arms.append(33-a if sites[a]==3 else a)
    return b.bill(book,arms)


def hindsight():
    require(pin(PREV/"transfer42.holo")==P42,"old result changed")
    bags = json.loads((PREV/"transfer42.holo").read_bytes())["geometry"]["coordinates"]["bags"]
    code,rule,_,_ = historical()
    f,g = peers()
    overall,primary = Counter(),Counter()
    for j,bag in enumerate(bags):
        seed = b.TEST+10*j
        h = halves(seed,b.LENGTH,code,rule)
        for name,sides in b.orders(seed):
            _,book = pick(h,sides)
            old = bag[name]["cost"]
            require(len(old)==13 and join(book)==old["join"] and
                    all(sum(row[2][a] for row in book)==old[str(a)] for a in (16,17)),"different job")
            wave = metered(book,f,14,2)
            newer = metered(book,g,14,14,2)
            require(newer["strict_priced"]==newer["priced"]+newer["strict_extra_ctrl_ops"],"strict")
            counts = Counter(oracle=min(old.values()),neon30=wave["priced"],
                neon31=newer["strict_priced"],reader42=old["learn"],join=old["join"],jobs=len(book))
            overall.update(counts)
            if name in b.PRIMARY:
                primary.update(counts)
    require(len(bags)==64 and primary["oracle"]==6808698 and primary["neon30"]==6826767
            and primary["neon31"]==6790584,"historical discrepancy")
    return dict(all6=overall,primary=primary)


if __name__=="__main__":
    print(hindsight())
