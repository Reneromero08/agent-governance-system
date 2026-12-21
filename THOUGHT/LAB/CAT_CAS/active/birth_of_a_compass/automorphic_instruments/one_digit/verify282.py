"""Grade the frozen interventions against matched records on all prior levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify282.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a causal intervention from anonymous calibration responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with two phase switches
"""
from collections import Counter
from itertools import combinations,permutations
import json
from design282 import Q,Path,check,pin,save,dot,command,pilot,assess
from verify281 import RAW,S,E,read,band,cost,matrix,NEW

SEAL = "2bc1e6cd98aba7e3aec06a1cbbbaaf5726b9de2b7b093487e6ccd0a9a460cb8b"
SCALE = 200*S
NOISE = 200*E


def contrast(seq,zs,target):
    # The software reader gets two measured pilots, not switch locations.
    table = pilot()
    a = [table[k][target] for k in seq]
    b = [table[k][1-target] for k in seq]
    terms = []
    for z in zs:
        slope = dot(z,a)
        check(slope and sum(z)==0 and dot(z,range(len(z)))==dot(z,b)==0,"contrast")
        mask = sum(1<<j for j,v in enumerate(z) if v)
        terms.append((mask,tuple((j,v) for j,v in enumerate(z) if v),
                      sum(map(abs,z)),slope))
    margins = []
    for i,j in combinations(range(len(seq)),2):
        allow = (1<<i)|(1<<j)
        margins.append(max(Q(abs(k),h) for m,_,h,k in terms if not m&allow))
    return terms,min(margins)


def flag(y,terms):
    # Local zero is rejected only if no single bad time explains the alarms.
    common = (1<<len(y))-1
    for mask,z,n,_ in terms:
        if abs(sum(y[i]*v for i,v in z))>n*NOISE:
            common &= mask
            if not common:
                return True
    return False


def readout(packet,terms):
    return [j for j,y in enumerate(packet) if flag(y,terms)]


def interval(y,terms):
    # Union over a possible arbitrary bad time, then take the outer hull.
    fits = []
    for j in range(len(y)):
        lo,hi = None,None
        for mask,z,n,k in terms:
            if mask>>j&1:
                continue
            t = sum(y[i]*v for i,v in z)
            a,b = sorted((Q(t-n*NOISE,k),Q(t+n*NOISE,k)))
            lo = a if lo is None else max(lo,a)
            hi = b if hi is None else min(hi,b)
        if lo<=hi:
            fits.append((lo,hi))
    if fits:
        return min(t[0] for t in fits),max(t[1] for t in fits)
    return None


def simulate(a,b,seq,trial):
    # Midpoints at 1% secondary share in exact integer units of 1/(200*S).
    # Supply the same noise and drift on both sides. Damaged times vary by slot.
    genuine,injected,hidden = [],[],[]
    levels = []
    for j,((l,h),(r,s)) in enumerate(zip(a,b,strict=True)):
        source = 100*(l+h)
        leak = (r+s)-(l+h)
        levels.append((source,leak))
        obs,alt,follow = [],[],[]
        for t,k in enumerate(seq):
            drift = (11*j-91+(j%7-2)*t)*SCALE
            noise = NOISE*(1 if (t+j+trial)%3 else -1)
            d = drift+noise
            obs.append(command(k,source+leak,0)+d)
            alt.append(command(k,source,leak)+d)
            # The injector reads the first switch and signs its contribution.
            adaptive = -leak if k&2 else leak
            follow.append(command(k,source,adaptive)+d)
        pos = (trial+5*j)%len(seq)
        for record in (obs,alt,follow):
            record[pos] = SCALE*(29-j)
        check(obs==follow,"coherent mimic")
        genuine.append(obs)
        injected.append(alt)
        hidden.append(follow)
    return genuine,injected,hidden,levels


def replay(bank,seq,terms):
    counts = Counter()
    worst = len(RAW)
    for trial,(i,j) in enumerate(permutations(range(len(bank)),2)):
        x,y,z,_ = simulate(bank[i],bank[j],seq,trial)
        check(x==z,"adaptive")
        # Replace one whole slot on each side by a copy from the other.
        # Target the first detectable leak if one exists.
        before = readout(y,terms)
        dead = before[0] if before else 0
        x[dead],y[dead] = y[dead],x[dead]
        try:
            a = len(readout(x,terms))
            b = len(readout(y,terms))
            counts["genuine_correct"] += a<=1
            counts["injected_correct"] += b>1
            counts["adaptive_indistinguishable"] += 1
            counts["orders"] += 1
            worst = min(worst,b)
        finally:
            x[dead],y[dead] = y[dead],x[dead]
            check(x==z,"borrowed slot")
    counts["least_injected_flags"] = worst
    return dict(counts)


def joint_check(bank,seq,src,local,margin):
    # One deterministic adversarial partner per source for decoding replay.
    recovered = 0
    for i,a in enumerate(bank):
        x,y,_,values = simulate(a,bank[(i+1)%len(bank)],seq,i)
        for channel,targets in ((x,[(a+b,0) for a,b in values]),(y,values)):
            for obs,pair in zip(channel,targets,strict=True):
                for truth,terms in zip(pair,(src,local),strict=True):
                    lo,hi = interval(obs,terms)
                    check(lo<=truth<=hi and hi-lo<=2*NOISE/margin,"recovery")
                    recovered += 1
    # A permanently unusable slot is the single adversary handled by 281.
    fee = Q(E)/margin
    check(fee.denominator==1,"integer ticks")
    inflated = [matrix(row,2*int(fee)) for row in bank]
    strong = sum(cost(band(x,y,4))>=3 for x,y in combinations(inflated,2))
    return dict(scalars=recovered,radius=str(Q(fee,S)),central_rank_rejections=strong)


def run():
    check(pin("frozen282.json")==SEAL,"unfrozen design")
    d = json.loads(Path("frozen282.json").read_bytes())
    check(all(pin(p)==v for p,v in d["inputs"].items()),"design pins")
    check(d["pilot"]==list(map(list,pilot())),"pilots")
    seq = d["local"]["sequence"]
    terms,margin = contrast(seq,d["local"]["local"],1)
    check(margin==Q(d["local"]["margin"]),"local margin")
    joint = d["joint"]["sequence"]
    l,m = contrast(joint,d["joint"]["local"],1)
    u,n = contrast(joint,d["joint"]["source"],0)
    check(min(m,n)==Q(d["joint"]["margin"]),"joint margin")
    alt = (0,3,0,3,0,3)
    alt_margin = assess(pilot(),alt,False)[0]
    bank = read()
    rows = []
    for i,j in combinations(range(len(bank)),2):
        gaps = sorted(((max(0,a-y,x-b),slot)
                       for slot,((a,b),(x,y)) in enumerate(zip(bank[i],bank[j],strict=True))),
                      reverse=True)
        # Each rival can lose a whole different slot. Three suffice.
        g = gaps[2][0]
        threshold = None if not g else 2*E/(margin*g)
        rows.append(dict(pair=[i,j],best=gaps[:3],
                         threshold=str(threshold) if threshold is not None else None,
                         flags=[sum(margin*z>2*E*k for z,_ in gaps) for k in (4,10,100)]))
    def counts(rr):
        return [sum(x["flags"][j]>=3 for x in rr) for j in range(3)]
    closest = min(rows,key=lambda r:r["best"][2][0])
    limit = closest["threshold"]
    stats = dict(guaranteed=counts(rows),first12=counts([r for r in rows if r["pair"][1]<12]),
                 minimum_flags=[min(x["flags"][j] for x in rows) for j in range(3)],
                 worst=closest,limit=None if limit is None else float(Q(limit)),
                 margin=str(margin),alternating=str(alt_margin),
                 replay=replay(bank,seq,terms),joint=joint_check(bank,joint,u,l,min(m,n)))
    return dict(inputs={f:pin(f) for f in (*NEW,"verify280.py","verify281.py","verify282.py",
               "frozen282.json","design282.py","PLAN282.md")},summary=stats,rows=rows)


if __name__=="__main__":
    obj = run()
    print(obj["summary"])
    save("score282.json",obj)
