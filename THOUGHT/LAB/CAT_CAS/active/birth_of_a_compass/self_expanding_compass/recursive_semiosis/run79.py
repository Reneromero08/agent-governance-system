"""Freeze acquired masks and command policies before opening target outcomes.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
from random import Random
import sys
import json
import direct79 as direct
import reader79 as reader
from run78 import local,parent,Register,HERE,GATE,require

BANKS = dict(arbitrary79=791000,interaction79=792000,dense79=793000)
PLAN = GATE.with_name("002.plan.json")
COSTS = json.loads(PLAN.read_text())["caps"]


def scene(seed):
    g = Random(seed)
    lamps = []
    for _ in range(6):
        if seed>=793000:
            lamps.append([g.randrange(2) for _ in range(256)])
            continue
        interaction = seed>=792000
        width = g.randint(2 if interaction else 1,4)
        pos = g.sample(range(8),width)
        if interaction:
            offset = g.randrange(2)
            law = [(x.bit_count()+offset)%2 for x in range(1<<width)]
        else:
            law = [g.randrange(2) for _ in range(1<<width)]
        lamps.append([law[sum(((x>>p)&1)<<i for i,p in enumerate(pos))]
                      for x in range(256)])
    order = list(range(256))
    g.shuffle(order)
    return list(zip(*lamps)),order


def capture(world,xs):
    return [(x,world[x]) for x in xs]


def train(seed):
    world,order = scene(seed)
    rows = capture(world,order[:16])
    pool = order[16:192]
    active = reader.acquire(rows,pool)
    rival = direct.ask(rows,pool)
    wrong = [(x,rows[(i+1)%16][1]) for i,(x,_) in enumerate(rows)]
    sham = reader.acquire(wrong,pool)
    reverse = reader.acquire(rows[::-1],pool)
    require(reverse==active and {active,rival,sham}<=set(pool),"purchase")
    return active,rival,sham,reader.learn(rows+capture(world,[active]))


def persist(mode):
    prior,tag = local(parent.fetch)("meaning78")
    require(tag=="64339a53d8abd0c9065086da49aee999311ab4c2fde3d7c32e6148f798cbc984","old")
    bank = Register()
    bank.store.update(prior["register"]["stream"])
    old = sorted(bank.store)
    before = bank.get(old)
    trials = [train(base+i) for base in BANKS.values() for i in range(32)]
    digits = sorted({d for _,_,_,laws in trials for l in laws for m in l
                     for d in (m>>4,m&15)})
    pages = dict(zip(digits,bank.put(digits),strict=True))
    slots = sorted(pages.values())
    index = [[x,y,z,[[[slots.index(pages[m>>4]),slots.index(pages[m&15])]
                       for m in l] for l in laws]] for x,y,z,laws in trials]
    local(parent.seal)("relations79",dict(parent=tag,slots=slots,index=index,
                                         register=bank.finish()),mode)
    return old,before


def reopen(old,before):
    packet,_ = local(parent.fetch)("relations79")
    bank = Register()
    bank.store = packet["register"]["stream"]
    require(bank.get(old)==before,"old page drift")
    values = bank.get(packet["slots"])
    bank.check_parent()
    return [(x,y,z,[[16*values[a]+values[b] for a,b in l] for l in laws])
            for x,y,z,laws in packet["index"]],dict(bank.cost)


def decide(seed,packet):
    world,order = scene(seed)
    rows = capture(world,order[:16])
    x,y,z,laws = packet
    full = rows+capture(world,[x])
    wrong = [(u,rows[(i+1)%16][1]) for i,(u,_) in enumerate(rows)]
    wrong += capture(world,[z])
    preds = direct.rivals(rows+capture(world,[y]))
    for label,obs in dict(compass=full,reverse=rows[::-1]+full[-1:],
                          erase=rows,sham=wrong).items():
        fit = laws if label=="compass" else reader.learn(obs)
        require(fit==[[m for m,_ in direct.project(obs,j)] for j in range(6)],"support mismatch")
        preds[label]=reader.predictions(obs,fit)
    pairs = list(zip(order[192::2],order[193::2],strict=True))
    return dict(seed=seed,active=x,rival=y,sham=z,masks=laws,
                plans={k:reader.choose(p,pairs) for k,p in preds.items()})


def grade(row,c):
    world,order = scene(row["seed"])
    c["different_probe"]+=row["active"]!=row["rival"]
    for j,l in enumerate(row["masks"]):
        essential = sum(1<<i for i in range(8)
                        if any(world[x][j]!=world[x^(1<<i)][j] for x in range(256)))
        c["exact"]+=l==[essential]
        c["ties"]+=len(l)>1
        c["missing"]+=essential not in l
    for arm,plans in row["plans"].items():
        require(len(plans)==32,"missing decisions")
        for i,p in enumerate(plans):
            if p is None:
                c[arm+"_skip"]+=1
                continue
            j,a = p
            left,right = order[192+2*i:194+2*i]
            good = world[left][j]==a and world[right][j]!=a
            c[arm+("_correct" if good else "_failed")]+=1
            c[arm]+=1 if good else -1
    c["noise"]+=sum(p!=q for p,q in zip(row["plans"]["compass"],row["plans"]["reverse"]))
    c["replanned"]+=sum(p!=q for p,q in zip(row["plans"]["compass"],row["plans"]["erase"]))


def save(mode,name,data):
    path = HERE/name
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    require(path.read_bytes()==raw,"replay drift "+name)
    return json.loads(path.read_text())


def main(mode):
    # Both completions are identical on all available calibration rows.
    a = [(0,)*6]*193+[(1,)*6]*63
    b = a[:192]+a[192:194][::-1]+a[194:]
    require(a[:192]==b[:192] and a[192:194]==b[192:194][::-1],"twins")
    initial = capture(a,range(16))
    x = reader.acquire(initial,range(16,192))
    fit = initial+capture(a,[x])
    require(reader.choose(reader.predictions(fit,reader.learn(fit)),[(192,193)])==[None],"twins")
    decks,cost = reopen(*persist(mode))
    require(len(decks)==96,"cases")
    records = {name:[decide(base+i,decks[32*j+i]) for i in range(32)]
               for j,(name,base) in enumerate(BANKS.items())}
    records = save(mode,"plans79.json",records)
    result = dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),trials=["reader79"],rows={})
    summary = dict(reopen=cost)
    for name,rows in records.items():
        c = Counter()
        for row in rows:
            grade(row,c)
        for arm in rows[0]["plans"]:
            require(sum(c[arm+"_"+key] for key in ("correct","failed","skip"))==1024,"coverage")
        summary[name]=dict(c)
        print(name,dict(c))
        if name!="dense79":
            result["rows"][name]=dict(candidate=dict(value=c["compass"],costs=COSTS),
                baseline=dict(value=max(c[k] for k in ("raw","first","nearest","tree")),costs=COSTS),
                signal=max(0,c["compass"]-c["erase"]),noise=c["noise"],uncertainty=0,valid=True)
    save(mode,"counts79.json",summary)
    save(mode,"pairs79.json",result)


if __name__=="__main__":
    main(sys.argv[1])
