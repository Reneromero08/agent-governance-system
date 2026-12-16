"""Lock the inferred rule and the deployment policy before the first test probe.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
import sys
import json
from hashlib import sha256
import subprocess

from source72 import prior,HERE,PARENT_KEY,seal,fetch,require,sources
from register69 import Register
from tiny72 import examples
from worlds72 import raw,draw,cases,FULL,LARGE,panel
from rules72 import arrange
from policy72 import fit,decode,select,PRICES
from grade72 import validate,verify


def stamp(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def call(file,requests):
    source = "".join(json.dumps(x,separators=(",",":"))+"\n" for x in requests)
    r = subprocess.run([sys.executable,"-IB",str(HERE/file)],text=True,check=True,
                       input=source,stdout=subprocess.PIPE)
    rows = list(map(json.loads,r.stdout.splitlines()))
    require(len(rows)==len(requests),"protocol")
    return rows


def learn(bank):
    old,receipt = prior.fetch("school71")
    require(receipt==PARENT_KEY and sha256(bank.origin).hexdigest()==old["weights"]["original"],
            "parent")
    bank.store.update(old["weights"]["stream"])
    prev = old["lessons"][0]
    from sweep71 import school
    from run71 import decode as read71
    word,curve = read71(bank.get(prev["pages"]["stable"]),school(0)["gates"])
    require(curve==prev["recovered"]["stable"] and word==prev["words"]["stable"],"program")
    jump = (curve[1]-curve[0])%len(curve)
    tiny = examples()
    study, = call("rules72.py",[tiny])
    ids = bank.put([x+2 for x in study["rule"]]+study["recipe"])
    reopened = bank.get(ids)
    mechanism = dict(rule=[x-2 for x in reopened[:3]],recipe=reopened[3:])
    require(all(study[k]==v for k,v in mechanism.items()),"learning drift")
    practice = []
    for p,e in ((2,2),(2,3),(3,2)):
        for name in ("linear","tilt","warped","branch"):
            for j in range(8):
                key = p,e,name,j
                u,g = draw(*key,716487)
                z = arrange(g,p,e,mechanism["recipe"])
                f = [(v-w)%len(g) for v,w in zip(z,u,strict=True)]
                practice.append(dict(task=panel(key,716487),u=u,g=g,f=f,jump=jump))
    sample = call("policy72.py",practice)
    training = fit(sample)
    policy = [r[0] for r in training]
    pages = bank.put(policy)
    require(bank.get(pages)==policy,"policy")
    return dict(tiny=stamp(tiny),study=study,pages=ids,policy_pages=pages,training=training,
                practice=sample,prior_jump=jump)


def survey(family,learnt):
    proc = subprocess.Popen([sys.executable,"-IB",str(HERE/"reader72.py")],
                            text=True,stdout=subprocess.PIPE,stdin=subprocess.PIPE)
    def tell(x):
        print(json.dumps(x),file=proc.stdin,flush=True)
    visits = []
    try:
        tell(learnt)
        for (p,e,k,i),dev in family:
            tell([p,e])
            readings = []
            while True:
                data = json.loads(proc.stdout.readline())
                if "done" in data:
                    break
                j = data["ask"]
                require(j==len(readings)<p**e,"illegal probe")
                record = [raw(dev,j,r) for r in (0,1)]
                readings.append(record)
                tell(record)
            decision = data["done"]
            require(decision["paid"]==2*len(readings),"price")
            visits.append(dict(reader=decision,transcript=stamp(readings)))
    finally:
        proc.stdin.close()
        require(proc.wait()==0,"reader")
    return visits


def plan(visits,family,jump,ids):
    requests,slots = [],[]
    for (key,dev),v in zip(family,visits,strict=True):
        r = v["reader"]
        if r["kind"]=="build":
            require(r["paid"]==2*len(dev[0]),"unpaid")
            # Reconstruct solely from the paid pair transcript.
            cells = [[raw(dev,t,x) for x in (0,1)] for t in range(len(dev[0]))]
            require(stamp(cells)==v["transcript"],"extra data")
            requests.append(dict(task=panel(key),u=[a for a,b in cells],
                                 g=[(b-a)%len(cells) for a,b in cells],f=r["program"],jump=jump))
            slots.append(v)
    books = call("policy72.py",requests)
    for entry,book in zip(slots,books,strict=True):
        entry["catalog"] = book
        choices = []
        for price in PRICES:
            select_rules = dict(learned=decode(ids,book["flat"],price),
                                direct=("free",7),stable=("step",7),both=("free",3))
            choices.append({k:list(select(book,pol)) for k,pol in select_rules.items()})
        entry["choices"] = choices


def run(mode):
    lock = sources()
    bank = Register()
    practice = learn(bank)
    weights = bank.finish()
    seal("learner72",dict(inputs=lock,weights=weights,**practice),mode)
    cold,key = fetch("learner72")
    require(cold["weights"]==weights and cold["inputs"]==lock,"training lock")
    bank.store = cold["weights"]["stream"]
    code = bank.get(cold["pages"])
    ids = bank.get(cold["policy_pages"])
    method = dict(rule=[x-2 for x in code[:3]],recipe=code[3:])
    bank.check_parent()
    family = list(cases())
    sweep = list(cases(LARGE,1))
    probes = survey(family,method)
    scale = survey(sweep,method)
    seal("probes72",dict(parent=key,full=probes,large=scale,charges=dict(bank.cost)),mode)
    locked,h = fetch("probes72")
    require(locked["parent"]==key,"probe lock")
    rows = locked["full"]
    plan(rows,family,cold["prior_jump"],ids)
    require(lock==sources(),"source drift")
    seal("plans72",dict(parent=h,rows=rows),mode)
    saved,j = fetch("plans72")
    require(saved["parent"]==h and saved["rows"]==rows,"plan drift")
    scores = [verify(v,k,dev) for v,(k,dev) in zip(saved["rows"],family,strict=True)]
    large = [validate(k[0],k[1],d,v["reader"])
             for v,(k,d) in zip(locked["large"],sweep,strict=True)]
    require(lock==sources(),"source drift")
    seal("results72",dict(parent=j,full=scores,large=large),mode)
    print("checked",len(scores),len(large),"feasible",sum(x["possible"] for x in scores),
          sum(x["possible"] for x in large))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"usage")
    run(sys.argv[1])
