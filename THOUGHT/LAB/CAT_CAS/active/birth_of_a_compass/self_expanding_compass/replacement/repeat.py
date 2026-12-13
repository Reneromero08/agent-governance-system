"""Repeat both challenge sets without training or promoting an update.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, repeat discovery after outside transfer at fixed resources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh synthetic decks and affine devices with frozen native programs
"""
from functools import lru_cache
import sys

from worlds import LEVELS, ROOT, distract
sys.path.insert(0,str(ROOT.parent/"shared_measurements"))
from share_base import (FILES, PIN, PLACE, READER, certificate, check, cli, digest, ident,
                        open_record, pack, reopen, wrap)
from fit_share import recover
from affine import compile_family, requests, select, singles
from fibers import draw as device
from check_share import inspect, summary
from inquiry_base import certificate as proof, checked, HOME
from inquiry_trial import ARMS, readers, trials
from panels_inquiry import draw
from plan_inquiry import menu
from meter_inquiry import solve
from audit_inquiry import bill, difference, verify

FRESH = "compass.replace.v1"
REPLIES = "compass.replace_answers.v1"
SHARED = "34cb91b9f1479bdf33974612cd9830b73b5a11e0ae2c0ff16c964a1f2e9b2422"
LINEAGE = "f62e639025c7e637bafaa4067265c81cb347a07c42b9d04bb0a70f2df1214c0f"
CONTROLS = ("impossible","silent","familiar")


@lru_cache(None)
def inputs():
    line = checked("lineage.json",LINEAGE)
    check((PLACE/READER).resolve()==HOME/"reader3.holo" and line["rounds"][-1]["pin"]==PIN,
          "Detached final reader")
    files = [ROOT/f for f in ["PROTOCOL.md","worlds.py","repeat.py"]]+[PLACE/f for f in FILES]
    return dict(anchors=[LINEAGE,PIN,SHARED],sources=[digest(f.read_bytes()) for f in files],
                inquiry=proof(),transmission=certificate())


def record(name,kind,data,write):
    raw = pack(data)+b"\n" if kind is None else wrap(kind,dict(inputs=inputs(),payload=data))
    file = ROOT/name
    if write and not file.exists():
        with file.open("xb") as handle:
            handle.write(raw)
    check(file.read_bytes()==raw,"Replay drift "+name)
    print(name,len(raw),digest(raw),flush=True)


def read(name,kind,pin):
    raw = (ROOT/name).read_bytes()
    obj = open_record(raw,pin,kind)
    check(wrap(kind,obj)==raw and obj["inputs"]==inputs(),"Changed receipt")
    return obj["payload"]


def stream():
    for lev in LEVELS:
        for i in range(128):
            seed = 465710000+10000*lev+i
            yield "regular",lev,seed,distract(seed,lev)
    for label,kind in enumerate(CONTROLS):
        for i in range(16):
            seed = 465800000+1000*label+i
            yield kind,-1,seed,draw(3,seed,kind)


def hardware():
    for kind,n,offset in [("regular",64,0),("easy",8,100),("impossible",8,200)]:
        for i in range(n):
            yield kind,device(64,465900000+offset+i,kind)


def procedures():
    record,codes = reopen((PLACE/READER).read_bytes(),PIN)
    policies,patterns,reset = readers(3,record,codes)
    obj,rule,previous = recover(SHARED)
    check(obj["parent"].encode()==(PLACE/READER).read_bytes() and
          policies["current"]==previous,"Mismatched descendants")
    return policies,patterns,reset,rule


def freeze(write):
    inputs()
    policies,patterns,reset,rule = procedures()
    plans = []
    for kind,lev,seed,world in stream():
        if kind=="regular":
            check(len(world.roles)==24 and sorted(world.prices)==[1]*10+[2]*5 and
                  world.budget==2,"Different conditions")
        programs = trials(menu(world),48100000+seed,policies,patterns)
        plans.append(dict(world=ident(vars(world)),kind=kind,level=lev,seed=seed,results=programs))
    families = [compile_family(x,rule,policies["current"]) for _,x in hardware()]
    check(len(plans)==len({x["world"] for x in plans})==688 and len(families)==80,"Wrong batch")
    record("fresh.holo",FRESH,dict(policies=ident(policies),patterns=ident(patterns),reset=reset,
           continuation=ident(rule),plans=plans,families=families),write)


def answer(write,pin):
    data = read("fresh.holo",FRESH,pin)
    _,rule,procedure = recover(SHARED)
    answers = []
    for i,((_,x),fam) in enumerate(zip(hardware(),data["families"],strict=True)):
        check(fam==compile_family(x,rule,procedure),"Replaced system")
        replies = [select(x,fam,pins) for pins,_ in requests(pin,i,64)]
        answers.append(dict(replies=replies,singles=singles(fam)))
    record("answers.holo",REPLIES,dict(pin=pin,answers=answers),write)


def cold(write,pin,ans):
    data = read("fresh.holo",FRESH,pin)
    answers = read("answers.holo",REPLIES,ans)
    check(answers["pin"]==pin,"Reused reply")
    uses = [solve(w,row,ans) for (_,_,_,w),row in zip(stream(),data["plans"],strict=True)]
    cases = []
    for i,((kind,x),family,item) in enumerate(zip(hardware(),data["families"],
                                                   answers["answers"],strict=True)):
        tests = inspect(x,family,i,item,pin,ans)
        cases.append(dict(kind=kind,width=64,cases=tests,rows=sum(map(len,family["systems"])),
                          storage=len(pack(family)),answer=len(pack(item))))
    record("deployments.json",None,dict(pin=pin,ans=ans,uses=uses,cases=cases),write)


def measure(lev,rows):
    check(len(rows)==128,"Incomplete level")
    logs,uses,details = zip(*rows,strict=True)
    prices = {arm:[d[arm] for d in details] for arm in ARMS}
    solved = {arm:sum(x<=2 for x in prices[arm]) for arm in ARMS}
    costs = {arm:bill(logs,uses,arm) for arm in ARMS}
    comparisons = {arm:difference(prices["current"],prices[arm],200+lev) for arm in ARMS[1:]}
    main = comparisons["previous"]
    passed = main["mean"]>=.10 and main["interval"][0]>0
    first = next((row["seed"] for row in logs if not row["results"]["current"]["success"]),None)
    print("Alternatives",lev,solved,main,first,flush=True)
    return dict(solved=solved,costs=costs,comparisons=comparisons,passed=passed,
                reliable=solved["current"]>=.90*128,failure=first)


def audit(write,pin,ans,cold_pin):
    import json
    data = read("fresh.holo",FRESH,pin)
    raw = (ROOT/"deployments.json").read_bytes()
    check(digest(raw)==cold_pin,"Different cold record")
    uses = json.loads(raw)
    check(uses["pin"]==pin and uses["ans"]==ans,"Changed inputs")
    policies,patterns,reset,rule = procedures()
    check(data["patterns"]==ident(patterns) and data["policies"]==ident(policies)
          and data["continuation"]==ident(rule) and ident(data["reset"])==ident(reset),
          "Restored program drift")
    groups = {lev:[] for lev in LEVELS}
    controls = {kind:0 for kind in CONTROLS}
    for (kind,lev,seed,w),plan,usage in zip(stream(),data["plans"],uses["uses"],strict=True):
        check((kind,lev,seed)==(plan["kind"],plan["level"],plan["seed"]),"Unmatched devices")
        trial = trials(menu(w),48100000+seed,policies,patterns)
        check(ident(trial)==ident(plan["results"]),"Recomputed tree differs")
        details = verify(w,plan,usage,ans,kind)
        if kind=="regular":
            check(all(trial[arm]["work"][0]<=45 for arm in ARMS if arm!="exact"),"Overspent")
            groups[lev].append((plan,usage,details))
        else:
            controls[kind] += 1
    check(set(controls.values())=={16},"Lost controls")
    response = [measure(lev,groups[lev]) for lev in LEVELS]
    stable = None
    for lev,level in zip(LEVELS,response,strict=True):
        if not level["reliable"]:
            break
        stable = lev
    width = summary(uses["cases"],64)
    check(len(uses["cases"])==80,"Incomplete devices")
    result = dict(parents=[pin,ans,cold_pin],inputs=inputs(),levels=LEVELS,arms=response,
                  controls=controls,reliable_through=stable,affine=width,
                  passed=response[0]["passed"] and width["passed"])
    print("Passed",result["passed"],"reliable through",stable,flush=True)
    record("scores.json",None,result,write)


if __name__=="__main__":
    which = sys.argv.pop(1)
    stages = {"freeze":(freeze,0),"answer":(answer,1),"cold":(cold,2),"audit":(audit,3)}
    check(which in stages,"Invalid phase")
    fn,nargs = stages[which]
    fn(*cli(nargs))
