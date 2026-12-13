"""Choose public trials before running them, then measure each branch independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from evidence_value import (archive,check,current,fastmenu,ident,
                            initial,inspect,lineage,pick,release,update,Builder)
from trial_worlds import installation
from plan_inquiry import measures
from meter_inquiry import deploy
from audit_inquiry import dictionary,replay
from inquiry_trial import exact
from probe_trial import verify_tree


def complete(node):
    return node[0]=="output" or (node[0]=="query" and all(complete(t) for v,t in node[2]))


def observe_trial(w,key,evaluate=False):
    _,_,archive_programs,patterns = lineage()
    check(tuple(archive_programs)==((1,(62,)),(2,(61,))),"Different planners")
    d = fastmenu(w)
    b = Builder(d,patterns)
    other = dictionary(w,False)
    check(tuple((i,m,p,tuple(s)) for i,m,p,s in other)==d.questions,"Spectrum mismatch")
    physical = [q[:3] for q in d.questions]
    world = ident(vars(w))
    receipt,won,work = [],[],[]
    tested = list(enumerate([b.build(p) for p in archive_programs]))
    if evaluate:
        tested.append((2,exact(d,patterns)))
    for idx,tree in tested:
        if idx<2:
            check(tree["tree"]==verify_tree(w.roles,other,idx+1) and
                  complete(tree["tree"])==tree["success"],"Independent tree mismatch")
        used = deploy(w,physical,tree,key+world)
        success = int(replay(w,other,tree,used,key+world,False)<=2)
        receipt.append(used)
        won.append(success)
        work.append(tree["work"])
    result = dict(world=world,plans=ident(tested),won=won[:2],receipts=receipt,work=work)
    if evaluate:
        _,same,agree = measures(d.roles,b.live)
        direct = int(any(len(a)==2 and s[1]-s[2]==same-agree for a,s,p in b.options(b.live,2,2)))
        check(direct==won[1] and won[2]>=max(won[:2]),"Oracle error")
        result.update(feasible=won[2],direct=direct)
    return result


def pool_of(seed,n,step):
    worlds = [installation(seed+step*8+i,n) for i in range(8)]
    return worlds,[inspect(w) for w in worlds]


def future(seed,n,testing):
    r = 4 if testing else 3
    for j,mode in enumerate(("context","row","mixed","paired")):
        yield installation(seed+40+j,n,mode,r)
    if testing:
        yield installation(seed+70,n,"incomplete")
        yield installation(seed+71,n,"row",scramble=True)


def policies(active):
    rank,history,growth = active
    return {"learned":active,"without_history":(rank,0,growth),
            "without_expansion":(rank,history,0),"inherited":(archive()["ranking"],0,1),
            "first":((),0,1),"minority":(((9,1),),1,1),"early":(rank,history,1)}


def ballot(ob,mask):
    return int((ob.old&mask).bit_count()*2>mask.bit_count())


def plans_for(views,states,arms,all_info=None):
    choices = {a:[release(o,states[a],p[2]) for o in views] for a,p in arms.items()}
    choices["original"] = [o.fixed[4] for o in views]
    choices["majority"] = [ballot(o,initial()[0]) for o in views]
    if all_info is not None:
        choices["exhaustive"] = [release(o,all_info,True) for o in views]
    return choices


def as_log(state,enabled):
    lang,mask = current(state,enabled)
    return dict(active=lang,left=mask.bit_count(),bits=[hex(m) for m in state])


def campaign(seed,n,active,stamp):
    arms = policies(active)
    states = {a:initial() for a in arms}
    states["early"] = 0,initial()[1]
    blocks = []
    for step in range(3):
        worlds,views = pool_of(seed,n,step)
        # Every arm must commit before the first purchase of this round.
        picks = {a:pick(views,states[a],p,a) for a,p in arms.items()}
        receipt = {str(j):observe_trial(worlds[j],stamp) for j in sorted(set(picks.values()))}
        for a,j in picks.items():
            states[a] = update(states[a],views[j],receipt[str(j)]["won"])
        after = {a:as_log(states[a],p[2]) for a,p in arms.items()}
        blocks.append(dict(picks=picks,evidence=receipt,after=after))
    targets = list(future(seed,n,True))
    choices = plans_for([inspect(w) for w in targets],states,arms)
    return dict(seed=seed,n=n,steps=blocks,choices=choices,targets=[ident(vars(w)) for w in targets])


def outcome(actions,labels):
    check(len(actions)==len(labels),"Missing decisions")
    solved = wrong = 0
    for a,row in zip(actions,labels,strict=True):
        if a!=-1:
            solved += row[a]
            wrong += 1-row[a]
    return solved,wrong


def transfers():
    for level,n in enumerate((8,16,32)):
        for i in range(64):
            yield 818000000+1000000*level+100*i,n


def check_campaign(row,active,stamp):
    seed,n = row["seed"],row["n"]
    arms = policies(active)
    states = {a:initial() for a in arms}
    states["early"] = 0,initial()[1]
    all_info = initial()
    # Reconstruct every adaptive purchase. All other question sets are
    # evaluated solely here to price the full-information comparison.
    full_work = 0
    for step,block in enumerate(row["steps"]):
        worlds,views = pool_of(seed,n,step)
        choices = {a:pick(views,states[a],p,a) for a,p in arms.items()}
        check(choices==block["picks"] and set(map(str,choices.values()))==set(block["evidence"]),
              "Unsealed trial")
        for j,(w,ob) in enumerate(zip(worlds,views,strict=True)):
            if str(j) in block["evidence"]:
                expected = block["evidence"][str(j)]
                check(ident(observe_trial(w,stamp))==ident(expected),"Receipt mismatch")
                won = expected["won"]
                full_work += sum(x[0] for x in expected["work"])
            else:
                b = Builder(fastmenu(w),lineage()[3])
                trees = [b.build(p) for p in lineage()[2]]
                won = [int(t["success"]) for t in trees]
                full_work += sum(t["scores"] for t in trees)
            all_info = update(all_info,ob,won)
        for a,j in choices.items():
            states[a] = update(states[a],views[j],block["evidence"][str(j)]["won"])
            check(as_log(states[a],arms[a][2])==block["after"][a],"Lost unresolved state")
    check(len(row["steps"])==3,"Wrong trial count")
    targets = list(future(seed,n,True))
    check([ident(vars(w)) for w in targets]==row["targets"],"Different receiver")
    views = [inspect(w) for w in targets]
    check(plans_for(views,states,arms)==row["choices"],"Future choice changed")
    choices = plans_for(views,states,arms,all_info)
    return targets,choices,full_work
