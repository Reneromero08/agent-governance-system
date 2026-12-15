"""One uninterrupted experiment. All scoring occurs after decisions are locked.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
import sys
from collections import Counter
from source69 import require,hashes,seal,fetch,OLD,parent
from register69 import Register
from dialogue69 import Lab
from chambers69 import public,hidden,sufficient,WORDS,index
from verify69 import initial,score,receipt
from cases64 import atlas,grouping,inputs
from induce69 import POLICIES

FIRST = 10
NEXT = 12
SEED = 690174581


def files():
    return dict(here=hashes("run69.py","student69.py","induce69.py","register69.py",
                            "sensor69.py","chambers69.py","verify69.py","dialogue69.py",
                            "source69.py","protocol.md","tally69.py"),
                parent=OLD,ancestors=parent.hashes("carrier68.py","reader68.holo","repair68.holo"),
                independent=inputs())


def ask_all(lab,panel,physical,live,wrong):
    # Same visible family, legal operations and capacity in every arm.
    # Neither the student nor the controls receive any other arm's output.
    choices = {"student":("student",live),"erased":("uniform",[]),
               "minimax":("minimax",[]),"random":("random",[]),
               "switched":("student",wrong),"repeat":("repeat",live)}
    if not live:
        del choices["repeat"]
    for mode in POLICIES[2:]:
        choices[mode] = mode,live[:1]
    return {name:lab.trial(panel,physical,mode,words,NEXT)
            for name,(mode,words) in choices.items()}


def first_lesson(lab,bank,i,f):
    panel = public(SEED+1000+i)
    answer = lab.trial(panel,f,"student",[],FIRST)
    pages = []
    if "lesson" in answer:
        pages = bank.put(answer["words"]+[answer["lesson"]["policy"]])
    # Bench checks and physical scoring are separate. Only weight pages
    # pass to the next discovery. Neither score nor trace is forwarded.
    return dict(law=receipt(f),pages=pages,response=answer)


def second_lesson(lab,bank,i,b,live,wrong,domains):
    panel = public(SEED+2000+i,domains[i%2])
    a = bank.get(live)
    w = bank.get(wrong)
    answers = ask_all(lab,panel,b,a,w)
    target = answers["student"]
    result = dict(law=receipt(b),arms=answers)
    if target.get("plan",{}).get("ok") and "words" in target:
        pages = bank.put(target["words"])
        result["pages"] = pages
        # Reopen a newly composed procedure on the other domain without
        # further bench access, then retest both the lesson and abstention.
        transfer = public(SEED+3000+i,domains[1-i%2])
        after = bank.get(pages)
        result["transfer"] = lab.trial(transfer,b,"deploy",after,0)
        result["adequate"] = lab.trial(sufficient(transfer),b,"student",after,0)
    if live:
        old = bank.get(live[:1])
        result["retain"] = lab.trial(public(SEED+1000+i),b"","deploy",old,0)
    return result


def disrupt(panel,physical,answer):
    # An explicit counterfactual outside the catalogue. Never send its
    # location to induction. Prefer an unseen setting the plan uses.
    queried = {x[0] for x in answer.get("trial",{}).get("trace",[])}
    used = {index(x,w) for w in answer.get("plan",{}).get("actions",[]) for x in panel["sites"]}
    options = sorted(used-queried) or sorted(set(range(64))-queried)
    j = options[0]
    other = bytearray(physical)
    other[j] = (other[j]+1)%4
    require(all(physical[q]==other[q] for q in queried),"distinguishable")
    return dict(site=j,in_plan=int(j in used),other=receipt(other),
                status=score(panel,bytes(other),answer)["status"])


def grade(i,f,b,left,right,domains):
    A = public(SEED+1000+i)
    B = public(SEED+2000+i,domains[i%2])
    C = public(SEED+3000+i,domains[1-i%2])
    result = dict(i=i,family=("ports","groups")[i%2],a=initial(A),b=initial(B),c=initial(C),
                  first=score(A,f,left["response"]),arms={})
    for arm,out in right["arms"].items():
        result["arms"][arm] = score(B,b,out)
    student = right["arms"]["student"]
    if "fixed" in student:
        result["fixed"] = score(B,b,dict(student,plan=student["fixed"]))
    result["stress"] = disrupt(B,b,student)
    if "transfer" in right:
        result["transfer"] = score(C,b,right["transfer"])
        result["adequate"] = score(sufficient(C),b,right["adequate"])
    if "retain" in right:
        result["retain"] = score(A,f,right["retain"])
        require(right["retain"]["plan"]==left["response"]["plan"],"lost first construction")
    return result


def run(mode):
    fixed = files()
    bank = Register()
    domains = atlas(4),grouping()
    require(tuple(map(len,domains))==(384,203),"worlds")
    laws = list(hidden(SEED))
    require(len(laws)==WORDS and len(set(x for x,y in laws))==len(set(y for x,y in laws))==WORDS,
            "calibrations")
    with Lab(bank.law["replies"]) as lab:
        # Batch by stage solely to give every chain a real mismatched
        # reader of the same age. No sharing of histories or scores.
        left = [first_lesson(lab,bank,i,f) for i,(f,b) in enumerate(laws)]
        print("first batch locked",len(left),flush=True)
        right = []
        for i,(f,b) in enumerate(laws):
            right.append(second_lesson(lab,bank,i,b,left[i]["pages"],
                                       left[(i+1)%WORDS]["pages"],domains))
            if (i+1)%8==0:
                print("second batch",i+1,flush=True)
    reg = bank.finish()
    require(files()==fixed,"changed source")
    seal("weights69",dict(inputs=fixed,**reg),mode)
    _,image = fetch("weights69")
    seal("chains69",dict(inputs=fixed,weights=image,first=left,second=right),mode)
    # All predictions and actions are now durable. Reopen before grading.
    locked,key = fetch("chains69")
    require(locked["weights"]==image and locked["first"]==left and locked["second"]==right,
            "decision drift")
    rows = [grade(i,f,b,locked["first"][i],locked["second"][i],domains)
            for i,(f,b) in enumerate(laws)]
    require(files()==fixed,"changed sources")
    seal("results69",dict(decisions=key,reader=image,rows=rows),mode)
    print("complete",Counter((r["first"]["ok"],r["arms"]["student"]["ok"],
          r.get("transfer",{}).get("ok")) for r in rows))


if __name__=="__main__":
    require(sys.argv[1:] in (["check"],["record"]),"usage")
    run(sys.argv[1])
