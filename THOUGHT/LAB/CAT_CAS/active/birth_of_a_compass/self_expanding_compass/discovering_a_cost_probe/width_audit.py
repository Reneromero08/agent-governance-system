"""Post-score independent checks for the quadratic query depth argument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from collections import Counter

from probe_memory import ROOT,TREES,cli,digest,ident,load,save
from learn_probes import check
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
from pilot_effects import audit
import json

PROOF = "0fb388f9380605aa6a71ddf99d8e925135666f597c0737fb833e3998ca475c01"
OLD = "3aa691396478ed8f5042218a4bdd22d97d5c1fb217b4228ae0f51c60494aecce"
PIN = "45f541455bbec30c9fa097b97af6fc468e8c7ca44cd065c45e381734990d6884"


def proof():
    code = (ROOT/"Width.lean").read_text()
    locked,key = extract_locked_skeleton(code)
    check(digest(code.encode())==PROOF and locked.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(locked,code)[0],"Lock drift")
    result = certify_lean_source(code,original_locked_source=locked)
    reports = [f"'Width.{k}' depends on axioms: [propext, Quot.sound]" for k in
               ("twoActive","singleActive","oneBill")]
    reports += ["'Width.noSecondSeparation' depends on axioms: [propext, Classical.choice, Quot.sound]"]
    check(result.status=="lean_kernel_verified" and result.passed and
          result.certificate_sha256==PROOF and result.lock_sha256==key and
          result.compiler_output.splitlines()==reports,result.compiler_output[:300])
    return dict(proof=PROOF,locked=key,status=result.status,reports=reports)


def edges(r):
    # Endpoints have lower x and y bits zero. At position i,
    # y has a one, x toggles, and all higher bits are free.
    for i in range(r):
        d = 1<<i
        for y in range(d,1<<r,2*d):
            for x in range(0,1<<r,2*d):
                w = (y<<r)+x
                yield [w,w+d,4]


def predict(q,r,s):
    # Calculate differences of a quadratic symbolically by row.
    out = 0
    for i in range(r):
        linear = flip = 0
        for op,a,b in q:
            if op==0:
                flip ^= int(a==i)
            else:
                if op in (2,3):
                    if a==i:
                        linear ^= 1<<b
                    if b==i:
                        linear ^= 1<<a
                if op in (1,3):
                    flip ^= int(a==i)^int(b==i)
        lower = (2<<i)-1
        amount = 4**(r-i)
        if linear&~(lower|(lower<<r)):
            out += amount//2
        else:
            out += amount*(flip^(((s^(1<<(r+i)))&linear).bit_count()%2))
    return out


def check_width(tree,block,main):
    r = block["rank"]
    check(main["tree"]==ident(tree) and tree["rank"]==r,"Changed inherited search")
    base,terms = audit(tree)
    check(terms==sorted(edges(r)) and base==main["calibration"]["base"],"Unexpected layers")
    seen = set()
    counts = {}
    for arm,g in block["graphs"].items():
        by_depth = {}
        stack = [(0,0)]
        while stack:
            i,depth = stack.pop()
            nd = g["nodes"][i]
            if "request" not in nd:
                continue
            question = tuple(tuple(y) for y in nd["request"])
            seen.add(question)
            by_depth.setdefault(depth,set()).add(question)
            for price,j in nd["children"]:
                check(all(predict(question,r,s)==price*4 for s in g["nodes"][j]["live"]),
                      "Incorrect derivative price")
                stack.append((j,depth+1))
        counts[arm] = [len(by_depth[k]) for k in sorted(by_depth)]
    return dict(rank=r,pairs=len(terms),counts=counts,queries=len(seen))


def verify(write,pin):
    proof_record = proof()
    old = (ROOT.parent/"learning_when_to_stop"/"first.holo").read_bytes()
    scored = (ROOT/"scores.json").read_bytes()
    check(digest(old)==OLD and digest(scored)==pin,"Unpinned results")
    earlier = json.loads(old)["geometry"]["coordinates"]["data"]["blocks"]
    probes = load("probes.holo",TREES,PIN)
    summaries = [check_width(b["tree"],q,s) for b,q,s in zip(
        earlier,probes["blocks"],json.loads(scored)["results"],strict=True)]
    print(summaries,flush=True)
    save("width.json",dict(prerequisite=pin,observer=PIN,earlier=OLD,
                           checks=summaries,certificate=proof_record),write)


if __name__=="__main__":
    verify(*cli(1))
