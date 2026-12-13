"""Trace the finite evidence from Git objects to the final cold comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, repeat discovery after outside transfer at fixed resources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh synthetic decks and affine devices with frozen native programs
"""
from hashlib import sha256
import json
import subprocess
import sys

from repeat import HOME, LINEAGE, PIN, ROOT, SHARED, check, checked, digest, ident, reopen
from inquiry_core import parameter_changes, unpack
from audit_inquiry import old_results
from transfer_base import CAPS, LAB, bind, proof
from learning_to_inquire.run import BLIND, COLD, SCORES
from outside_handoff.run import SEAL, SCORES as OUTSIDE_SCORE
from shared_measurements.run import SCORES as LARGE
from fit_share import recover

BASE = ROOT.parent
REPORTS = {
    "search_policy":"2443fafe5be6d500f94e4b46ed986f632e363c5723ec6435a36962aca0b05c7e",
    "paired_search":"7c3d6956be851bedafee993ca9f6b983a68ab7cd2d9674eb1825dcd28432483e",
    "joint_invention":"7edc063b9d9d68287d7288b39a3fa21b3cd3037edfe18c11ff479d1f3ec6fb1c",
    "learning_edits":"fd1bd4aec5dfd0768cf890d70787c4a20fcc20649f7db40da7b86b2ed4a48805",
    "learning_to_inquire":SCORES, "outside_handoff":OUTSIDE_SCORE, "shared_measurements":LARGE,
    "replacement":"fccc9919cd0df329fe9f562b2d34595cad3bc62c4c54e5f14a30412fd6250503",
}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=BASE)


def historical(commit,path):
    return git("show",commit+":"+str(path.resolve().relative_to(LAB.parents[1])))


def payload(path,pin):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest()==pin,"Changed "+str(path))
    return json.loads(raw)


def node(raw):
    return json.loads(raw)["geometry"]["coordinates"]


def ancestry():
    # Independently link the saved bytes, starting at the original Git object.
    first = BASE/"learned_coordinates/closure/successor.holo"
    raw = historical("36fffae5",first)
    check(first.read_bytes()==raw,"Starting reader changed")
    pilot = (BASE/"search_policy/candidate.holo").read_bytes()
    check(node(pilot)["previous"].encode()==raw,"Wrong pilot")
    prior = pilot
    for j in range(1,4):
        current = (BASE/f"paired_search/generation{j}.holo").read_bytes()
        check(node(current)["base"].encode()==pilot and
              node(current)["previous"]==digest(prior),"Pair lineage")
        prior = current
    joint = (BASE/"joint_invention/reader.holo").read_bytes()
    check(node(joint)["parent"].encode()==prior,"Joint lineage")
    prior = joint
    for j in range(1,4):
        current = (BASE/f"learning_edits/edit{j}.holo").read_bytes()
        v = node(current)
        check(v["source"].encode()==joint and v["journal"][-1]["parent"]==digest(prior)
              and v["journal"][-1]["weights"]==ident(v["weights"]),"Edit lineage")
        prior = current
    print("Verified starting packet",digest(raw),"through edit3",digest(prior),flush=True)
    return prior


def cost(log):
    samples = list(log["validation"].values())+[log["exploration"]]+log["candidates"]
    return [len(log["candidates"]),sum(x["plans"] for x in samples),
            sum(x["evaluated"] for x in samples)]


def lineage(source):
    meta = checked("lineage.json",LINEAGE)
    blind = checked("blind.json",BLIND)
    cold = checked("cold.json",COLD)
    audit = checked("scores.json",SCORES)
    # All listed code and evidence existed before any of the three updates.
    for path,pin in meta["hashes"].items():
        target = HOME/path
        revision = "0e92be7c" if target.name.startswith("reader") else "d5c042a1"
        check(digest(historical(revision,target))==pin,"Producer changed "+path)
    previous,events,prior = source,[],node(source)["weights"]
    old_cost,new_cost = [],[]
    for j in range(1,4):
        meta_row = meta["rounds"][j-1]
        raw = (HOME/f"reader{j}.holo").read_bytes()
        obj,codes = reopen(raw,meta_row["pin"])
        e = obj["events"][-1]
        data = e["data"]
        check(obj["source"].encode()==source and obj["events"][:-1]==events and
              e["rd"]==j and e["parent"]==digest(previous)==meta_row["parent"] and
              e["before"]==ident(prior) and e["weights"]==ident(obj["weights"]) and
              e["kept"] and data["selected"],"Discontinuous update")
        changes = parameter_changes(prior,obj["weights"])
        check(changes==e["training"]["changes"] and sum(changes.values())==2096,
              "Weights differ from receipt")
        check(data["diagnosis"]["family"] and not data["diagnosis"]["failed"]["success"] and
              data["prediction"]["rule"]==list(unpack(codes[-1])[0]) and
              data["validation"]["after"]["solved"]>data["validation"]["before"]["solved"],
              "Missing diagnosis or improvement")
        check(unpack(codes[-2])[0]!=unpack(codes[-1])[0],"Unchanged active learning rule")
        if j==1:
            intervention = data["intervention"]
            check(intervention["orbit"]==[1]*4 and set(intervention["readings"])=={-128,128},
                  "No new observation")
        receipt = blind["rounds"][j-1]
        program = payload(HOME/f"trees{j}.holo",receipt["pin"])["geometry"]["coordinates"]
        check(program["parent"]==digest(raw)==receipt["parent"] and
              program["tests"]["evidence"]==ident(obj["events"]),"Mislinked discovery")
        reset = program["tests"]["reset"]
        old_cost.append(cost(reset))
        new_cost.append(cost(data))
        results = audit["rounds"][j-1]
        checks = cold["rounds"][j-1]
        check(checks["pin"]==receipt["pin"] and len(checks["tests"])==128 and results["passed"]
              and results["arms"]["old_access"]["solved"]==0,"Failed cold comparison")
        print("Round",j,"rule",unpack(codes[-1])[0],"validation",meta_row["validation"],
              "cold",results["arms"]["current"]["solved"],results["arms"]["previous"]["solved"],
              "changes",sum(changes.values()),flush=True)
        previous,events,prior = raw,obj["events"],obj["weights"]
    check(digest(previous)==PIN and audit["admitted"] and old_results(obj)==audit["retained"],
          "Failed prior replay")
    print("Programs / trees / split scores",list(map(sum,zip(*new_cost))),
          "reset",list(map(sum,zip(*old_cost))),flush=True)
    return obj,codes


def outside(obj,codes,report):
    packet = payload(BASE/"outside_handoff/senders.holo",SEAL)["geometry"]["coordinates"]
    git("merge-base","--is-ancestor","c28bc245","d26b339c")
    for filename,pin in packet["outside"].items():
        check(digest(historical("c28bc245",LAB/filename))==pin,"Outside input drift "+filename)
    bind()
    policies = {k:list(unpack(code)[0]) for k,code in zip(report["arms"],codes,strict=True)}
    check(packet["parent"]==PIN and packet["proof"]==proof() and
          packet["policies"]==ident(policies) and report["programs"]==policies
          and packet["evidence"]==ident(obj["events"]),"Different evidence or programs")
    check(set(packet["discoveries"])==set(report["tasks"])==set(CAPS) and
          report["reference_verified"]==15,"Missing transfer cases")
    outcomes = {}
    for arm in report["arms"]:
        solved = set()
        scored = attempts = 0
        for name,tests in packet["discoveries"].items():
            row = report["tasks"][name][arm]
            trace = tests["canonical"][arm]
            limit,symbols = CAPS[name]
            check(tests["ceiling"]==[limit,symbols] and
                  trace["work"]==row["work"] and trace["attempts"]==row["attempts"],
                  "Different ceilings or work")
            scored += row["work"][0]
            attempts += row["attempts"]
            cold = row["delivery"]
            check((cold is None)==(trace["program"] is None),"Lost deployment")
            if cold is not None:
                check(cold["depth"]<=limit and cold["symbols"]<=symbols and cold["rows"]>0,
                      "Over budget")
                solved.add(name)
        print(arm,len(solved),"outside transfers",scored,"split scores",attempts,"colors")
        outcomes[arm] = solved
    added = outcomes["final"]-outcomes["initial"]
    check(report["passed"] and not outcomes["initial"]-outcomes["final"] and
          set(report["wins"])==added and len(added)>=2,"Transfer threshold missed")
    print("Added",sorted(added),flush=True)


def main():
    check(sys.argv[1:]==["check"],"Use check")
    reports = {tag:payload(BASE/tag/"scores.json",pin) for tag,pin in REPORTS.items()}
    for tag,data in reports.items():
        for path,pin in data.get("hashes",{}).items():
            check(digest((BASE/tag/path).read_bytes())==pin,"Changed producer "+path)
    obj,codes = lineage(ancestry())
    outside(obj,codes,reports["outside_handoff"])
    additional,_,_ = recover(SHARED)
    check(digest(additional["parent"].encode())==PIN and reports["shared_measurements"]["verified"]
          and reports["replacement"]["passed"],"Missing replacement replay")
    repeat = reports["replacement"]
    for name,pin in zip(["fresh.holo","answers.holo","deployments.json"],repeat["parents"],strict=True):
        check(digest((ROOT/name).read_bytes())==pin,"Different replacement "+name)
    stress = payload(ROOT/"language.json","7198a81b5bdc29f000740c72dfe9f4afc69d0c231a15e47e313c8d58c0c019fd")
    ceiling = max(map(sum,stress["solved"][:108]))
    check(ceiling==sum(row["solved"]["current"] for row in repeat["arms"]),"New bound")
    print("Repeat",repeat["arms"][0]["solved"],repeat["affine"]["totals"][1]["success"])
    print("Validated recorded lineage, deployments and transfer. Original fixed-rule ceiling",ceiling)


if __name__=="__main__":
    main()
