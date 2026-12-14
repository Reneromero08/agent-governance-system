"""Rebuild the original measurements, replay paid transcripts and check the training decisions.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from hashlib import sha256
from random import Random

import numpy as np

from records import ROOT,check,read,sources,LEARN,TRANSFER,ANCESTOR,START,LIMIT
from changing_sources import tasks,generate
from reader_process import suite,diagnose,learn,validate,PREVIOUS,ONLINE
from plans import DURATIONS,GATES,INITIAL,CALIBRATION,unpack,duration
from raw_check import physical
from induction import candidates,winner


def inspect(row,design,spec):
    key,gate,mode = design
    packet = unpack(row["log"])
    check(len(packet)==LIMIT and max(packet)<130,"Bad transcript length or order")
    acts,obs = np.divmod(np.frombuffer(packet,dtype=np.uint8),2)
    check(int(obs.sum())==row["hits"] and int(obs[:START].sum())==row["prefix"],"False reward")
    rng = Random(922445)
    if mode=="online":
        ref = spec[1]
        for a,b in zip(acts,obs,strict=True):
            check(a==ref,"Different online order")
            if not b:
                ref = (ref+rng.randrange(1,65))%65
        return acts,obs
    passes,rounds = DURATIONS[key]
    start = duration(key)
    end = 390*passes
    check(acts[:end].tolist()==INITIAL[:end],"Altered survey")
    hits = obs[:end].reshape(-1,6).astype(int).sum(axis=1)
    positions = acts[:end:6]
    total = np.bincount(positions,weights=hits,minlength=65)
    second = np.bincount(positions,weights=hits**2,minlength=65)
    rank = np.argsort(-total,kind="stable")[:2].tolist()
    order = np.argsort(total**2-2*passes*second,kind="stable")
    rank += [int(a) for a in order if a not in rank][:4]
    check(rank==row["orders"] and
          acts[end:start].tolist()==[rank[j] for j in CALIBRATION[:rounds*6]],"Wrong schedule")
    if mode=="stay":
        z = 0
        for a,b in zip(acts[start:],obs[start:],strict=True):
            check(a==rank[z],"Unfaithful shortlist baseline")
            if not b:
                z = (z+rng.randrange(1,6))%6
        return acts,obs
    opts = row["options"]
    idx = min(range(len(opts)),key=lambda j:(opts[j]["cost"],len(opts[j]["model"]["e"])))
    check(idx==row["idx"]==winner(opts,spec[0]) and set(acts[start:])<=set(rank),
          "Lost validation decision")
    rival = min(range(1,len(opts)),key=lambda j:(opts[j]["cost"],len(opts[j]["model"]["e"])),default=0)
    check(rival==row["rival"] and len(opts[0]["model"]["e"])==1,"Wrong rival")
    if mode=="fixed":
        check(all(a==rank[np.argmax(opts[0]["model"]["e"][0])] for a in acts[start:]),
              "Nonconstant control")
    if design==PREVIOUS:
        reference = candidates(obs[end:start].tobytes())
        check(reference[winner(reference,spec[0])]==opts[idx],"Different parent")
    return acts,obs


def verify_trial(world,records,designs,bill,spec):
    check(len(records)==len(designs)==bill["width"] and bill["case"]==world["stamp"]
          and bill["charged"]==len(records)*LIMIT and bill["visits"]==bill["charged"]*world["cost"],
          "Unmatched bill")
    logs = [inspect(row,d,spec) for row,d in zip(records,designs,strict=True)]
    acts,obs = [np.stack(arrays,axis=1) for arrays in zip(*logs,strict=True)]
    check(sha256(np.hstack((acts,obs)).tobytes()).hexdigest()==bill["transcript"],
          "Bad pipe hash")
    for i,v in enumerate(world["rows"]):
        check(all((v>>int(a))&1==b for a,b in zip(acts[i],obs[i],strict=True)),"Other feedback")
    return logs


def audit_development(pin):
    training = read("experience.holo",pin,LEARN)
    check(training["ancestor"]==ANCESTOR and training["sources"]==sources(*training["sources"]),
          "Changed learning")
    d = training["data"]
    spec = training["reader"]
    base,other,valid = d["initial"],d["more"],d["validation"]
    report = diagnose(base)
    selected = learn(base,other)
    key,gate = selected["proposal"]
    decision = validate([key,gate],valid)
    check(selected==d["selection"] and decision==d["decision"],"Different proposal")
    plans = [[PREVIOUS,ONLINE],report["tests"],[[key,0,"policy"],[key,gate,"policy"]]]
    charged = visits = 0
    for stage,rows,designs,bills in zip(["fit","fit","validate"],[base,other,valid],
                                       plans,training["bills"],strict=True):
        if not designs:
            check(not rows and not bills,"Phantom training")
            continue
        for task,trial,bill in zip(tasks(stage),rows,bills,strict=True):
            world = generate(*task)
            verify_trial(world,trial,designs,bill,spec)
            charged += bill["charged"]
            visits += bill["visits"]
    return dict(purchases=charged,visits=visits,selection=selected,decision=decision,reader=spec)


def load(stage,pin,model,study):
    data = read(stage+".holo",pin,TRANSFER)
    decision = study["decision"]
    check(data["model"]==model and data["stage"]==stage and data["sources"]==sources("cold_transfer.py")
          and data["reader"]["program"]==[*decision["proposal"],int(decision["accepted"])]
          and data["reader"]["spec"]==study["reader"]
          and data["deployed"]==("proposed" if decision["accepted"] else "duration")
          and data["plans"]==suite(decision["proposal"]),"Altered deployment")
    # The canonical packet sorts object keys. Pipe bytes keep the
    # original declared suite order, which was checked above.
    data["plans"] = suite(decision["proposal"])
    return data
