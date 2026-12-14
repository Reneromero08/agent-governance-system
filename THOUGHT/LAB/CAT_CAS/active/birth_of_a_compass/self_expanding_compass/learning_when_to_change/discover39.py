"""Discover a bank comparison, learn a decision rule and save Reader 39.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instructions, old paid labels and generated practice sessions
VERIFICATION INPUTS: source pins, old and new decodes, frozen forecasts and independent tests
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import sys
from operator39 import OLD, require, ACTIONS
from sessions39 import training
from learn39 import develop
from policy39 import fit
from feedback39 import encode, decode, learn, learn_pair
from reader39 import parent, install, sources, seal, restore, digest, ident

FILES = ("operator39.py","learn39.py","policy39.py","sessions39.py","feedback39.py",
         "reader39.py","discover39.py","protocol.md")


def train(mode):
    net,history,(reader,code) = parent()
    rule,static,local = develop(reader,code)
    require(isinstance(static,int), "new one-job tree, no matching writer")
    records = training(code,rule)
    repeat, paid = fit(records,static)
    fees = paid["fixed"]
    pair = sorted(range(len(fees)),key=fees.__getitem__)[:2]
    older = [learn(records,i) for i in pair]
    contextual = learn_pair(records,pair)
    candidates = older+[contextual]
    def grade(item):
        return min(path[-1] for path in item[1]["paths"])
    plan,_ = min(candidates,key=grade)
    payload = encode(rule,static,plan)
    require(decode(payload)==(rule,static,plan), "codec")
    # Report work used by training separately. Count table fits and
    # repeated policy evaluations as well as primitive measurement bills.
    preparation = dict(join=sum(local["recipe"]["costs"].values()),
         row_trials=sum(local["costs"]),tree=sum(local["budget"].values()),
         replay=paid["train_work"],priced_rows=paid["evaluated_rows"],
         feedback_rows=sum(r[1]["rows_scored"] for r in candidates))
    experiment = dict(local=local, repeat=repeat, paid=paid, candidates=candidates,
         training=ident(records), preparation=preparation, input=sources(*FILES),
         inherited={f:digest((OLD/f).read_bytes()) for f in
            ("inherit38.py","sensor.py","test38.py","history38.py")},payload=payload)
    item = install(net,history,payload)
    item["trial"] = ident(experiment)
    pin = seal("reader39.holo",mode,item)
    require(restore(pin)==((reader,code),(rule,static,plan)), "cold read")
    seal("fit39.holo",mode,dict(reader=pin,experiment=experiment))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    train(sys.argv[1])
