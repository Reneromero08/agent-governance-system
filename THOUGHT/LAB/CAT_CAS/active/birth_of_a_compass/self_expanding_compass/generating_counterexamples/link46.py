"""Authenticate the inherited controller and keep this experiment's packets separate.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run46.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test forgetting using the worlds an incomplete rule can generate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"generating_memory"
sys.path.insert(1,str(OLD))
from link45 import (pin, require, pack, envelope, move, open_record, digest, transition,
                    checksum, fetch as old, build, masked_replay, transform, historical,
                    halves, pick, paired, checked, PRIMARY, FUTURE)
from pair45 import ACTION, files as parent_files
from question45 import recover
import json


def lineage():
    reader,law,ref = recover()
    action,receipt = old("actions45")
    require(receipt==ACTION and action["reader"]==ref,"wrong parent")
    require(all(pin(OLD/f)==h for f,h in action["files"].items()),"actuator drift")
    return reader,law,action["fit"]["terms"]


def seal(name,obj,mode):
    payload = json.loads(pack(obj))
    kind = "compass.counterexamples."+name
    raw = envelope(kind,payload,[transition({},payload,"replay imagined alternatives",0)],
                   "keep simulated answers separate from deployment")
    block,proof = move(raw)
    sha = digest(block)
    require(block==raw and proof["restored"] and proof["pre_hash"]==proof["post_hash"] and
            open_record(block,sha,kind)==payload,"transfer")
    path = ROOT/(name+".holo")
    lock = ROOT/(name+".sha256")
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(block)
    require(path.read_bytes()==block,"packet drift")
    if mode=="record" and not lock.exists():
        with lock.open("x") as f:
            f.write(sha+"\n")
    require(lock.read_text().strip()==sha,"digest drift")
    print(name,sha,len(raw),flush=True)
    return sha


def fetch(name):
    sha = (ROOT/(name+".sha256")).read_text().strip()
    raw,proof = move((ROOT/(name+".holo")).read_bytes())
    require(proof["restored"] and digest(raw)==sha,"lost evidence")
    return open_record(raw,sha,"compass.counterexamples."+name),sha
