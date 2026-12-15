"""Load the ancestor and carry new records through reversible, sealed .holo transfers.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"learning_from_failures"
sys.path.insert(1, str(PREV))
import run44
from evidence44 import historical, halves, pick, masked_replay, training, require, pin, checksum
from geometry import move, envelope, open_record, pack, transition, digest
from grade44 import checked, paired
from scale44 import symbols, extend
from trial44 import complete
from induct44 import propose, transform
from books43 import b, join
from worlds43 import PREFIX, PRIMARY, FUTURE

ANCESTOR = "879c6638d1c50ff0b7c3a983f0b59d3d653e7a962f210a3cfd84aaa598e67a4b"
KIND = "compass.recall."


def previous():
    reader, ref = run44.fetch("reader44")
    require(ref == ANCESTOR and reader["inputs"] == run44.inputs(), "changed ancestor")
    return reader["writer"]


def seal(name, data, mode):
    obj = json.loads(pack(data))
    raw = envelope(KIND+name,obj,[transition({},obj,"synthesize a memory program",0)],
                   "separate recall and independent future evidence")
    block, proof = move(raw)
    sha = digest(block)
    require(proof["restored"] and raw==block and proof["pre_hash"]==proof["post_hash"]
            and open_record(block,sha,KIND+name)==obj,"failed transfer")
    path,lock = HERE/(name+".holo"),HERE/(name+".sha256")
    if mode=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(block)
    require(path.read_bytes()==block,"packet differs "+name)
    if mode=="record" and not lock.exists():
        with lock.open("x") as stream:
            stream.write(sha+"\n")
    require(lock.read_text().strip()==sha,"pin "+name)
    print(name,sha,len(raw),flush=True)
    return sha


def fetch(name):
    block, proof = move((HERE/(name+".holo")).read_bytes())
    sha = (HERE/(name+".sha256")).read_text().strip()
    require(proof["restored"],"dirty transfer")
    return open_record(block,sha,KIND+name),sha


def build(base):
    trails,bill = training(base[-1])
    edits = base[1][0][1:]
    return [[transform(r,edits) for r in symbols(t)] for t in trails],bill
