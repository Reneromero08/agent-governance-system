"""Read the frozen parent, check dependencies and bind the experiment packets.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"challenging_consensus"
sys.path.insert(1,str(PARENT))
from blind50 import (require,pack,move,digest,open_record,transition,envelope,pin,
                     checksum,WINDOW,fetch as previous,lineage,transform,vote)
from rivals47 import project,HORIZON
from run50 import READER,files as older
sys.path.insert(1,str(HERE.parents[1]))
import compass_world as cw

HISTORY = "aee4b56b54e8d1a2cdd5cb5b40d06ba34069df8d19855be9aa5feefcd89d9c6a"


def sources():
    sensor = pin(Path(cw.__file__))
    tape = pin(HERE.parents[2]/"birth_of_a_distinction/world.py")
    require(sensor=="f075d5f822aab1a9e0b166b1f023dfd4a61b2d9c51c474f73e3cd0e3b2477c05"
            and tape=="e25317f7580c41d72736bce8455abe6596fc59ec4fcbca860c00d3deffad5f86",
            "sensor drift")
    return dict(sensor=sensor,tape=tape,prior=older(),history=HISTORY,code={n:pin(HERE/n) for n in
                ("frame51.py","identify51.py","reference51.py","quotient51.py","run51.py",
                 "archive51.py","grade51.py","protocol.md")})


def seal(name,obj,mode):
    require(mode in ("record","check"),"mode")
    payload = json.loads(pack(obj))
    kind = "compass.expand."+name
    raw = envelope(kind,payload,[transition({},payload,"learn critical inputs",0)],
                   "discover a map by acting on possible completions")
    block,proof = move(raw)
    tag = digest(block)
    require(block==raw and proof["restored"] and proof["pre_hash"]==proof["post_hash"]
            and open_record(block,tag,kind)==payload,"packet")
    for ext,data in ((".holo",block),(".sha256",(tag+"\n").encode())):
        path = HERE/(name+ext)
        if mode=="record" and not path.exists():
            with path.open("xb") as out:
                out.write(data)
        require(path.read_bytes()==data,"packet drift "+name)
    print(name,tag,len(raw),flush=True)


def fetch(name):
    block,proof = move((HERE/(name+".holo")).read_bytes())
    tag = (HERE/(name+".sha256")).read_text().strip()
    require(proof["restored"] and digest(block)==tag,"seal")
    return open_record(block,tag,"compass.expand."+name),tag
