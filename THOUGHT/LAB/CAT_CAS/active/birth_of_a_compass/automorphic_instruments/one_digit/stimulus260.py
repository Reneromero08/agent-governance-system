"""Regenerate exactly the charged Study 258 packets and remove all level labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh stimulus260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

import os
from pathlib import Path
from random import Random
import numpy as np
from observer258 import AT,SCALE,plan
from run258 import archive
from grade254 import load
from thin258 import BASE
from peel227 import mode,need,save,lock,encoded,digest

SOURCE = ("PLAN260.md","stimulus260.py","sealed258.json","run258.py","thin258.json",
          "observer258.py","dense251.txt","sample242.py","levels240.py",
          "picard230.py","waves251.py","rerender251.py")


def run():
    grid = load("thin258.json")["design"]
    bank = plan(grid)
    data = archive(*bank[:2])
    noise = np.where(bank[0][:,AT[3665]]>=0,1,-1)*(int(BASE*SCALE/2**27)-1)
    data += noise[:,None]
    packet = digest(data.tobytes())
    reference = load("sealed258.json")["archive"]
    need(packet==reference["packet"] and reference["mode"]==3665 and
         reference["depth"]==27 and data.shape==(10240,76),"Frozen packet")
    order = list(range(76))
    Random(260101).shuffle(order)
    public = np.ascontiguousarray(data[:,order]+SCALE,dtype="<i8").tobytes()
    path = Path(os.environ["TMPDIR"])/"stimulus260.i8"
    if not path.exists():
        with path.open("xb") as f:
            f.write(public)
    need(not path.is_symlink() and path.read_bytes()==public,"Cached stimulus")
    print("76 anonymous columns",packet,digest(public))
    return dict(prior=packet,public=digest(public),sites=10240,cases=76,depth=27,
                horizon="8907.93",scale=SCALE,precision_units=76*10240*27)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("stimulus260.json",encoded(dict(inputs=src,**run())),write)
