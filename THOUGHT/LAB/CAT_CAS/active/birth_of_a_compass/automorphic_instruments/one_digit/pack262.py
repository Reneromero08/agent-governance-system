"""Prepare the coarse channel without disclosing the residuals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pack262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from pathlib import Path
from math import floor
import os
import numpy as np
from posterior260 import E,N,SCALE,tapes
from peel227 import lock,digest,save,mode,need,encoded

SRC = ("pack262.py","PLAN262.md","stimulus260.py","stimulus260.json","posterior260.py")
HALF = floor(7*E*SCALE)
WIDTH = 2*HALF


def run():
    raw = tapes()
    before = digest(raw.tobytes())
    need(np.max(abs(raw))<4*SCALE,"Range")
    # Ties go up. The residue is in [-HALF, HALF-1]. No residue,
    # fine key or extremal error is supplied to the reader.
    coarse = (raw+HALF)//WIDTH*WIDTH
    diff = raw-coarse
    need(np.min(diff)>=-HALF and np.max(diff)<HALF and
         digest(raw.tobytes())==before,"Expansion")
    path = Path(os.environ["TMPDIR"])/"pilot262.i8"
    data = coarse.astype("<i8").tobytes()
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    need(not path.is_symlink() and path.read_bytes()==data,"Changed tape")
    top = (4*SCALE+HALF)//WIDTH
    return dict(coarse=digest(data),levels=76,sites=N,width=WIDTH,depth=24,
                bytes=len(data),index_bits=(2*top).bit_length(),residue_bits=(WIDTH-1).bit_length())


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("pack262.json",encoded(dict(inputs=src,**run())),write)
