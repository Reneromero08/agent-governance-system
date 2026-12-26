"""Issue all field cuts and new signed questions after fixing the records.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import random
from archive import pin,need,save

SEALED="e254fc7fbbd2b4f399eae7d63711e8b04e87f3c33850bd3049a892c1407a03f3"


if __name__=="__main__":
    need(pin("recordings.json")==SEALED,"record seal")
    rng=random.Random(int(SEALED,16))
    questions=[[[rng.randrange(-127,128) for _ in range(6)] for _ in range(64)]
               for _ in range(2)]
    save("questions",dict(origin=SEALED,cuts=list(range(32,63)),contrasts=questions))
