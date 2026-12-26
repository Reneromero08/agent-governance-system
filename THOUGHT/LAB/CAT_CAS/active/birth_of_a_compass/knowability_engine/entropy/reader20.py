"""Frozen decision rule. Reads the compiled thresholds and scalar messages only.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from receipts import read,save,pin,need

SEAL="fc49d157f19f04f1eb300e52d44106957f9f6d4012758dced3e553f0025da99d"


def decide(program,message):
    need(len(program["axes"])==len(message),"missing site")
    z=sum(max(abs(u),abs(v))*q for (u,v),q in zip(program["axes"],message))
    delta=2*z-program["threshold2"]
    if not program["pass_bound"] or not delta:
        return None
    return int(delta<0)


if __name__=="__main__":
    need(pin("instruments.json")==SEAL,"instrument seal")
    design=read("instruments")["panels"]
    calls=[]
    for p,j,message in read("packets"):
        calls.append(decide(design[p]["tasks"][j]["program"],message))
    save("decisions",dict(calls=calls,seal=SEAL,input_digest=pin("packets.json")))
