"""Read only the sealed coefficients and anonymous quantized replies.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from common import pin,read,save,check,O,T,U


def decode(packet,rule):
    check(len(packet)==len(rule["sites"])*2,"site count")
    d=T*U
    return [(2*(f[0]*U+sum(a*b for a,b in zip(f[1:],packet,strict=True)))*O+d)//(2*d)
            for f in rule["forms"]]


if __name__=="__main__":
    rules=read("filters")
    observations=read("observed")
    check(pin("filters")==observations["filters"],"changed sites")
    predictions={}
    for tag,packets in observations["panels"].items():
        rule=rules["panels"][tag]["plan"]
        predictions[tag]=[{case:decode(y,rule) for case,y in row.items()} for row in packets]
    save("answers",dict(panels=predictions,observed=pin("observed")))
    print(sum(len(v) for v in predictions.values()),"anonymous packets x 2 recordings")
