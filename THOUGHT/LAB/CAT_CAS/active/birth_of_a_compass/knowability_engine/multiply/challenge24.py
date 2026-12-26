"""E24 direct product acquisition after the forecast commit.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from data24 import need,dot,pin,read,save,N,S,T,EPS,rounded
from measure import Coefficients,mixed,mixtures,inventory
from random import Random

SEAL="9223eb8f3512a29c9cf2d4b1d68e712832a34306ffc0191a7b6a8350bf0fb162"


def panel(p,obs,choice):
    _,xs,ys=inventory()
    cols=mixtures(p)
    instrument=Coefficients(p)
    truth=[]
    audited=False
    for x in xs:
        rows=[]
        for y in ys:
            row=instrument.measure(x,y)
            if not audited and any(row):
                need(instrument.measure(x,y,True)==row,"first nonzero")
                audited=True
            rows.append(mixed(row,cols))
        truth.append(rows)
    need(audited,"all zero")
    # Neither the prediction enclosures nor the decoder produce any channels.
    menu=[r for block in truth for r in block[:12]]
    pos=[max(t,0) for t in choice["direction"]]
    neg=[max(-t,0) for t in choice["direction"]]
    rng=Random(240191+p)
    random=[[rng.randint(1,17) for _ in range(N)] for _ in range(16)]
    weights=[pos,neg]+random
    need(sum(pos)==sum(neg)==choice["mass"] and all(
        dot(pos,h)==dot(neg,h) for h in obs["H"]),"opposite witnesses")
    readings={"choice":menu[choice["best"]],"weak":menu[choice["worst"]],
              "first":menu[0],"single":(obs["X"]+obs["Y"])[choice["single"]],
              "alternate":obs["other"][0],"next":obs["other"][-1]}
    need(len(truth)==8 and all(len(b)==16 for b in truth),"product inventory")
    need(len(set(map(tuple,obs["H"][1:])))==32,"independent baseline")
    plain=obs["H"][1:]+list(readings.values())
    unique=[]
    keys=[]
    for r in plain:
        if r not in unique:
            unique.append(r)
        keys.append(unique.index(r))
    # Duplicate control channels get identical noise. One common baseline for
    # the pair is enforced by the exact kernel, irrespective of later data.
    offset=S//T
    packets=[]
    for i,w in enumerate(weights):
        noise=[rng.choice((-5,5)) for _ in unique]
        if i==0:
            first=noise.copy()
        if i==1:
            noise[:32]=first[:32]
        raw=[]
        for j,r in enumerate(unique):
            t=dot(r,w)
            y=(rounded(t,sum(w)*offset)+noise[j])*offset
            need(abs(t-y*sum(w))+sum(w)<=EPS*sum(w),"raw radius")
            raw.append(y)
        h=[S]+[raw[k] for k in keys[:32]]
        extra={name:raw[k] for name,k in zip(readings,keys[32:],strict=True)}
        packets.append(dict(H=h,extra=extra))
    need(packets[0]["H"]==packets[1]["H"],"baseline changed")
    log=dict(grid=offset,calls=instrument.calls,checked=instrument.checked,
             products=truth,weights=weights)
    return packets,log


def main():
    need(pin("forecasts.json")==SEAL,"forecast seal")
    forecast=read("forecasts")
    need(pin("calibration.json")==forecast["calibration"] and
         pin("measure.py")==read("audit")["source"],"calibration seal")
    pairs=[panel(p,r,f) for p,(r,f) in enumerate(zip(read("calibration")["panels"],
                                                 forecast["panels"],strict=True))]
    save("packets",dict(panels=[p for p,k in pairs],seal=SEAL))
    save("truth",dict(panels=[k for p,k in pairs],seal=SEAL,packets=pin("packets.json"),
                      capture=pin("challenge24.py")))
    print("18 records per panel, 128 independently measured products per panel")


if __name__=="__main__":
    main()
