"""Run the fixed linear decoders using one selected scalar per challenge.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: frozen forecasts, baseline readings and each arm's own extra reading.
VERIFICATION INPUTS: none.
"""
from reader import answer
from data24 import need,pin,save,read


def predict():
    f=read("forecasts")
    packets=read("packets")
    need(packets["seal"]==pin("forecasts.json") and f["reader"]==pin("reader.py"),"decoder")
    out=[]
    for plan,rows in zip(f["panels"],packets["panels"],strict=True):
        out.append({key:[answer(test,r["H"],r["extra"][key]) for r in rows]
                    for key,test in plan["tests"].items()})
    save("answers",dict(panels=out,packets=pin("packets.json"),decoder=pin("predict24.py")))


if __name__=="__main__":
    predict()
