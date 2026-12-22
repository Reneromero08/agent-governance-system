"""Trace the two shared symbols that collapse all three distinctions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot290.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test common labels with an independently calibrated spatial reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: seed-only numerical cosine waves and synthetic digitization
"""
import json
from io import BytesIO
from pathlib import Path
import sys

from PIL import Image, ImageDraw
from plot284 import font
from design282 import check


def draw():
    data = json.loads(Path("transfer290.json").read_bytes())
    proof = json.loads(Path("audit290.json").read_bytes())
    a,b,c = proof["local"]
    check(a["new"] in c["old"] and b["new"]==c["new"],"bridge")
    cases = [p["stats"] for p in data["panels"]]
    bg,ink,gray,teal,blue,rust,pale = "#faf9f3","#112b40","#475d6c","#006c60","#315c89","#a44121","#dce8e6"
    im = Image.new("RGB",(2400,1760),bg)
    d = ImageDraw.Draw(im)

    def txt(x,y,s,n=16,b=False,color=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=color,anchor=anchor)

    def line(x,y,u,v,color,w=1):
        d.line((2*x,2*y,2*u,2*v),fill=color,width=2*w)

    txt(44,38,"PRIMON     /     STUDY 290                                   76 LEVELS     /     NEW SPATIAL READER",15,True,teal)
    txt(44,92,"One trio accounts for all three lost distinctions",34,True)
    txt(44,143,"How many of the original 65 pairs stay distinguishable?",20,False,gray)
    for i,(k,title) in enumerate([("fresh","New instrument alone"),("tagged","One rule, instrument identified"),("pooled","One rule, instrument hidden")]):
        y = 198 + 45*i
        n = sum(t[k] for t in cases)
        txt(45,y,title,18,True)
        for j in range(65):
            x = 437+9*j
            line(x,y-10,x,y+10,teal if j<n else rust,6)
        txt(1151,y,f"{n} / 65",22,True,ink,"rm")
    line(44,330,1156,330,gray)
    txt(44,370,"Primary 47   /   Same signs, three possible secondaries",23,True)
    txt(44,411,"Sharing a report forces equal labels when the reader is hidden. Wave 73 links the other two.",18,False,gray)
    for left,right,label,source in [(142,600,a["new"],"new with old"),(600,1058,c["new"],"new with new")]:
        x = (left+right)/2
        line(left,510,right,510,rust,3)
        txt(x,478,f"Mask {label}",20,True,rust,"mm")
        txt(x,543,source,17,False,gray,"mm")
    for x,r in zip([142,600,1058],[a,c,b]):
        d.ellipse((2*x-80,940,2*x+80,1100),fill=ink)
        txt(x,510,str(r["pair"][1]),25,True,bg,"mm")
    txt(44,610,"Which distinction did the flags discard?",22,True)
    txt(44,649,"Order the two variance intervals already measured. This comparison was found after grading.",17,False,gray)
    for x,label in [(44,"Secondary"),(285,"New mask"),(572,"Variance at 5 minus variance at 17"),(1050,"Order")]:
        txt(x,700,label,16,True,gray)
    for j,r in enumerate([a,b,c]):
        y = 738+41*j
        l,h = [r[k]/proof["denominator"] for k in ("lo5_minus_hi17","hi5_minus_lo17")]
        color = teal if l>0 else blue
        txt(47,y,str(r["pair"][1]),19,True)
        txt(290,y,str(r["new"]),19)
        txt(575,y,f"[ {l:+.7f},   {h:+.7f} ]",18,True,color)
        txt(1050,y,"V\u2085 > V\u2081\u2087" if l>0 else "V\u2085 < V\u2081\u2087",18,True,color)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    raw = draw()
    path = Path("BRIDGE290.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"image")
