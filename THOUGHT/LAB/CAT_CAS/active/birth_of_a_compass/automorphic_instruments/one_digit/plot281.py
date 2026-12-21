"""Contrast dependent fault alarms with surviving evidence from the hardest pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot281.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish two reachable directions from a shared coefficient fault
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves mixture evidence on known coefficient intervals
"""
from functools import cache
from io import BytesIO
from pathlib import Path
import sys
import json
from PIL import Image, ImageDraw, ImageFont
from verify281 import E,RAW,TOUCH,UNIT,read,matrix,band,inject,check


@cache
def font(size,bold):
    name = "DejaVuSans"+("-Bold" if bold else "")
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name+".ttf",2*size)


def draw():
    raw = read()
    report = json.loads(Path("score281.json").read_bytes())
    least,i,j = json.loads(Path("audit281.json").read_bytes())["least"]
    _,bad = inject([2*(lo+hi) for lo,hi in raw[i]],UNIT)
    strong = band(matrix(raw[i],2*E),matrix(raw[j],2*E),4)
    n,u,v = min(((strong&~(wu|wv)).bit_count(),u,v)
                for u,wu in enumerate(TOUCH) for v,wv in enumerate(TOUCH) if u<v)
    check(n==least and not bad&~TOUCH[UNIT],"figure witnesses")
    navy,muted,rule = "#122e40","#475f70","#cdd7dd"
    quiet,loss,live,bg = "#e0e6e6","#b54c2d","#00786f","#fbfaf5"
    img = Image.new("RGB",(2720,1760),bg)
    d = ImageDraw.Draw(img)
    def text(x,y,t,size=17,bold=False,c=navy,a="lm"):
        d.text((2*x,2*y),t,font=font(size,bold),fill=c,anchor=a)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w)-1,2*(y+h)-1),fill=c)
    text(54,40,"COMPASS   /   STUDY 281                                      PRIMON   +   FAULT DETECTION",16,True,live)
    text(52,96,"Can a single faulty reading explain every alarm?",40,True)
    text(54,149,"Each square tests a pair of columns. The three rows compare different pairs of prime operations.",21,False,muted)
    for x,c,t in [(54,quiet,"No certificate"),(286,loss,"Touches a suspect reading"),(636,live,"Survives the fault test")]:
        box(x,187,18,18,c)
        text(x+30,196,t,17,False,navy)
    def grid(y,mask,cut):
        for r,t in enumerate(("A, B","A, C","B, C")):
            text(56,y+14+31*r,t,18,True,muted)
            for k in range(36):
                b = 1<<(36*r+k)
                color = quiet if not b&mask else loss if b&cut else live
                box(140+k*31,y+31*r,27,27,color)
    text(54,256,f"One wave, ID {i}   /   Unit reading corrupted",22,True)
    text(1305,256,f"{bad.bit_count()} alarms, 0 survive",21,True,loss,"rm")
    grid(285,bad,TOUCH[UNIT])
    text(54,425,f"Hardest mixture, IDs {i} + {j}   /   Either share from 25% to 75%",22,True)
    text(1305,425,f"{strong.bit_count()} alarms, {least} survive",21,True,live,"rm")
    grid(455,strong,TOUCH[u]|TOUCH[v])
    text(54,584,f"Worst case removes every test using {RAW[u]} or {RAW[v]}. One disputed reading is allowed per explanation.",18,False,muted)
    box(54,620,1250,1,rule)
    text(54,666,"Guaranteed pairs out of 2,850",23,True)
    text(54,709,"Minimum share of either wave",17,False,muted)
    for k,(field,p) in enumerate((("equal",50),("quarter",25),("tenth",10),("hundredth",1))):
        x=462+216*k
        level=report["counts"]["hist"][field][3]
        text(x,666,f"{level:,}",27,True,live)
        text(x,709,f"{p}% minimum",17,False,muted)
    box(54,752,1250,1,rule)
    text(54,793,"76 archived levels    /    46 normalized coefficient readings    /    108 determinants    /    Absolute error 0.0001",18,True)
    text(54,833,"Synthetic coefficient mixtures. The guarantee covers one arbitrary bad reading and excludes coherent cross-talk.",17,False,muted)
    buf = BytesIO()
    img.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = draw()
    p = Path("MIX281.png")
    if sys.argv[1:]==["--write"]:
        with p.open("xb") as f:
            f.write(data)
    else:
        check(sys.argv[1:]==["--check"],"usage")
    check(data==p.read_bytes(),"replay")
