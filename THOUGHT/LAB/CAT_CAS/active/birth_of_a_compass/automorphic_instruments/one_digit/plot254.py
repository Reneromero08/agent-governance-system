"""Show the fixed-purchase replay, shared precision and two independent obstruction tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from grade254 import load,BASE
from peel227 import mode,save,need

INK = "#122F47"
TEAL = "#00796F"
RED = "#B8462C"
GRAY = "#415C72"
PALE = "#DBE5E9"
GOLD = "#AC6A09"


def page():
    fig = plt.figure(figsize=(12.8,7.7),dpi=140,facecolor="white")
    def text(x,y,s,size=10,c=INK,bold=False,ha="left"):
        fig.text(x,y,str(s),color=c,weight="bold" if bold else "normal",fontsize=size,ha=ha)
    def block(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    def rule(y):
        block(.05,y,.9,.0016,PALE)
    def render():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 254"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,block,rule,render


def archive():
    fig,t,block,line,render = page()
    before,after,scatter = (load(s+"254.json") for s in ("grades","replay","joint"))
    edges = load("edges254.json")
    for item in edges["refinements"]:
        scatter["rows"][item["level"]]["tests"][str(item["target"])] = item["result"]
    levels = [v for v in scatter["rows"] if v["upper"]]
    need(sum(edges["separate"].values())==52 and edges["joint"]==17,"Price change")
    t(.05,.929,"COMPASS    /    STUDY 254                                   PICARD ARCHIVE    /    76 LEVELS",10,TEAL,True)
    t(.05,.858,"Six levels carry the precision cost of five primes",22,INK,True)
    t(.05,.807,"At 41, the blind test exposed interference. A new filter recovered every pair on exactly the same readings.",11,GRAY)
    line(.768)
    t(.05,.707,"Prime 41 with the original purchases",13,INK,True)
    t(.05,.661,"Levels within .03 on both ordered weights",10,GRAY)
    for i,(name,k) in enumerate((("Realized noise","actual"),("Worst case","robust"))):
        y = .581-i*.17
        t(.05,y,name,10,INK,True)
        for j,(z,col,label) in enumerate(((before,RED,"Blind"),(after,TEAL,"Replay"))):
            n = z["summary"]["trials"]["random"][BASE][k]["pass"]
            h = y-.052-j*.05
            t(.05,h,label,9.6,col,True)
            block(.120,h-.003,.281,.025,"#EAF0F2")
            block(.120,h-.003,.281*n/76,.025,col)
            t(.458,h,str(n)+"/76",10,col,True,"right")
    t(.05,.238,"The worst clean error fell from .24462 to .00341.",10,INK,True)
    t(.518,.707,"How one packet covers all five targets",13,INK,True)
    t(.518,.661,"Minimum extra bits per reading, by level and prime",10,GRAY)
    p = ["13","17","29","37","41"]
    cols = [.541,.604,.662,.72,.778,.836,.922]
    for a,k in zip(cols,["Level"]+p+["Joint"],strict=True):
        t(a,.604,k,9.8,GRAY,True,"center")
    for i,z in enumerate(levels):
        y = .555-i*.052
        t(cols[0],y,z["level"],10.2,INK,True,"center")
        for j,k in enumerate(p):
            w = z["tests"][k]
            a,b = w["lower"],w["upper"]
            s = str(a) if a==b else str(a)+"-"+str(b)
            x = cols[j+1]
            block(x-.0275,y-.009,.055,.047,["#F2F5F6","#DCEEE9","#B8E4DA","#83D0BE","#2E9788","#00796F"][b])
            t(x,y,s,10,"white" if b>=4 else INK if b else "#81929D",b>0,"center")
        t(cols[-1],y,z["upper"],11,TEAL,True,"center")
    t(.518,.222,"The other 70 levels require no additional precision.",9.5,GRAY)
    line(.182)
    t(.05,.121,"Joint minimum     26,095 extra bits",13,TEAL,True)
    t(.52,.121,"Separate refinements     79,820 extra bits",12.8,INK,True)
    t(.05,.059,"Retrospective filters on the original 76 levels. The cost assumes one depth per packet of 1,535 readings. No extra bands.",9.9,GRAY)
    return render()


def price():
    fig,t,block,line,render = page()
    free = load("minimax254.json")["rows"]
    box = load("bounded254.json")["tests"]
    pair = load("product254.json")["proof"]
    t(.05,.929,"COMPASS    /    STUDY 254                                   CONTROLLED FREQUENCY MODEL",10,TEAL,True)
    t(.05,.858,"One product identity saves four bits at prime 61",22,INK,True)
    t(.05,.804,"The observer knows the anchor and the contrast. How precisely must it read the remaining signal to recover the sum?",10.8,GRAY)
    line(.762)
    t(.05,.699,"Minimum extra bits per reading",13,INK,True)
    t(.05,.654,"Each bit halves the 9.5 ppm starting error.",10,GRAY)
    t(.566,.699,"What changes at 61",13,INK,True)
    t(.566,.646,"One interfering line has ratio 60.52.",10.5,GRAY)
    t(.566,.603,"Its amplitude is fixed by two lower lines.",10.5,GRAY)
    block(.563,.477,.385,.090,"#E7F4F1")
    t(.755,.508,r"$L_{60.52}=-L_{3.4}\,L_{17.8}$",17,TEAL,True,"center")
    vals = [(k,free[k]["depth"],int(next(b for b,v in box[k].items() if v["passes"]))) for k in ("53","61")]
    for i,(k,a,b) in enumerate(vals):
        y = .567-i*.221
        t(.05,y,"Prime "+k,11,INK,True)
        cases = [("Free",a,GRAY),("Capped",b,GOLD)]
        if k=="61":
            cases.append(("Capped + identity",26,TEAL))
        for j,(lab,n,col) in enumerate(cases):
            h = y-.055-j*.055
            t(.05,h,lab,9.7,col,True)
            block(.214,h-.004,.262,.026,"#EAF0F2")
            block(.214,h-.004,.262*n/30,.026,col)
            t(.512,h,n,10.5,col,True,"right")
    t(.566,.413,"25 bits",11,RED,True)
    t(.566,.369,"Two allowed inputs give identical readings.",10.2,INK)
    t(.566,.327,"Any answer can err by at least .03151.",10.2,INK)
    t(.566,.261,"26 bits",11,TEAL,True)
    t(.566,.217,"150 readings suffice for error below .01576.",10.2,INK)
    need(pair["lower25"][0]>30000000000000>pair["upper26"][1],"Price changed")
    line(.139)
    t(.05,.086,"The cap limits each competing coefficient to 2 in magnitude. The target and constant gain remain free.",10,GRAY)
    t(.05,.044,"These are limits for a finite cosine model. They do not establish the price of either prime on the Picard archive.",10,GRAY)
    return render()


if __name__=="__main__":
    write = mode()
    save("GUARD254.png",archive(),write)
    save("LIMITS254.png",price(),write)
