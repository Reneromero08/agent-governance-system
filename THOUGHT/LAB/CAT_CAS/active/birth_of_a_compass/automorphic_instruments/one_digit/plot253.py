"""Show how leakage sets a precision ceiling on the same 76 levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from io import BytesIO
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from peel227 import HERE, mode, save, need


def draw():
    def load(stem):
        return json.loads((HERE/(stem+"253.json")).read_bytes())
    base, fix = load("grades"), load("repair")
    before, after = [k["summary"]["trials"]["random"] for k in (base,fix)]
    need(all(before[a]["total"]==after[a]["total"] for a in ("raw","primary","transport")),
         "Different measurements")
    ink,teal,red,gray,pale = "#112F46","#00786C","#BD4529","#435D74","#D8E3E8"
    fig = plt.figure(figsize=(12.8,7.85),dpi=140,facecolor="white")
    def label(x,y,s,size=10,c=ink,bold=False,align="left"):
        fig.text(x,y,str(s),color=c,fontsize=size,weight="bold" if bold else "normal",ha=align)
    def rule(x1,x2,y):
        fig.add_artist(plt.Line2D([x1,x2],[y,y],lw=.9,color=pale))
    label(.053,.933,"COMPASS    /    PRIMON    /    STUDY 253                                      SPLIT PRIME 37    \u00b7    76 PICARD LEVELS",10,teal,True)
    label(.053,.862,"More bits could not fix 25 of the 76 levels",22,ink,True)
    label(.053,.813,"Other frequencies leaked into the estimated sum of the two weights. Changing one filter fixed all 25 clean failures.",11.2,gray)
    rule(.053,.946,.774)
    label(.053,.718,"How far can precision take each filter?",13,ink,True)
    label(.053,.678,"Levels guaranteed within .03 on both weights",10,gray)
    ax = fig.add_axes((.083,.333,.410,.301))
    ax.set(xlim=(-.25,5.32),ylim=(0,84),xticks=range(6),yticks=[0,20,40,60,76])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color=pale,lw=.8)
    ax.tick_params(colors=gray,length=0,labelsize=9.3,pad=7)
    ax.set_xlabel("Extra bits per sample at every level",color=gray,labelpad=9,fontsize=10)
    for data,color,ypos,txt in ((base,red,-5.8,"Original filter"),(fix,teal,-6.5,"Revised filter")):
        seq = [data["summary"]["fixed"][str(i)]["pass"] for i in range(6)]
        ax.plot(range(6),seq,marker="o",ms=7,lw=2.2,color=color,mec="white",zorder=3)
        for x,y in enumerate(seq):
            ax.text(x,y+(3.2 if x or data is fix else 3.5),str(y),fontsize=9.1,ha="center",color=color,weight="bold")
        ax.text(4.06,seq[4]+ypos-3,txt,ha="center",fontsize=10,color=color,weight="bold")
    label(.552,.718,"Same purchases, different results",13,ink,True)
    label(.552,.678,"Guaranteed levels for the frozen random pilot",10,gray)
    cols = (.552,.741,.852,.944)
    def row(y,values,c=ink,bold=False,size=10):
        for j,(x,v) in enumerate(zip(cols,values,strict=True)):
            label(x,y,v,size,c if isinstance(c,str) else c[j],bold,"right" if j else "left")
    row(.602,["Policy","Extra bits","Blind","Replay"],gray,True,9.5)
    rule(.552,.946,.582)
    for t,(key,name) in enumerate((("raw","No reserve"),("primary","Primary"),("transport","Conservative"))):
        figy = .532-t*.064
        if t==2:
            fig.add_artist(Rectangle((.545,figy-.016),.408,.054,transform=fig.transFigure,color="#E5F4EF",zorder=-1))
        row(figy,[name,format(before[key]["total"],","),before[key]["robust"]["pass"],
                  after[key]["robust"]["pass"]],(ink,ink,red,teal),t==2)
    label(.552,.325,"The revised filter needed just 16,885 extra bits",10.7,ink,True)
    label(.552,.285,"in hindsight. Only four levels needed more precision.",10.2,gray)
    rule(.053,.946,.213)
    label(.053,.155,"Level 57 is the deciding case.",12,ink,True)
    t = fix["rows"][57]["cost"]["tiers"]
    label(.053,.106,"At four extra bits, one disturbance gives an error of at least %.5f. At five, every allowed error stays within %.5f."%
          (t[4]["witness"]["lower"]//10000000/1e5, -(-t[5]["upper"]//10000000)/1e5),10.5,gray)
    label(.053,.052,"Numerical Picard model   /   1,535 samples per packet   /   9.5 ppm halved per bit   /   revised filter selected after grading",9.7,gray)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass 253"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    save("PRECISION253.png",draw(),mode())
