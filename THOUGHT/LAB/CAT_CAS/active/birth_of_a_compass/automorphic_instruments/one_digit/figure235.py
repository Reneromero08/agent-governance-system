"""Show balanced projections and the cost of insisting on a decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

import numpy as np
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from bound235 import load
from peel227 import mode,save


def triangle():
    d = load("grade235.json")
    g = d["results"]["clean"]
    h = g["triple"]
    points = np.mean(d["references"][7],axis=2)/1e12
    u,v = points[0,0],points[1,1]
    fig,put = sheet("TWO GAUSSIAN PRIMES     /     235",
                    "Each prime looks symmetric. Their pairing gives a direction.",
                    "Three products and their reflections have the same values on both axes. Which values occur together tells them apart.")
    put(.049,.696,"One of the 96 new triples",13,INK,True)
    put(.049,.639,"Original",10.6,TEAL,True)
    put(.153,.639,"Reflected",10.6,BRICK,True)
    put(.264,.639,"Lines connect the three rows.",9.9,QUIET)
    a = fig.add_axes([.092,.318,.336,.273])
    a.set(xlim=(-u*1.13,u*1.13),ylim=(-v*1.17,v*1.17))
    a.set_xticks([-u,0,u],[f"{-u:.2f}","0",f"+{u:.2f}"])
    a.set_yticks([-v,0,v],[f"{-v:.2f}","0",f"+{v:.2f}"])
    a.set_xlabel("Weight difference at 2 + i",labelpad=7)
    a.set_ylabel("Difference at 3 + 2i",labelpad=7)
    a.grid(color=LINE,lw=1.0)
    a.set_axisbelow(True)
    for mask,col,marker,ls in ((1,TEAL,"o","-"),(-1,BRICK,"D","--")):
        pts = mask*points[[0,1,2,0]]
        a.plot(*pts.T,c=col,lw=1.5,ls=ls,alpha=.86)
        a.scatter(*pts[:3].T,c=col,s=61,marker=marker,zorder=4,edgecolors=PAPER,linewidths=.9)
    put(.511,.696,"What can the readers recover?",13,INK,True)
    put(.511,.639,"Correct in both frames, out of 96 clean catalogues",10.4,QUIET)
    for j,(key,label) in enumerate((("x","First prime only"),("y","Second prime only"),
                                    ("bit1","One extra pair each + 1 bit"),("joint","Joint matching"))):
        y = .568-.066*j
        c = h["counts"][key].get("both",0)
        col = BLUE if j<3 else TEAL
        put(.511,y,label,10.6,INK,j==3)
        ax = fig.add_axes([.764,y-.011,.146,.022])
        ax.barh(0,96,color=LINE,height=1)
        ax.barh(0,c,color=col,height=1)
        ax.set(xlim=(0,96),ylim=(-.5,.5))
        ax.set_axis_off()
        put(.951,y,str(c),11.2,col,True,ha="right")
    put(.511,.288,"Probe the row closest to zero first",11,TEAL,True)
    weak,loud = h["extra"]["weak"],h["extra"]["loud"]
    put(.511,.235,f"{weak} extra pairs across both readers, versus {loud} for the loudest.",10.1)
    put(.049,.136,"FAULT",9.8,BRICK,True)
    put(.146,.136,"Cycling the second prime across Bob\u2019s rows preserves both lists. All 89 issued joint decisions become wrong.",10.15)
    put(.049,.083,"REPLAY",9.8,BLUE,True)
    put(.146,.083,"With a 9.49 ppm log perturbation the joint reader aligns 88 and withholds eight. Every complete mirror set is refused.",10.05)
    return finish(fig)


def protocol():
    g = load("grade235.json")["results"]["clean"]
    r = g["public"]["rates"]
    fig,put = sheet("FEEDBACK AND RANDOMNESS     /     235",
                    "What does a smaller message give up?",
                    "48 products, 24 rank pairs, one direction. Public randomness selects ranks to inspect. If none suffice, the reader can refuse.")
    put(.049,.696,"Chance of a safe answer",13,INK,True)
    put(.049,.637,"24 fresh lists",10.6,TEAL,True)
    put(.212,.637,"Sparse example",10.6,BRICK,True)
    put(.393,.637,"Exact subset counts",10.0,QUIET)
    a = fig.add_axes([.094,.315,.388,.275])
    vals = [1,3,7,15,24]
    u = [100*r[str(d)]["total"]/r[str(d)]["possible"] for d in vals[:-1]]+[100.]
    v = [100*d/24 for d in vals]
    for j,(row,col) in enumerate(((u,TEAL),(v,BRICK))):
        x = np.arange(5)+(2*j-1)*.178
        a.bar(x,row,color=col,width=.345)
        for i,h in enumerate(row):
            s = f"{h:.2f}" if 99<h<100 else str(round(h,1)).removesuffix(".0")
            a.text(x[i],h+3,s,fontsize=8.5,color=col,ha="center",weight="bold")
    a.set(ylim=(0,118),yticks=[0,50,100],yticklabels=["0","50%","100%"],
          xticks=np.arange(5),xticklabels=["1","2","3","4","5"])
    a.set_axisbelow(True)
    a.grid(axis="y",color=LINE,lw=.8)
    a.set_xlabel("Maximum bits in one message",labelpad=7)
    put(.555,.696,"If refusal is forbidden",13,INK,True)
    put(.555,.634,"Free products with rank imbalance at least .08",10.1,QUIET)
    put(.555,.54,"5 bits",20,TEAL,True)
    put(.758,.54,"4.72 bits",20,BLUE,True)
    put(.555,.474,"Worst case",10.3)
    put(.758,.474,"Mean with shared coins",10.3)
    put(.555,.393,"Feedback still needs 25 possible transcripts.",10.5,INK,True)
    put(.555,.333,"A public random shift lets each message use",10.25)
    put(.555,.285,"a shorter codeword seven times in 25.",10.25)
    put(.049,.136,"CONTRAST",9.6,TEAL,True)
    put(.159,.136,"The sparse list has one informative rank. Every fresh list has at least 18, so any seven ranks include one.",10.2)
    put(.049,.083,"SCOPE",9.6,BRICK,True)
    put(.159,.083,"Free Gaussian weights, 10 ppm individual error. Sparse coverage is sharp for this sampling rule only.",10.2)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for name,plot in (("JOINT235.png",triangle),("FEEDBACK235.png",protocol)):
        save(name,plot(),write)
