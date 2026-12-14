"""Show the two acquisition bottlenecks and the conflict matrices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import numpy as np
from matplotlib.colors import ListedColormap,to_rgba
from matplotlib.patches import Rectangle

from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from binding239 import alternatives
from graph239 import old,index
from read239 import rivals
from pairs239 import mixed,raw
from read236 import axes,UNIT
from bound235 import load
from peel227 import mode,need,save


def matrices():
    s = load("graph239.json")["results"]["nominal"]["local"]
    data = load("mix239.json")["detail"]["nominal"]
    extra = {(index(a),index(b)) for r in data.values() for a,b in rivals(alternatives(r))}
    first = old("nominal")
    lower = first|{(u,v) for u,v,i in s["low"]["witnesses"]}
    both = lower|{(u,v) for u,v,i in s["high"]["witnesses"]}
    need(both==lower,"Upper block added edges")
    fig,put = sheet("RANK RECORDS     /     239",
        "When the full y record still loses the link",
        "Each square tests two of the 36 possible records. A red diagonal means the very same record fits different answers.")
    for x,edges,title,note in zip((.049,.363,.677),(first,both,both|extra),
          ("Original six levels","Add two separate groups","Allow mixed triples"),
          ("Three symbols suffice.","A larger alphabet cannot help.","Every pattern has a collision."),strict=True):
        m = np.zeros((36,36))
        for u,v in edges:
            m[u,v] = m[v,u] = 2 if u==v else 1
        count = sum(u==v for u,v in edges)
        put(x,.7,title,12.8,INK,True)
        ax = fig.add_axes([x,.308,.207,.35])
        ax.imshow(m,interpolation="nearest",vmin=0,vmax=2,
                  cmap=ListedColormap(["#E9E7E1",TEAL,BRICK]))
        for i in range(6,36,6):
            ax.axvline(i-.5,lw=.6,color=PAPER)
            ax.axhline(i-.5,lw=.6,color=PAPER)
        ax.set_xticks([])
        ax.set_yticks([])
        put(x,.266,f"{len(edges)-count} pairs",11.8,TEAL,True)
        put(x+.10,.266,f"{count} loops",11.8,BRICK,True)
        put(x,.225,note,10.2,QUIET)
    put(.049,.137,"The missing information was on the x side.",12.7,INK,True)
    put(.049,.081,"Across 4,960 triples from 16 new candidate levels, four x messages and six y messages separated every link.",10.6)
    put(.049,.035,"Fixed separate recorders. The 4 by 6 code was fitted after seeing the mixed triples. All blocks reuse lifts.",9.4,QUIET)
    return finish(fig)


def collision():
    t = mixed()[2603]
    m = load("mix239.json")
    diag = load("certificate239.json")["diagnostics"]["nominal"]
    need(diag["overlap"]==diag["failures"]==[2603,2830],"Overlap")
    r = m["detail"]["nominal"]["2603"]
    need(all((0,0) in u for u in alternatives(r).values()),"Shared y record")
    x,y = axes([raw()[i][8:16] for i in t],load("bound235.json")["readers"][1],False)
    fig,put = sheet("PAIR TEST     /     239",
        "Two possible swaps meet in one wave",
        "The pair test flagged exactly 182 of 3,840 mixed triples. A single parity bit repaired 180. Here is one of the two exceptions.")
    put(.049,.697,"Bob's error boxes    /    triple 2603",12.7,INK,True)
    put(.049,.649,"A and B overlap in y. B and C overlap in x.",10.6,QUIET)
    ax = fig.add_axes([.117,.31,.316,.286])
    ax.set_xlim(2.24,2.38)
    ax.set_ylim(-.12,1.27)
    ax.set_xticks([2.25,2.30,2.35])
    ax.set_yticks([0,.5,1])
    ax.set_xlabel("x    /    difference at 2 + i",labelpad=6)
    ax.set_ylabel("y    /    difference at 3 + 2i",labelpad=7)
    ax.grid(color=LINE,lw=.65,zorder=0)
    px,py = [np.array([sum(u) for u in v])/(2*UNIT) for v in (x,y)]
    ax.plot(px,py,ls="--",color=QUIET,lw=1,zorder=2)
    for i,((a,b),(c,d)) in enumerate(zip(x,y,strict=True)):
        color = (TEAL,BRICK,BLUE)[i]
        ax.add_patch(Rectangle((a/UNIT,c/UNIT),(b-a)/UNIT,(d-c)/UNIT,lw=1.4,
                     facecolor=to_rgba(color,.16),ec=color,zorder=3))
        ax.scatter(px[i],py[i],s=23,c=color,zorder=4)
        ax.annotate("ABC"[i],(px[i],py[i]),xytext=(0,12) if i==0 else (36,-3),
                    textcoords="offset points",ha="center",fontsize=11,weight="bold",color=color)
    put(.513,.697,"Four links fit one y record",12.7,INK,True)
    put(.513,.649,"Both mixed lists keep the order of y.",10.6,QUIET)
    labels = ("x to y ranks","Parity","x message")
    xx = (.581,.729,.869)
    for x0,name in zip(xx,labels,strict=True):
        put(x0,.573,name,10.9,QUIET,True,ha="center")
    from binding239 import parity
    from certificate239 import FOUR
    from read239 import P
    for i in sorted(alternatives(r)):
        y0 = .506-.067*i
        s = "   ".join(str(u+1) for u in P[i])
        put(xx[0],y0,s,12.7,INK,True,ha="center")
        put(xx[1],y0,("even","odd")[parity(i)],11.4,(BLUE,BRICK)[parity(i)],True,ha="center")
        put(xx[2],y0,str(FOUR[i]),12.7,TEAL,True,ha="center")
    put(.513,.231,"Each parity occurs twice. Four symbols separate the links.",10.1,QUIET)
    put(.049,.143,"The two exceptions share the same structure.",12.2,INK,True)
    put(.049,.087,"Both troublesome pairs touch the middle packet. The other triple is the conjugate of this one.",10.7)
    put(.049,.039,"Overlapping triples of numerical Picard lifts. Rectangles show the two coordinate readings before the mixed constraints.",9.4,QUIET)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    save("TRANSFER239.png",matrices(),write)
    save("PAIRS239.png",collision(),write)
