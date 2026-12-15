"""Compare rigorous depth brackets for the centroid and the two individual roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh midplot261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import numpy as np
from map261 import layout,axis,load,INK,TEAL,GOLD,GRAY,PALE,RED
from center261 import quote
from peel227 import save,mode,need


def page():
    fig,t,bar,finish = layout("TWO TASKS ON THE SAME WAVES",
        "The midpoint costs less than locating both roots",
        "Each added depth halves the allowed log error. Each band brackets the least depth that always works for its task.")
    x = np.arange(5,13)
    rows = [quote(F(1,10**int(k))) for k in x]
    check = load("center261.json")["prices"]
    need(all(row in rows for row in check[1:]),"Replayed quotes")
    a = axis(fig,[.096,.265,.50,.438])
    a.set(xticks=x,xticklabels=[r"$10^{-"+str(k)+"}$" for k in x],xlim=(4.9,12.1),
          yticks=range(20,101,10),ylim=(18,103))
    a.set_ylabel("Depth",color=GRAY)
    a.set_xlabel("Required accuracy in the complex plane",color=GRAY)
    a.axvline(6,color=GRAY,lw=.8,ls=":")
    for j,color in (("pair",RED),("centroid",TEAL)):
        lo,hi=np.array([r[j] for r in rows]).T
        a.fill_between(x,lo,hi,color=color,alpha=.14)
        a.plot(x,lo,linestyle="--",lw=1.45,color=color)
        a.plot(x,hi,linewidth=2.1,color=color)
        a.scatter(x,hi,color=color,s=20,zorder=4)
    a.plot([6,6],[45,51],color=INK,lw=3,zorder=5)
    a.scatter([6,6],[45,51],color=INK,s=24,zorder=5)
    t(.094,.749,"Both roots",11,RED,True)
    t(.249,.749,"Midpoint",11,TEAL,True)
    t(.59,.749,"Dashed lower bound    /    solid upper bound",9,GRAY,False,"right")
    t(.652,.749,"At one millionth",14,INK,True)
    t(.652,.682,"45",23,TEAL,True)
    t(.707,.682,"suffices for the midpoint",10,INK)
    t(.652,.615,"51",23,RED,True)
    t(.707,.615,"is necessary for the pair",10,INK)
    bar(.652,.562,.30,.0018,PALE)
    t(.652,.514,"A six-bit gap, at least",13,INK,True)
    t(.652,.457,"The midpoint can tolerate at least 64 times",10,GRAY)
    t(.652,.417,"as much error as resolving the pair.",10,GRAY)
    t(.652,.335,"At one billionth the gap is at least 16 bits.",10,INK,True)
    t(.652,.285,"The exact minimum inside each band",10,GRAY)
    t(.652,.247,"remains open.",10,GRAY)
    t(.06,.112,"Halving the tolerance shifts both bounds by one depth for the midpoint and two for the pair.",12,TEAL,True)
    t(.042,.032,"Analytic bounds for isolated pairs in finite waves. The upper construction uses 10,240 magnitude readings. The lower obstruction allows every time on the same line.",9,GRAY)
    return finish()


if __name__=="__main__":
    save("CENTER261.png",page(),mode())
