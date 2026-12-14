"""Plot the two mirror catalogues and the required one-way alphabet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
import numpy as np
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from peel227 import HERE,mode,save


def data(k):
    return json.loads((HERE/(k+"234.json")).read_bytes())


def anonymous():
    b = data("blind")["old"]
    g = data("grade")["old"]
    med = data("median")["archive"][0]
    fig,put = sheet("ANONYMOUS CALIBRATION     /     234",
                    "The catalogue can tell the readers which way they face",
                    "Two readers measure 2 + i and 2 \u2212 i on the same products in different orders. One reader sees the mirror image.")
    put(.049,.694,"48 products in opposite frames",13.2,INK,True)
    put(.049,.642,"Average each pair of opposite ranks in the sorted differences.",10.2,QUIET)
    a = fig.add_axes([.095,.316,.411,.278])
    a.set_axisbelow(True)
    threshold = med["price"]/1e12
    a.axhspan(-threshold,threshold,color=LINE,alpha=.9,lw=0)
    a.axhline(0,color=QUIET,lw=.75)
    for key,f,col in (("x",1,TEAL),("y",-1,BRICK)):
        v = f*np.sort(b[0][key])/1e12
        m = (v[:24]+v[::-1][:24])/2
        a.plot(np.arange(1,25),m,color=col,marker="o",ms=4,lw=1.9)
        a.plot(24,m[-1],"o",ms=9,color=col,mec=PAPER,mew=1.4)
    a.set(xlim=(.5,26),ylim=(-.45,.45),yticks=[-.4,-.2,0,.2,.4],
          xticks=[1,4,8,12,16,20,24],xticklabels=["Outer","4","8","12","16","20","Median"])
    a.text(23,.38,f'Alice  +{med["alice"]/2e12:.3f}',color=TEAL,size=10,weight="bold",ha="right")
    a.text(23,-.414,f'Bob  \u2212{med["bob"]/2e12:.3f}',color=BRICK,size=10,weight="bold",ha="right")
    a.set_xlabel("Rank pair, from the extremes toward the middle",labelpad=7)
    put(.566,.694,"Add each product\u2019s mirror twin",13.2,INK,True)
    put(.566,.642,"All 48 rank pairs now have a midpoint of zero.",10.4,QUIET)
    put(.566,.543,"96",24,INK,True)
    put(.683,.543,"0",24,BLUE,True)
    put(.811,.543,"2",24,TEAL,True)
    put(.566,.483,"products",10,QUIET)
    put(.683,.483,"isolated ranks",10,QUIET)
    put(.811,.483,"possible frames",10,QUIET)
    put(.566,.39,"The safe readers withhold every ordered sign.",10.5,TEAL,True)
    i,j = g[1]["unsafe_original"]
    put(.566,.328,f"Picking the largest signed value selects twins {i} and {j}.",10.1)
    wrong = g[1]["reversed"]["unsafe"]["wrong"]
    put(.566,.27,f"They agree, then get all {wrong} issued signs wrong.",10.5,BRICK,True)
    put(.049,.136,"ONE BIT",9.8,TEAL,True)
    put(.154,.136,"The sign of Alice\u2019s median corrects all 305 calls on the original 48. Another 79 stay unanswered.",10.45)
    put(.049,.083,"LIMIT",9.8,BLUE,True)
    put(.154,.083,f"The gray band marks \u00b1{threshold:.4f} of joint uncertainty. The median test was added after seeing these data.",10.45)
    return finish(fig)


def alphabet():
    g,m = data("grade"),data("median")
    d = data("bound")["designs"]["high"]
    fig,put = sheet("ONE-WAY COMMUNICATION     /     234",
                    "A one-bit question can take more than one bit",
                    "The answer is same or reversed. Without shared labels, the message may also have to say where the asymmetry lies.")
    put(.049,.695,"Two readings each, per product",13,INK,True)
    put(.049,.642,"Correct in both frames, out of 84 new catalogues",10.5,QUIET)
    put(.312,.574,"Low",10.4,BLUE,True,ha="right")
    put(.454,.574,"High",10.4,TEAL,True,ha="right")
    for j,(key,label) in enumerate((("top","Largest magnitude"),("mean","Mean *"),
                                    ("median","Median *"),("collective","Rank message"))):
        y = .508-.069*j
        put(.049,y,label,10.8,INK,j==3)
        for k,(setting,col) in enumerate((("low",BLUE),("high",TEAL))):
            if key in ("mean","median"):
                v = m["counts"][setting+"_clean"]["fresh"][key]
            else:
                v = sum(row[setting]["clean"]["methods"][key]["both"]
                        for name,row in g["results"].items() if name.isdigit())
            x = .201+.142*k
            a = fig.add_axes([x,y-.010,.084,.02])
            a.barh(0,84,color=LINE,height=1)
            a.barh(0,v,color=col,height=1)
            a.set(xlim=(0,84),ylim=(-.5,.5))
            a.set_axis_off()
            put(x+.111,y,str(v),10.8,col,True,ha="right")
    put(.049,.231,"No errors. The other trials ended in refusal.   * Follow-up",10,QUIET)
    put(.53,.695,"How many messages must be available?",13,INK,True)
    put(.53,.642,"Worst case when the largest rank imbalance is at least .08",10.05,QUIET)
    a = fig.add_axes([.57,.323,.369,.263])
    n = np.arange(1,d["through"]+1)
    count = (n+1)//2+1
    a.set_axisbelow(True)
    a.grid(axis="y",color=LINE,lw=.7)
    a.step(n,count,color=TEAL,lw=2.2,where="post")
    a.plot(48,25,"o",ms=8,color=BRICK,mec=PAPER)
    a.annotate("48 products\n25 messages / 5 bits",(48,25),xytext=(19,20),
               ha="center",color=BRICK,size=10,weight="bold",
               arrowprops=dict(arrowstyle="->",color=BRICK,lw=1.1))
    a.set(xlim=(.3,51),ylim=(0,28),xticks=[1,10,20,30,40,50],yticks=[2,8,16,24])
    a.set_xlabel("Products per catalogue",labelpad=7)
    put(.049,.136,"RETRY",9.8,TEAL,True)
    put(.146,.136,"The one refusal had four nearly mirrored products. Four pairs per reader separated its leading row in a follow-up.",10.15)
    put(.049,.083,"SCOPE",9.8,BRICK,True)
    put(.146,.083,"The minimum holds for deterministic one-way protocols in the free Gaussian product model at 10 ppm.",10.25)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for name,plot in (("UNLABELED234.png",anonymous),("MESSAGE234.png",alphabet)):
        save(name,plot(),write)
