"""Compare the signed error at 127 to the predicted seventh harmonic of the recovered weight at two.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_harmonic224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use recovered weights to predict cross-talk
BRANCH_STATUS: OPEN
OFF_MOONSHOT: retrospective diagonal and alternative harmonic control
OFF-FRAME: plots predictions and errors on finite product simulations
"""
from io import BytesIO

from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER,np
from digitbase import HERE,options,require,check

OUT = HERE/"HARMONIC224.png"


def draw():
    data = check("harmonic224.json")
    r = data["rows"]["clean"]
    require(len(r)==34 and all(k["improve"]==34 for k in data["summary"].values()),"Changed observations")
    fig,put = sheet("RETROSPECTIVE TEST     /     SIMULATED GAS",
                    "A better estimate of 127 from the same readings",
                    "The seventh harmonic of prime 2 is at log 128. It lies close enough to log 127 to affect the estimate.")
    a = fig.add_axes([.119,.306,.319,.307])
    b = fig.add_axes([.592,.306,.342,.307])
    put(.05,.691,"Does 2 predict the error at 127?",13,INK,True)
    put(.53,.691,"Worst error at 127 across 34 products",13,INK,True)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.tick_params(pad=6)
    a.grid(color=LINE,lw=.85)
    a.plot([-3.35,3.35],[-3.35,3.35],c=BRICK,ls="--",lw=1.2)
    a.scatter([1000*h["from128"] for h in r],[1000*h["raw"] for h in r],
              s=38,alpha=.85,c=TEAL,edgecolors=PAPER,linewidths=.6,zorder=4)
    a.set(xlim=(-3.35,3.35),ylim=(-3.35,3.35),xticks=[-3,-2,-1,0,1,2,3],yticks=[-3,0,3],
          xlabel="Predicted error  (\u00d7 1,000)",ylabel="Measured error  (\u00d7 1,000)")
    a.text(-3,2.51,"Exact agreement",color=BRICK,fontsize=10)
    a.xaxis.labelpad=8
    a.yaxis.labelpad=8
    a.axvline(0,lw=.8,c=QUIET,alpha=.5)
    b.set(xlim=(0,.0037),ylim=(-.3,2.93),xticks=[],yticks=[])
    for i,(k,label,col) in enumerate([("raw","Original estimate",INK),("alternative","Subtract the 125 term from prime 5",BLUE),
                                     ("corrected","Subtract the 128 term from prime 2",TEAL)]):
        x = data["summary"]["clean"]["worst"][k]
        y = 2.21-i*1.08
        b.text(0,y+.38,label,fontsize=10.8,weight="bold",color=col,va="center")
        b.barh(y,x,height=.27,color=col)
        b.text(x+.000085,y,f"{x:.6f}",va="center",fontsize=10.3,color=col,weight="bold")
    put(.049,.145,"The correction reduced the largest clean error by a factor of 80.6. All 34 estimates improved.",13,TEAL,True)
    put(.049,.093,"The observer estimates the weight at 2 from the same grid, computes its seventh harmonic and removes its contribution at 127.",10.6)
    put(.049,.047,"Selected after seeing the clean peak. Each dot is a finite product using Lab coefficients. Independent wave validation remains open.",10.2,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    image = draw()
    if args.write:
        with OUT.open("xb") as f:
            f.write(image)
    require(image==OUT.read_bytes(),"Figure drift")
    print(OUT.name,len(image))
