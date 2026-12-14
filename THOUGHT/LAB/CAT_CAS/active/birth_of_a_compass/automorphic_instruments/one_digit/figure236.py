"""Compare the disjoint feasibility intervals and the equal-cost controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from fractions import Fraction as Q
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from bound235 import load
from peel227 import mode,save


def chart():
    w = load("witness236.json")["cases"]
    scores = load("confirm236.json")["stats"]
    fig,put = sheet("GAUSSIAN PRIME PAIRS     /     236",
        "Two readings fit separately. Can one state fit both?",
        "For each wrong direction below, the row pairing still works. The two readings require different values of the same prime contrast.")
    put(.049,.696,"Allowed values in the reversed frame",13,INK,True)
    put(.049,.64,"First reading",10.5,BLUE,True)
    put(.178,.64,"Second reading",10.5,TEAL,True)
    put(.346,.64,"Gap between ranges",10.5,BRICK,True)
    ax = fig.add_axes([.162,.306,.328,.292])
    ax.set(xlim=(-15,16),ylim=(-.6,2.58))
    ax.set_xticks([-15,-10,-5,0,5,10,15])
    ax.set_yticks([])
    ax.grid(axis="x",c=LINE,lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Difference at 2 + i, in thousandths",labelpad=6)
    for j,(k,title) in enumerate((("replay","Replay"),("normal","Fresh"),("faint","Faint"))):
        case = w[k][0]
        details = case["proof"][0]
        z = 2-j
        yy = .306+.292*(z+.60)/3.18
        put(.049,yy+.014,title+" "+str(case["index"]),10.5,INK,True)
        put(.049,yy-.018,"Gap %.3f"%(1000*float(Q(details["gap"]))),9.8,BRICK,True)
        spans = [[1000*float(Q(x)) for x in s] for s in details["spans"]]
        left,right = sorted(spans)
        ax.fill_betweenx([z-.28,z+.28],left[1],right[0],color=BRICK,alpha=.19,lw=0)
        for (a,b),h,color in zip(spans,[z+.12,z-.12],[BLUE,TEAL]):
            ax.plot([a,b],[h,h],c=color,lw=5,solid_capstyle="butt")
            ax.scatter([a,b],[h,h],s=24,color=color,zorder=3)
        ax.plot([left[1],right[0]],[z,z],c=BRICK,lw=1.5)
    put(.54,.696,"Correct directions out of 96",13,INK,True)
    put(.54,.64,"Same two readings and same discrete pairing",10.5,QUIET)
    for x,title in zip((.54,.775,.861,.947),("Sample","Separate","Shared","Change")):
        put(x,.567,title,10,QUIET,True,ha="left" if x==.54 else "right")
    for j,(k,t,desc) in enumerate((("replay","clean","Earlier fault"),("normal","clean","Fresh balanced"),
                                    ("faint","clean","Fresh faint"),("normal","pressure","Balanced + noise"),
                                    ("faint","pressure","Faint + noise"))):
        y = .504-j*.062
        v,r = scores[k][t]["counts"][3:]
        put(.54,y,desc,10.6,INK,j==0)
        put(.775,y,str(v),11.6,INK,ha="right")
        put(.861,y,str(r),11.6,TEAL,True,ha="right")
        put(.947,y,"+"+str(r-v) if v!=r else "0",11.2,TEAL if v!=r else QUIET,True,ha="right")
    put(.049,.131,"All issued directions were correct. The shared check added two fresh answers. Under added noise it added none.",11.7,INK,True)
    put(.049,.07,"Modelled Gaussian products  /  10 ppm error allowance  /  9.49 ppm stress shift  /  Earlier case 38 guided the follow-up design.",10.1,QUIET)
    return finish(fig)


if __name__=="__main__":
    save("SUPPORT236.png",chart(),mode())
