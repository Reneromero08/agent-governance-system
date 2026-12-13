"""Draw the fixed-size placement comparison and a robust one-prime reversal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from band212 import check, options, require

OUT = Path(__file__).with_name("PLACEMENT212.png")
PAPER,INK,QUIET,LINE = "#FCFBF7","#112E3E","#455F69","#D7DFDE"
TEAL,BRICK = "#006762","#A13C13"
END = (75,84,92,100,108)
PRIMES = ("109","113","127","131","137","139","149","151","157","163")


def render():
    group = check("shift_grade.json")
    stops = check("bracket.json")
    record = stops["rows"][21]
    require(group["valid"] and len(group["rows"])==35 and record["packet"]==21
            and record["choice"]==127 and [21,127,131] in stops["summary"]["expanded"]["losses"],
            "Illustrated comparison changed")
    before = [group["summary"][str(j)]["by_prime"] for j in END]
    values = [record["scores"][p]["maximum"]*1e6 for p in PRIMES]
    require([p for p,x in zip(PRIMES,values,strict=True) if x<10]==["127"],"Changed cutoff")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK})
    fig = plt.figure(figsize=(12.2,8.35),dpi=143,facecolor=PAPER)
    text = fig.text
    text(.047,.933,"How far can eleven prime weights take us?",size=23,weight="bold")
    text(.048,.889,"Compass    /    35 odd Maass states    /    Spectral band 212\u2013214    /    Eleven rounded inputs and modular reflection",
         size=11.2,color=QUIET)

    text(.048,.817,"Move the same 61 pairs of reflection sites",size=15.6,weight="bold")
    text(.048,.783,"Each cell counts how many states recovered that prime\u2019s weight within 0.03.  Darkest cells pass 35 of 35.",
         size=11.2,color=QUIET)
    left,width = .165,.785
    cmap = LinearSegmentedColormap.from_list("passes",["#EFF0EB","#89C8B8",TEAL])
    panel = fig.add_axes([left,.505,width,.22],frameon=False)
    panel.set(xlim=(-.5,9.5),ylim=(4.5,-.5))
    panel.axis("off")
    text(.048,.741,"End offset",color=QUIET)
    for j,p in enumerate(PRIMES):
        x = left+width*(j+.5)/10
        text(x,.741,p,ha="center",weight="bold")
        for i,d in enumerate(END):
            v = before[i][p]["passed"]["standard"]
            panel.add_patch(Rectangle((j-.484,i-.459),.968,.918,facecolor=cmap(v/35),linewidth=0))
            panel.text(j,i,str(v),color=PAPER if v>=25 else INK,va="center",ha="center",size=12.5,
                       weight="bold" if v==35 else "normal")
            if j==0:
                text(.117,.505+.22*(4.5-i)/5,f"{d/100:.2f}",ha="right",va="center",size=11.5)
    text(.047,.432,"One more prime can spoil a gas prediction",size=15.6,weight="bold")
    text(.048,.394,"With the widest placement, packet 21 passed all seven ratios only at 127.  The wave chose that cutoff.",
         size=11.2,color=QUIET)
    axis = fig.add_axes([left,.132,width,.22],facecolor=PAPER)
    axis.set(xlim=(-.5,9.5),ylim=(0,20))
    axis.spines[:].set_visible(False)
    axis.tick_params(axis="both",length=0,pad=7,colors=QUIET)
    axis.set_xticks(range(10),PRIMES)
    axis.set_yticks([0,5,10,15,20])
    axis.set_ylabel("Worst relative error\n(parts per million)",color=QUIET,labelpad=18)
    for y in (0,5,15,20):
        axis.axhline(y,color=LINE,lw=.85,zorder=0)
    axis.bar(range(10),values,width=.64,color=[TEAL if v<10 else "#CCD7D9" for v in values])
    axis.axhline(10,c=BRICK,lw=1.4,ls=(0,(4,2)))
    axis.text(9.49,9.15,"Pass below 10",ha="right",va="top",color=BRICK,size=10.5,weight="bold",bbox=dict(facecolor=PAPER,edgecolor="none",pad=1.5))
    for i,v in enumerate(values):
        key = i in (2,3)
        axis.text(i,v-1.5 if i==2 else v+.38,f"{v:.2f}",ha="center",va="bottom",
                  weight="bold" if key else "normal",color=PAPER if i==2 else INK,size=10.6)
    text(left+width/2,.071,"Last prime included in the normalized Euler product",ha="center",color=QUIET)
    text(.048,.023,"The height offset is measured in log units.  Each final fit also uses a shared search and a 46-pair initialization.",
         size=10.3,color=QUIET)
    image = BytesIO()
    fig.savefig(image,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return image.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    image = render()
    if args.write:
        with OUT.open("xb") as target:
            target.write(image)
    require(image==OUT.read_bytes(),"Figure drift")
