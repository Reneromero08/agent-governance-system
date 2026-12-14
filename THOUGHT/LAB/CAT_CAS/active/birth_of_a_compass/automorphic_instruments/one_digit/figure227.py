"""Show the registered peak and the reversals under targeted bias.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
import json
from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from peel227 import HERE, PACKETS, P, mode, save
from digitbase import check


def draw():
    check("verify227.json")
    data,ref,stats = [json.loads((HERE/n).read_bytes())[k] for n,k in
                     (("peel227.json","rows"),("references227.json","rows"),("compare227.json","summary"))]
    fig,put = sheet("REGISTERED TEST     /     SEVEN MAASS FORMS",
          "What the small primes reveal about 127",
          "The Compass estimated 2, 3, 5 and 7 from the same 31,678 magnitudes it used to estimate 127.")
    put(.049,.695,"Clean readings",14,INK,True)
    put(.049,.648,"Error at 127 for each form, on a log scale",10.8,QUIET)
    left = fig.add_axes([.109,.302,.35,.286])
    left.set_yscale("log")
    left.set_ylim(8e-8,.014)
    left.set_xlim(-.25,3.34)
    left.set_xticks([0,1,2,3],["Original","125 only","128 only","All four"])
    left.set_yticks([1e-7,1e-6,1e-5,1e-4,1e-3,1e-2])
    left.tick_params(axis="x",pad=9,labelsize=10)
    left.grid(axis="y",color=LINE,lw=.85)
    j = P.index(127)
    labels = ("raw","only125","only128","full")
    for name in PACKETS:
        y = float(ref[name]["fine"][j])
        v = [abs(float(data[name]["clean"][k][j])-y) for k in labels]
        left.plot(range(4),v,lw=1.25,c=BLUE,alpha=.55,marker="o",ms=4.7)
    peak = [float(stats["clean"]["by_prime"]["127"]["peak"][k]) for k in labels]
    left.plot(range(4),peak,c=TEAL,lw=2.7,marker="o",ms=7,zorder=4)
    left.text(2.95,1.5e-5,"0.00000818",ha="center",color=TEAL,weight="bold",size=9.4)
    left.text(.47,.0046,"0.002864",ha="center",color=TEAL,weight="bold",size=9.4)
    put(.108,.224,"Green tracks the largest error at each step.",10,TEAL,True)
    put(.523,.695,"Bias aimed at 127",14,INK,True)
    put(.523,.648,"How often did subtracting all four help?",10.8,QUIET)
    right = fig.add_axes([.526,.305,.423,.276])
    right.set(xlim=(-3.05,9.4),ylim=(-.7,2.75),xticks=[],yticks=[])
    order = sorted(PACKETS,key=lambda name: ref[name]["index"])
    right.text(-3,2.64,"Form ID",va="center",color=QUIET,fontsize=9.4)
    for k,name in enumerate(order):
        right.text(k+.45,2.64,str(ref[name]["index"]),ha="center",va="center",fontsize=9.4,color=QUIET)
    for i,(label,title) in enumerate((("clean","Clean"),("plus","Bias A"),("minus","Bias B"))):
        v = stats[label]["by_prime"]["127"]
        y = 2-i
        right.text(-3,y,title,va="center",weight="bold",fontsize=11)
        for k,name in enumerate(order):
            z = float(ref[name]["fine"][j])
            a,b = [abs(float(data[name][label][key][j])-z) for key in ("raw","full")]
            right.barh(y,.9,left=k,height=.56,color=TEAL if b<a else BRICK)
        right.text(9.36,y,format(float(v["ratio"]),".3g")+"\u00d7",ha="right",va="center",weight="bold",fontsize=11)
    right.text(9.36,2.64,"Peak gain",ha="right",va="center",color=QUIET,fontsize=9.4)
    put(.524,.224,"Each square is one form.",10,INK)
    put(.733,.224,"Improved",10,TEAL,True)
    put(.833,.224,"Worsened",10,BRICK,True)
    put(.049,.145,"The worst clean error fell about 350\u00d7. At 10 ppm, the gain fell to about 1.25\u00d7.",13,TEAL,True)
    put(.049,.092,"Flipping the bias reversed the outcome in every form. All 38 weights stayed within .03 in all seven forms on the full grid.",10.6)
    put(.049,.046,"Reconstructed waves with assumed spectral parameters. Peak ratios use high-precision tables. The six-place comparison supports over 314\u00d7 clean.",9.7,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    write = mode()
    image = draw()
    save("PEEL227.png",image,write)
    print(len(image))
