"""Render the observed sign reversal in two of the eight coordinates.

FRAME: readout
OFF-FRAME: retrospective numerical audit of archived CatOS precision interventions
CARRIER: software_orbit
REPRO: bash phase_slabs.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a discovered probe gives a coordinate of a shared decision region
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model access for an external audit, no new controller or installed changes
"""
from io import BytesIO
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from phase_certificate import HOME,axis,load,project


def render():
    c,d = next((c,d) for c,d in load() if c['seed']==279102)
    z = c['issued']
    masks = [z['outcomes'][m]['paid'][i] for m,i in
             [('learn',42),('learn',52),('cold',62),('shuffle',62)]]
    assert [z['responses'][m] for m in masks]==[1<<19,0,0,1<<26]
    axes = [axis(d['visible'][j]) for j in (4,6)]
    points = [[project(a,int(m,16))*1e6/a[0] for a in axes] for m in masks]
    lx = max(v for _,v,_ in axes[0][2])*1e6/axes[0][0]
    uy = min(v for _,_,v in axes[1][2])*1e6/axes[1][0]
    paper,ink,grey = '#fbfaf6','#132e3d','#496170'
    teal,red = '#006a59','#ab3717'
    fig = plt.figure(figsize=(12.2,7.2),facecolor=paper,dpi=132)
    t = fig.text
    line = lambda x0,x1,y:fig.add_artist(Line2D([x0,x1],[y,y],lw=.8,color='#c7ceca',transform=fig.transFigure))
    t(.055,.931,'COMPASS    /    MODEL 279102                                      CATOS    \u2022    V4     /     31 INPUTS',fontsize=10,color=grey,weight=700)
    t(.055,.841,'The same weight fixes one patch and breaks another',fontsize=23.5,weight=700,color=ink)
    ax = fig.add_axes([.107,.196,.464,.564])
    ax.set_xlim(-7.46,-4.05)
    ax.set_ylim(-8.35,4.4)
    ax.set_facecolor('#f7eae2')
    ax.fill_between([lx,-4.05],[-8.35]*2,[uy]*2,color='#dcefe9')
    ax.axvline(lx,dashes=(4,3),color=grey,lw=1.1)
    ax.axhline(uy,dashes=(4,3),color=grey,lw=1.1)
    for s in ax.spines.values():
        s.set_edgecolor('#aab8b6')
    ax.set_xticks([-7,-6.5,-6,-5.5,-5,-4.5])
    ax.set_yticks([-8,-6,-4,-2,0,2,4])
    ax.tick_params(length=0,pad=7,colors=grey,labelsize=10)
    ax.set_xlabel('Job 4 displacement  (millionths of a tick)',color=grey,labelpad=10,fontsize=11)
    ax.set_ylabel('Job 6 displacement  (millionths of a tick)',color=grey,labelpad=11,fontsize=11)
    ax.text(-7.34,2.58,'Row 26 fails',color=red,fontsize=10.5)
    ax.text(-7.34,-1.25,'Row 19 fails',color=red,fontsize=10.5)
    ax.text(-4.20,-7.62,'Both rows pass',ha='right',color=teal,fontsize=10.5)
    for p,q in [points[:2],points[2:]]:
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=14,linewidth=2,
                                     color=ink,shrinkA=5,shrinkB=6))
    for (x,y),label,col,dx,dy,align in zip(points,['A','A\u2032','B','B\u2032'],[red,teal,teal,red],
                  [-.10,.11,-.10,.11],[-.17,-.22,-.20,-.20],['right','left','right','left'],strict=True):
        ax.scatter(x,y,marker='o' if col==teal else 'X',s=110,zorder=4,facecolor=col,edgecolor=paper,linewidth=1)
        ax.text(x+dx,y+dy,label,weight=700,color=ink,fontsize=13,ha=align)
    t(.622,.737,'One correction, two starting points',color=ink,fontsize=14.3,weight=700)
    t(.622,.677,'Both arrows restore weight [4, 1] in the',color=grey,fontsize=11.6)
    t(.622,.640,'last linear layer by the same 2.47 \xd7 10\u207b\u2079.',color=grey,fontsize=11.6)
    for label,y,counts,desc,col in [('A  \u2192  A\u2032',.524,'184  \u2192  185','Row 19 repaired. All 31 pass.',teal),
                                    ('B  \u2192  B\u2032',.351,'168  \u2192  169','Row 26 breaks. 30 of 31 pass.',red)]:
        line(.622,.96,y+.066)
        t(.622,y,label,weight=700,fontsize=13,color=ink)
        t(.715,y,counts+'  entries restored',fontsize=11.2,color=grey)
        t(.622,y-.061,desc,fontsize=12.6,color=col,weight=700)
    line(.622,.96,.235)
    t(.622,.181,'The six other coordinates stay inside',color=grey,fontsize=11.6)
    t(.622,.143,'their allowed intervals in all four cases.',color=grey,fontsize=11.6)
    line(.055,.96,.083)
    t(.055,.038,'Two-dimensional detail of the eight-axis projection. Outcomes verified by replaying the four stored patches on the native model.',fontsize=10,color=grey)
    f = BytesIO()
    fig.savefig(f,format='png')
    return f.getvalue()


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['record'])
    data = render()
    p = HOME/'phase_reversal.png'
    if sys.argv[1:]:
        with p.open('xb') as f:
            f.write(data)
    assert p.read_bytes()==data
