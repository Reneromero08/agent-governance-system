"""Bind the two splice examples and render all four preregistered comparisons.

FRAME: readout
OFF-FRAME: blind forecasts of measured CatOS V4 interventions on archived releases
CARRIER: software_orbit
REPRO: bash section.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared experimental coordinates from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses, supplied hypothesis classes, no installed changes
"""
import io
import sys
from collections import Counter
import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from section_map import HOME,data,load,historical,math


def panel(fig,slot,title,value,color,low,high,rows):
    ax = fig.add_axes(slot)
    ax.set_xlim(-6.7,2.95)
    ax.set_ylim(-.68,3.42)
    ax.axvspan(-6.7 if low is None else low,high,color='#e1f2eb')
    for j in [low,high]:
        if j is not None:
            ax.axvline(j,color='#436465',linestyle=(0,(3,3)),lw=1)
    for y,(x,name,c) in enumerate(zip(value[::-1],['Splice','Parent B','Parent A'],[color,INK,INK])):
        ax.scatter(x,y,marker='o' if y else 'D',color=c,s=47,zorder=4)
        ax.text(x+.27,y,f'{x:+.2f}',va='center',fontsize=10,color=c,weight=700)
        ax.text(-6.92,y,name,ha='right',va='center',fontsize=10.4,color=INK)
    ax.set_facecolor('#f9ebe5')
    ax.text(-6.7,4.23,title,color=INK,fontsize=13.6,weight=700)
    ax.text(-6.7,3.65,rows,fontsize=10.2,color=GRAY)
    for x in (low,high):
        if x is not None:
            ax.text(x,2.86,f'{x:+.2f}',ha='center',va='center',color=INK,fontsize=9.5,
                    bbox=dict(boxstyle='round,pad=.14',fc='#ffffff',ec='none'))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


INK,GRAY,BLUE,RED,GREEN = '#102e40','#496070','#105c9f','#b6401e','#00604e'


def render():
    models = load()
    forecasts = data('section_forecasts.json')['cases']
    answers = data('section_answers.json')['cases']
    panels = data('section_summary.json')['panels']
    old = historical()
    counts = Counter()
    for c,t in zip(forecasts,answers,strict=True):
        m = models[c['seed']]
        assert not m.predict((1<<m.n)-1)
        counts['axes'] += len(m.axes)
        for h,g in m.axes:
            assert len(g)<=2
            if len(g)==2:
                counts['opposite' if g[0][1]!=g[1][1] else 'same'] += 1
                lo = max((b for j,s,b in g if s<0),default=-math.inf)
                hi = min((b for j,s,b in g if s>0),default=math.inf)
                assert lo<hi
        for i,y in enumerate(t['labels']):
            p = c['predictions']['candidate'][i]
            b = c['predictions']['unshared'][i]
            counts['only shared'] += int(p==y and b!=y)
            counts['only separate'] += int(p!=y and b==y)
            if i>=256 and y:
                counts['flagged'] += bool(p)
                counts['missed'] += not p
                counts['separate missed'] += not b
    print(dict(counts))
    model,c = models[271102],forecasts[0]
    assert c['seed']==answers[0]['seed']==271102
    def dots(i,d,truth,expected,other):
        actions = c['parents'][i-256]+[c['actions'][i]]
        assert all(old[c['seed']][x]==0 for x in actions[:2])
        assert answers[0]['labels'][i]==truth
        assert c['predictions']['candidate'][i]==expected and c['predictions']['unshared'][i]==other
        h,limits = model.axes[d]
        values = [math.fsum(v if int(x,16)&b else -v for b,v in h) for x in actions]
        print(i,values,limits)
        return values,limits
    a,g = dots(315,2,4,4,0)
    b,k = dots(357,1,128,0,128)
    fig = plt.figure(figsize=(12.4,8.4),dpi=132,facecolor='#ffffff')
    text = fig.text
    text(.055,.946,'COMPASS    /    BLIND INTERVENTIONS                                           GATE 103     /     12 ARCHIVED MODELS',
         weight=700,fontsize=10.2,color=GRAY)
    text(.055,.872,'Sharing directions yielded 360 more exact forecasts',fontsize=23,weight=700,color=INK)
    text(.055,.82,'Every input had to be classified correctly for the intervention to count. Each group contains 1,536 interventions.',
         fontsize=11.6,color=GRAY)
    ax = fig.add_axes([.263,.508,.565,.269])
    names = ['ordinary-new-103','ordinary-splice-103','analytic-new-103','analytic-splice-103']
    for i,(name,label) in enumerate(zip(names,['Ordinary / random','Ordinary / spliced','Analytic / random','Analytic / spliced'])):
        p = panels[name]
        v = p['exact']['candidate']
        u = p['exact'][p['best']]
        assert p['best']=='sparse'
        y = 3-i
        ax.barh(y,1536,height=.5,color='#eef2f4')
        ax.barh(y,u,height=.5,color='#536e80')
        ax.barh(y,v-u,left=u,height=.5,color='#45c29b')
        ax.text(-43,y,label,ha='right',va='center',color=INK,fontsize=11.7,weight=700)
        ax.text(u-24,y,f'{u:,}',ha='right',va='center',color='white',fontsize=10.2,weight=700)
        ax.text(v+20,y,f'{v:,}',va='center',color=GREEN,fontsize=10.6,weight=700)
        ax.text(1596,y,f'+{v-u}',va='center',color=GREEN,fontsize=12,weight=700)
    ax.set_xlim(0,1536)
    ax.set_ylim(-.43,3.43)
    ax.axis('off')
    text(.263,.477,'Separate sparse fits',color='#536e80',weight=700,fontsize=10)
    text(.48,.477,'Additional correct forecasts with shared fits',color=GREEN,weight=700,fontsize=10)
    fig.add_artist(Line2D([.055,.945],[.437,.437],transform=fig.transFigure,color='#cdd9dc',lw=1))
    text(.055,.383,'Two real splices on model 271102',color=INK,fontsize=17.5,weight=700)
    text(.055,.342,'Each parent passed all 32 inputs. The green interval shows the learned pass region on the indicated direction.',
         fontsize=11.2,color=GRAY)
    panel(fig,[.124,.091,.345,.175],'Correctly flagged row 2',a,RED,None,g[0][2],
          'Action 315   /   Direction 2   /   Row 2 upper bound')
    panel(fig,[.593,.091,.345,.175],'Missed a failure on row 7',b,BLUE,k[1][2],k[0][2],
          'Action 357   /   Direction 1   /   Rows 6 and 7')
    text(.055,.036,'These are the first opposing cases in archive order where one model was exactly right and the other predicted no failures.',
         fontsize=9.8,color=GRAY)
    buf = io.BytesIO()
    fig.savefig(buf,format='png')
    return buf.getvalue()


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['record'])
    raw = render()
    dest = HOME/'section_evidence.png'
    if sys.argv[1:]:
        with dest.open('xb') as f:
            f.write(raw)
    assert dest.read_bytes()==raw
