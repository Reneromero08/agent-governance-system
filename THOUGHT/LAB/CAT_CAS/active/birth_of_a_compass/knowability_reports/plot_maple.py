"""Maple frozen-score distributions. Every dot is one word combination.

FRAME: readout
OFF-FRAME: retrospective diagnostics only
CARRIER: catalytic_tape
REPRO: python3 -B plot_maple.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate score order from the decision cutoff
BRANCH_STATUS: OPEN
OFF_MOONSHOT: no fitting
"""
from matplotlib.figure import Figure
import numpy as np
from verify_maple import ROOT,verify

scores,limit = verify()
fig = Figure(figsize=(10,5.2),facecolor='white')
ink = '#122e42'
gray = '#456378'
fig.text(.05,.906,"The same cutoff misses more matches in the second bank",
         color=ink,fontsize=16,weight='bold')
fig.text(.05,.845,"Each dot is one decision. A score above the dashed line predicts a match.",
         color=gray,fontsize=11)
ax = fig.add_axes([.22,.18,.63,.56])
ax.set_xlim(-2.55,4)
ax.set_ylim(-.62,4.05)
ax.axvspan(limit*1000,4,color='#eaf5f2')
ax.axvline(limit*1000,color=ink,ls='--',lw=1.4)
ax.text(limit*1000,4.18,'Frozen cutoff  1.671',color=ink,size=10,ha='center')
ax.text(4.18,4.18,'Correct',color=ink,size=10,weight='bold')
ax.axhline(1.7,color='#c2d3db',lw=.85)
for row,(tag,z) in enumerate(zip(['MPNet','Multi-QA'],scores)):
    for j,key in enumerate(['Match','Mismatch']):
        y = 3.35-row*2.45-j*.87
        tone = ['#00746c','#c1512a'][j]
        vals = np.sort(z[:,np.eye(2,dtype=bool)==(j==0)].ravel())*1000
        counts = {}
        levels = []
        for x in vals:
            m = round(x/.062)
            k = counts.get(m,0)
            counts[m] = k+1
            levels.append((k+1)//2*(-1)**k)
        ax.scatter(vals,y+np.array(levels)*(.32/max(1,max(map(abs,levels)))),
                   color=tone,alpha=.74,s=16,edgecolors='none')
        ax.text(-2.74,y,tag+'  /  '+key,ha='right',va='center',color=tone,size=10)
        good = int(((vals>1000*limit)==(j==0)).sum())
        ax.text(4.18,y,f'{good} / 128',fontsize=11,color=ink,va='center')
ax.set_yticks([])
ax.tick_params(axis='x',colors=gray,length=0)
ax.spines[:].set_visible(False)
ax.set_xlabel('Compass score multiplied by 1,000',color=gray,labelpad=7)
fig.text(.05,.035,"MAPLE    /    084      Each of 64 word bundles contributes two matches and two mismatches per bank.",
         color=gray,fontsize=9)
fig.savefig(ROOT/'figures/maple.png',dpi=160)
