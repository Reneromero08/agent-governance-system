"""Paired differences from the sealed comparison. No fitting or native calls.

FRAME: readout
OFF-FRAME: prediction on real archived precision interventions, no installed changes
CARRIER: software_orbit
REPRO: bash register.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed experimental software models and inputs
Recreate the chart with /usr/bin/python3 -B register_chart.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

root = Path(__file__).resolve().parent
panels = json.loads((root/'register_summary.json').read_text())['panels']
keys = [a+'-'+b+'-104' for a in ['ordinary','analytic'] for b in ['new','splice']]
names = ['Ordinary / random','Ordinary / splice','Analytic / random','Analytic / splice']
methods = ['old','private']
counts = [[panels[k]['exact'][m] for m in ('candidate',*methods)] for k in keys]
net = np.array([[c-a,c-b] for c,a,b in counts])
parts = np.array([[r['methods']['candidate']['exact']-r['methods']['old']['exact']
                   for r in panels[k]['details']] for k in keys])
assert np.array_equal(parts.sum(axis=1),net[:,0])
ink,muted,rule = '#152e42','#4e6374','#d2dee2'
light = '#f5f7f7'
fig = plt.figure(figsize=(12.2,6.2),facecolor=light)
def text(x,y,s,size=12,color=ink,bold=False,ha='left'):
    fig.text(x,y,s,fontsize=size,color=color,fontweight='bold' if bold else 'normal',
             ha=ha,va='center',family='DejaVu Sans')
text(.045,.923,'Do learned expressions improve prediction?',22,bold=True)
text(.045,.857,'Compass   /   Gate 104        6,144 new CatOS interventions        Every input must be right to earn one point',12,muted)
text(.045,.734,'Exact forecasts out of 1,536',14,bold=True)
text(.59,.734,'Gain over Gate 103 by model',14,bold=True)
for x,h in zip([.282,.385,.488],['Learned','Gate 103','Private']):
    text(x,.655,h,11,muted,True,'center')
for i,row in enumerate(counts):
    y = .579-i*.099
    text(.045,y,names[i],11)
    for x,n in zip([.282,.385,.488],row):
        text(x,y,format(n,','),13,ink,n==max(row),'center')
    for a,b in [(.045,.531)]:
        fig.add_artist(plt.Line2D([a,b],[y-.05]*2,color=rule,lw=1,transform=fig.transFigure))
text(.045,.182,'Total',12,ink,True)
for x,n in zip([.282,.385,.488],np.sum(counts,axis=0)):
    text(x,.182,format(n,','),14,ink,True,'center')
ax = fig.add_axes([.59,.2325,.36,.396])
v = max(1,abs(parts).max())
cmap = LinearSegmentedColormap.from_list('delta',['#97391f','#f0d1b9','#ffffff','#b9e4da','#00675e'])
ax.imshow(parts,aspect='auto',cmap=cmap,norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v))
for i,row in enumerate(parts):
    for j,val in enumerate(row):
        ax.text(j,i,format(val,'+d') if val else '0',ha='center',va='center',weight='bold',
                color=ink if abs(val)<.77*v else 'white',size=11)
        if i==0:
            text(.62+.06*j,.655,str(j+1),11,muted,True,'center')
for i in range(3):
    ax.axhline(i+.5,color=light,lw=4 if i==1 else 2)
for j in range(5):
    ax.axvline(j+.5,color=light,lw=2)
ax.set_axis_off()
text(.59,.181,'Each cell compares the same 256 actions.',11,muted)
text(.045,.075,'Private uses separate calculations. Model numbers restart in each family. The gate requires a gain of 31 over the best rival in every row.',10,muted)
fig.savefig(root/'register_chart.png',dpi=145,facecolor=light)
