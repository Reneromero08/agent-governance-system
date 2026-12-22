"""Post-run accounting of first representatives, repeated states and fork overhead.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_rivals.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating signed countermodels from ambiguous experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from collections import Counter
C=Counter(); B=Counter();T=Counter(); E=Counter(); W=Counter()
example=None
for f in ('rivals_'+x+'.jsonl' for x in ('full13','mesh12','tree11','training')):
 for k,line in enumerate(open(f)):
  ep=json.loads(line)
  if 'cert' not in ep:
   for a,r in ep['rows'].items():
    if a=='live': T.update(r['bill']);T.update({x:r[x] for x in ['planned','hypotheses']})
   continue
  log=ep['rows']['live']['log']
  for a,row in ep['rows'].items():
   W[a]+=row['answers'].count('+')
   if a=='live':C.update(row['bill']);C.update({x:row[x] for x in ['planned','hypotheses']})
  c=ep['cert']
  for i,trials in c['forks'].items():
   for mode,r in trials.items():
    B.update(r['bill']);B.update({x:r[x] for x in ['planned','hypotheses']})
    B[mode]+=1
   B['repurchased']+=any(r['state']==log[int(i)]['state'] for r in trials['operand']['log'][int(i)+1:])
  for i,r in enumerate(log[1:],1):
   p=r['proposal'];n=len({s['state'] for s in log[:i]})
   new=p['destination']==n
   hit=p['destination']==r['state']
   E['purchases']+=1;E['max length']=max(E['max length'],len(r['word']))
   E['long']+=bool(p['odd']);E['new proposals']+=new;E['new true']+=r['state']==n
   E['new structural hit']+=hit and new;E['new column hit']+=bool(r['matched']) and new
   E['structural hit']+=hit; E['column hit']+=bool(r['matched'])
   E['settled']+=r['settled'];E['settled new']+=r['settled'] and new
   assert r['parent']==next(j for j,s in enumerate(log[:i]) if s['state']==log[r['parent']]['state'])
   E['settled parent used']+=bool(log[r['parent']].get('settled'))
   if r['settled'] and not example:example=(f,k,i,r)
print(W,C,T,B,E,example,sep='\n')
assert E['settled new']==E['settled parent used']==0
for new in (0xf0,0x0f,0xc3,0x3c):
 assert len({tuple((m>>j)&1 for m in (0xaa,0xcc,new)) for j in range(8)})==8
