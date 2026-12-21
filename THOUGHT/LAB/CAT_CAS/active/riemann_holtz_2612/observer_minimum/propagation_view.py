"""Replay the handedness ambiguity and build an offline instrument.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B propagation_view.py
"""
import json
import math
from pathlib import Path
from itertools import combinations
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'propagation.html'
HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Same distances, different destinations</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1723;color:#ebf4fa;font:16px/1.5 system-ui}
main{max-width:960px;margin:auto;padding:clamp(15px,4vw,42px)}h1{font:500 clamp(32px,6vw,54px)/1.1 Georgia,serif;margin:12px 0}
small{color:#85decb;letter-spacing:.12em;font:600 12px monospace;text-transform:uppercase}
p{color:#bcd0df}a,b{color:#8be0ca}strong{color:#ffd188}nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:12px 0}
select,button{color:inherit;background:#193248;border:1px solid #52738c;border-radius:7px;max-width:100%;font:inherit;padding:8px;cursor:pointer}
input{flex:1;min-width:140px;accent-color:#84decb}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:16px 0}article{background:#132738;padding:clamp(8px,2vw,18px);border-radius:10px}
h2{font-size:16px;margin:2px 0 8px}.win{color:#ffe0a1;font-size:18px;min-height:34px}
.row{display:grid;grid-template-columns:20px 1fr 58px;gap:5px;align-items:center;margin:14px 0}
.row i{height:12px;border-radius:2px;background:linear-gradient(90deg,#223f53 49.5%,#95aabc 49.5% 50.5%,#223f53 50.5%);position:relative}
.row span{height:100%;display:block;position:absolute}.row code{text-align:right;color:#dce8f0}
#map{font:14px/1.8 monospace;color:#c3d6e8;overflow-wrap:anywhere}#note{border-left:3px solid #e7ba73;padding-left:12px;min-height:48px}
@media(max-width:580px){.grid{grid-template-columns:1fr}.win{min-height:0}.row{margin:8px 0}}
</style>
<main><small>Quantum geometry &nbsp; / &nbsp; Signal test</small>
<h1>Same distances, different destinations</h1>
<p>Mode <b>B</b> sends a bit by shifting its phase. The two states agree on every pair measurement. Their three-mode correlations have opposite signs. Switch the interaction to see when that difference matters.</p>
<nav><label for="sample">Input</label><select id="sample"></select><label for="law">Interaction</label><select id="law"><option value="marked">A couples more strongly</option><option value="uniform">All equal</option></select></nav>
<div id="map"></div>
<nav><label for="t">Time</label><input id="t" type="range" min="0" max="600" value="300"><output id="tick"></output></nav>
<nav><button data-t="0">Start</button><button data-t="100">&#960;/6</button><button data-t="300">&#960;/2</button><button data-t="600">&#960;</button></nav>
<div class="grid"><article><h2>Original state</h2><div id="one"></div></article><article><h2>Conjugate state</h2><div id="two"></div></article></div>
<p id="note" aria-live="polite"></p>
<p>Bars show signed response on a fixed scale from &minus;1 to +1. <strong>Left</strong> means the receiver should invert the sign. <b>Right</b> means keep it. The longest bar gives the best single-read success probability. The sender is excluded.</p>
<p>Buttons use the four simulated times. The slider evaluates the analytic law between them. All modes interact directly. Letters are labels, with no spatial ordering.</p>
<a href="PROPAGATION.md">Proof, controls and counts</a> &middot; <a href="propagation.json">Results</a>
</main><script>
const samples=PAYLOAD,el=s=>document.getElementById(s),letter=j=>String.fromCharCode(65+j);
el('sample').innerHTML=samples.map((v,i)=>'<option value="'+i+'">'+v.name+'</option>').join('');
function render(){
 const {corr,chi}=samples[+el('sample').value],t=Math.PI*el('t').value/600, marked=el('law').value==='marked';
 el('tick').textContent=(t/Math.PI).toFixed(3)+'\u03c0';
 el('map').textContent='Both distance maps from B   '+corr.map((c,j)=>j===1?'':letter(j)+' '+Math.sqrt(2-2*c).toFixed(3)).filter(Boolean).join('  /  ');
 function panel(id,s){
   const rows=corr.map((c,j)=>[j,!marked?c*Math.sin(t):j===0?c*Math.sin(2*t):
      (Math.sin(2*t)+2*Math.sin(t/2))*c/3-2*(Math.cos(2*t)-Math.cos(t/2))*s*chi[j]/3]).filter(r=>r[0]!==1);
   const best=Math.max(...rows.map(r=>Math.abs(r[1])));
   const wins=rows.filter(r=>Math.abs(Math.abs(r[1])-best)<1e-9);
   const word=best<1e-9?'No signal':wins.length>1?'Tie':letter(wins[0][0])+' wins';
   el(id).innerHTML='<div class="win">'+word+' &middot; '+(50*(1+best)).toFixed(1)+'%</div>'+rows.map(([j,d])=>{
     const v=Math.abs(d)<1e-9?0:d;
     return '<div class="row">'+letter(j)+'<i><span style="left:'+50*(1+Math.min(0,v))+'%;width:'+50*Math.abs(v)+'%;background:'+(v<0?'#ffd188':'#85decb')+'"></span></i><code>'+v.toFixed(3)+'</code></div>';
   }).join('');
   return word;
 }
 const a=panel('one',1),b=panel('two',-1);
 el('note').textContent=!marked?'Every response agrees. The law treats all modes alike.':a!==b?'The strongest destinations differ. No prediction using pair data alone can choose correctly in both states.':'The strongest destinations currently agree or tie. Move the time slider to inspect the full response.';
}
for(const id of ['sample','law','t'])el(id).oninput=render;
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{el('t').value=b.dataset.t;render()});
render();
</script></html>
"""


def document():
    data=json.loads((HERE/'propagation.json').read_text())['sizes']
    samples=[]
    for n in [4,6,8,10]:
        cases=data[str(n)]['cases']
        if n==4:
            # Additional analytic identity for pure four-mode singlets.
            for p in cases:
                for i,row in enumerate(p['C']):
                    square=(1-sum(v*v for j,v in enumerate(row) if i!=j))/2
                    assert all(abs(square-v*v)<1e-9 for v in p['chi'])
        for p in ([cases[-1]] if n==4 else [])+[cases[128]]:
            c=p['C'][1]
            triple=dict(zip(combinations(range(n),3),p['chi']))
            chi=[0,0]+[triple[0,1,j] for j in range(2,n)]
            for ind,t in enumerate([0,math.pi/6,math.pi/2,math.pi]):
                for j in [0,*range(2,n)]:
                    obs=p['measured_example']
                    assert abs(c[j]*math.sin(t)-obs[0][ind][j])<1e-9
                    for method,sign in [(3,1),(4,-1)]:
                        x=math.sin(2*t)*c[j] if j==0 else (
                          (math.sin(2*t)+2*math.sin(t/2))*c[j]-
                          2*(math.cos(2*t)-math.cos(t/2))*sign*chi[j])/3
                        assert abs(x-obs[method][ind][j])<1e-9
            name='Regular tetrahedron' if p['seed']=='tetrahedron' else f"{n} modes / seed {p['seed']}"
            samples.append(dict(name=name,corr=c,chi=chi))
    return HTML.replace('PAYLOAD',json.dumps(samples))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    if sys.argv[1:]:
        with OUT.open('x') as f:
            f.write(document())
    assert OUT.read_text()==document()
