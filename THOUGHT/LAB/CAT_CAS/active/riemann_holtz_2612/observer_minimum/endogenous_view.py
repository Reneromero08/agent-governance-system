"""Replay paired visits of the single-orbit experiment.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B endogenous_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
data = json.loads((base/'endogenous.json').read_text())
page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Did C get a copy?</title>
<style>
*{box-sizing:border-box}body{background:#0b1c27;color:#f7efdf;margin:0;font:16px/1.55 system-ui}
main{max-width:960px;margin:auto;padding:clamp(14px,4vw,40px)}
h1,h2{font:normal clamp(36px,6vw,54px)/1.06 Georgia;margin:14px 0}h2{font-size:26px}
p{color:#c3d5e2}a,small,b{color:#8be2ce}button,select{background:#203c4a;color:#fff;border:1px solid #668998;padding:6px 10px;border-radius:6px;cursor:pointer;font:inherit}
label{display:inline-block;margin:4px 12px 4px 0}
section{border-top:1px solid #425969;margin-top:22px;padding-top:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}
article{background:#173342;padding:16px;border-radius:10px}
table{width:100%;text-align:center;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:7px;border-bottom:1px solid #365460}td:first-child,th:first-child{text-align:left}
th{font-weight:500;color:#a9c0ce}td:last-child{color:#ffcd89;font-weight:bold}
#strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(37px,1fr));gap:4px;margin:14px 0}
#strip button{padding:5px 0;font-size:14px;border-color:#304c59}
#strip .compare{border-color:#8be2ce;color:#8be2ce}
#strip .next{background:#624725;color:#ffe5b3;border-color:#ffcd89}
#strip .now{background:#eee7d6;color:#132733}
#status{font-variant-numeric:tabular-nums;background:#16303d;padding:10px}
strong{color:#ffc580}button:focus-visible{outline:3px solid white}
</style><main>
<small>ENDOGENOUS ALTERNATIVES &nbsp; / &nbsp; 03 OF 03 &nbsp; / &nbsp; STOPPED</small>
<h1>Did C get a copy?</h1>
<p>These are two readings of the same uninterrupted clock. B is a candidate source, A a record and C a possible second record. The clock visits every comparison on its own. The controls below only select which moments to inspect.</p>
<label>System <select id="model"><option>Real 16</option><option selected>Complex 16</option><option>Complex 45</option></select></label>
<label>Compare <select id="mode"><option>Capture and reset</option><option>Same B, varying A</option></select></label>
<label id="hold">Hold B at <select id="b"><option>0</option><option>1</option><option id="third">2</option></select></label>
<p id="instruction"></p><div class="grid" aria-live="polite"><article id="one"></article><article id="two"></article></div>
<p id="explain"></p>
<section><h2>Follow the actual clock</h2>
<p>Green outlines mark the compared visits. Gold marks the following ticks. The selected tick is white. The last tick advances back to zero.</p>
<div id="strip"></div>
<button id="advance">Next tick &rarr;</button><p id="status" aria-live="polite"></p></section>
<section><h2>How many assignments work?</h2>
<p id="tally"></p>
<p>The two tables have the same A and B labels at every instant. Only the meaning of C changes, by a permutation that depends on A. The clock contains these comparisons, but the data alone do not establish who owns C or that one state could have branched into different futures.</p>
<a href="ENDOGENOUS_RESULT.md">Derivation and limits</a> &nbsp; <a href="endogenous.json">Ledger</a></section>
</main><script>
const data=DATA,el=id=>document.getElementById(id);
let now=0;
function draw(){
 const q=el('model').selectedIndex===2?3:2,f=data[q],n=f.examples[1].table.length;
 const hold=el('mode').selectedIndex===1;
 el('hold').hidden=!hold;el('hold').style.display=hold?'inline-block':'none';
 el('third').disabled=el('third').hidden=q===2;
 if(el('b').selectedIndex>=q)el('b').selectedIndex=0;
 const b=el('b').selectedIndex;
 const visits=hold?f.comparison_ticks.map(line=>line[b]):f.starts.map(t=>t+1);
 el('instruction').textContent=hold?'Each input row has the same B and C = 1. Varying A across visits changes the next B in both readings. Compare the last column.':'One tick before each listed visit A and C were blank. Now A has copied B. One tick later B returns to zero. Compare what C remembers.';
 for(const key of [1,q]){
  const cells=f.examples[key].table;
  let text='<small>'+(key===1?'I / A ALONE RETAINS THE SYMBOL':'II / A AND C EACH RETAIN IT')+'</small><table><thead><tr><th>Ticks</th><th>B A C</th><th>Next B A</th><th>Next C</th></tr></thead><tbody>';
  for(const t of visits){
   const after=cells[t+1];
   text+='<tr><td>'+t+' &rarr; '+(t+1)+'</td><td>'+cells[t].join(' ')+'</td><td>'+after.slice(0,2).join(' ')+'</td><td>'+after[2]+'</td></tr>';
  }
  el(key===1?'one':'two').innerHTML=text+'</tbody></table>';
 }
 el('explain').textContent='Reading I always gives the same next C. In reading II the next C uniquely identifies A. Both use exactly the same physical visits.';
 now%=n;
 el('strip').innerHTML=Array.from({length:n},(_,i)=>'<button data-slot="'+i+'" class="'+(i===now?'now':visits.includes(i)?'compare':visits.includes(i-1)?'next':'')+'">'+i+'</button>').join('');
 el('status').textContent='Tick '+now+' (B A C)     /     I = '+f.examples[1].table[now].join(' ')+'     /     II = '+f.examples[q].table[now].join(' ');
 el('tally').textContent=Object.entries(f.counts).map(([k,v])=>v+' rules give '+k+' distinct next C '+(k==='1'?'value':'values')).join('. ')+'. Counts refer to the tested family, not probabilities.';
}
el('strip').onclick=e=>{if(e.target.dataset.slot!==undefined){now=+e.target.dataset.slot;draw()}};
el('advance').onclick=()=>{now++;draw()};
for(const id of ['model','mode','b'])el(id).onchange=draw;
draw();
</script></html>
""".replace('DATA',json.dumps(data['families'],separators=(',',':')))
out = base/'endogenous.html'
if out.exists():
    assert out.read_text()==page
else:
    with out.open('x') as f:
        f.write(page)
print('Replay matches the recorded visits')
