"""View the three-round dynamics-only ledger.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B intrinsic_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
data = json.loads((base/'intrinsic.json').read_text())
assert len(data)==24
for a,b in zip(data[::2],data[1::2],strict=True):
    assert dict(a,seed=47422)==b

html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>One motion, two accounts of memory</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1b25;color:#f8f2e1;font:16px/1.5 system-ui}
main{max-width:968px;margin:auto;padding:clamp(14px,4vw,40px)}
h1,h2{font:normal clamp(32px,5.4vw,52px)/1.08 Georgia;margin:16px 0}
h2{font-size:25px}small,a,b{color:#88dbc9}p{color:#c5d6e1}
article{border-radius:10px;background:#183343;padding:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:14px}
label{display:inline-block;margin:4px 12px 6px 0}
select{padding:6px;border:1px solid #638495;background:#1b3545;color:inherit;font:inherit;border-radius:6px}
strong{color:#ffcd88;font-size:22px;display:block}
.prob{display:grid;grid-template-columns:45px auto 66px;align-items:center;gap:10px;font:15px monospace;margin:10px 0}
i{background:#355465;height:14px}em{display:block;height:14px;background:#8bdfcc}
#copy em{background:#ffcd88}section{border-top:1px solid #435863;margin-top:24px}
#meaning{border-left:3px solid #ffcd88;padding-left:14px}
input{vertical-align:middle;accent-color:#88dbc9;width:min(40vw,260px)}
</style><main><small>DYNAMICS ALONE &nbsp; / &nbsp; 03 OF 03 &nbsp; / &nbsp; STOPPED</small>
<h1>One motion, two accounts of memory</h1>
<p>A single reversible law allows two ways to group its states into roles A and B. Start with A blank. Can you learn B by reading A one tick later?</p>
<label>Space <select id="field"><option>Real 4</option><option selected>Complex 4</option><option>Complex 9</option></select></label>
<label>Tick <select id="time"><option>0 &middot; blank</option><option selected>1 &middot; advance</option><option>2 &middot; return</option></select></label>
<label>Input <select id="input"><option>Coherent sum</option><option>B = 0</option><option>B = 1</option><option id="third">B = 2</option></select></label>
<p id="meaning"></p>
<div class="grid" aria-live="polite"><article id="alone"></article><article id="copy"></article></div>
<p>The bars give the probabilities for A in each description. The response compares all distinct input symbols at the selected tick. Zero means identical A outputs. One means perfectly distinguishable outputs. The source symbol survives in both.</p>
<p id="knockout"></p>
<section><h2>What the law tells us before choosing a state</h2>
<p>Explore the possible squared overlap with the starting state at each elapsed time. One means the same ray, zero means orthogonal rays. The trace score compares the transformation with the identity and needs no starting state.</p>
<label>Law <select id="law"><option>Identity</option><option>Generic</option><option>Clock</option><option selected>Two-step return</option></select></label>
<label>Lag <input id="lag" type="range" min="1" value="1"> <b id="elapsed"></b></label>
<article id="range"></article><p id="sym"></p></section>
<a href="INTRINSIC_RESULT.md">Proof and limits</a> &nbsp; <a href="intrinsic.json">Ledger</a></main>
<script>
const rows=DATA, el=id=>document.getElementById(id);
const pc=x=>Number((100*x).toFixed(2))+'%';
function render(){
 const base=4*el('field').selectedIndex, record=rows[base+3].records, q=record.q,t=el('time').selectedIndex;
 el('third').disabled=el('third').hidden=q===2;
 if(el('input').selectedIndex>q)el('input').selectedIndex=0;
 const symbol=el('input').selectedIndex-1, sum=symbol<0;
 el('meaning').textContent=sum?'Same physical state at every tick. Only the definitions of A and B change. Compare tick 1 with tick 2.':'Same symbolic input, different physical preparations in the two descriptions. Switch B at tick 1 and compare the bars.';
 for(const copy of [false,true]){
  const r=record[copy?'transfer':'isolated'][t];
  const prob=Array.from({length:q},(_,j)=>t!==1?Number(j===0):copy?(sum?1/q:Number(j===symbol)):(j===0?1/(q*q):j===1?1-1/(q*q):0));
  const bars=prob.map((p,j)=>'<div class="prob"><span>A = '+j+'</span><i><em style="width:'+100*p+'%"></em></i><span>'+pc(p)+'</span></div>').join('');
  el(copy?'copy':'alone').innerHTML='<small>'+(copy?'II / CONTROLLED BY B':'I / ISOLATED A')+'</small>'+bars+'<strong>Response '+r.response+'</strong>'+(sum?'Purity of A '+pc(r.coherent_A_purity):'Source B = '+symbol);
 }
 el('knockout').textContent='At tick 1, replacing the coherent sum in description II by an equal mixture removes entanglement and preserves both local states. The record of each input symbol still works.';
 const row=rows[base+el('law').selectedIndex],slider=el('lag');
 slider.max=row.lag.length;slider.value=Math.min(+slider.max,+slider.value);
 el('elapsed').textContent=slider.value;
 const values=row.lag[+slider.value-1];
 el('range').innerHTML='<small>RANGE OVER ALL PURE STATES</small><strong>'+pc(values[0])+' to '+pc(values[2])+'</strong>Trace score '+pc(values[1]);
 el('sym').textContent=row.symmetry.path_power===2?'The real four-cycle swaps an unordered pair of directions. It transports an existing distinction.':'A continuous family of symmetries connects this step to identity. A finite set of intrinsically selected roles cannot be permuted by this motion.';
}
for(const id of ['field','time','input','law','lag'])el(id).oninput=render;
render();
</script></html>
""".replace('DATA',json.dumps(data[::2],separators=(',',':')))
out = base/'intrinsic.html'
if out.exists():
    assert out.read_text()==html
else:
    with out.open('x') as f:
        f.write(html)
print('Dynamics replay matches ledger')
