"""Replay two indispensable-link descriptions of a single eight-cycle.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B necessity_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
data=json.loads((base/'necessity.json').read_text())
cases=data['study']['2']['filters']['critical']['base']['witnesses']
html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>How long does a copy last?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e1c26;color:#faf2de;font:16px/1.55 system-ui}
main{max-width:970px;margin:auto;padding:clamp(16px,4vw,40px)}
h1,h2{font:normal clamp(33px,5vw,50px)/1.15 Georgia;margin:14px 0}h2{font-size:25px}
p{color:#c7d7e0}a,b,small{color:#85e6d0}
label{display:inline-block;margin:6px 12px 6px 0}
select,button{background:#1d394c;border:1px solid #728ea1;color:inherit;padding:6px 10px;font:inherit;border-radius:6px;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px;margin-top:14px}
article{padding:17px;background:#183344;border-radius:10px}
.line{display:grid;grid-template-columns:1fr repeat(3,16%);gap:6px;align-items:center;text-align:center;margin:6px 0}
.line span:first-child{text-align:left}i{background:#2b4759;line-height:2.2;border-radius:5px;font:22px/2 monospace;color:#afbec9}
.good{background:#255c56;color:#adffdc}
strong{display:block;color:#ffce8a;font-size:20px;margin:12px 0}
svg{max-width:100%;width:100%;height:108px}svg text{fill:#f8efdc;font:16px system-ui}
circle{fill:#2d5364;stroke:#6996a7}path{stroke:#83dfc9;stroke-width:2;fill:none}polygon{fill:#83dfc9}
section{border-top:1px solid #405965;padding-top:10px;margin-top:22px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #385362;text-align:right}td:first-child,th:first-child{text-align:left}
</style><main><small>RECURSIVE DISTINCTIONS &nbsp; / &nbsp; THREE ROUNDS COMPLETE</small>
<h1>How long does a copy last?</h1>
<p>Two readings of one eight-step clock. Each needs all four arrows to keep every role in a feedback loop. An arrow's fraction tells you how often changing just its source changes its destination at the next tick.</p>
<label>Initial A and C <select id="context"><option>0 and 0</option><option selected>0 and 1</option><option>1 and 0</option><option>1 and 1</option></select></label>
<label>Elapsed ticks <select id="time"><option>0</option><option selected>1</option><option>2</option><option>3</option><option>4</option><option>5</option><option>6</option><option>7</option><option>8</option></select></label>
<button id="next">Advance both</button>
<div class="grid" aria-live="polite"><article id="left"></article><article id="right"></article></div>
<p>Compare the two rows inside each panel. Green columns distinguish the original value of B on their own. A full record needs all three columns green. A later return of information does not count as uninterrupted retention.</p>
<p>The clock advances without external choices. A panel compares visits that started with the same A and C. Different readings can select different physical visits. The arrows were inferred after labeling the clock.</p>
<section><h2>Which descriptions survive?</h2>
<label>Family <select id="family"><option>Binary, complete census</option><option>Ternary, restricted family</option></select></label>
<label>Test <select id="test"><option>Recursive</option><option selected>Every link necessary</option></select></label>
<table><thead><tr><th>Condition</th><th>Labelings</th><th>Shapes</th><th>Weights</th></tr></thead><tbody id="body"></tbody></table>
<p id="note"></p><a href="NECESSITY_RESULT.md">Proof and limitations</a> &nbsp; <a href="necessity.json">Ledger</a></section>
</main><script>
const data=DATA, el=id=>document.getElementById(id);
const cases=data['2'].filters.critical.base.witnesses;
function diagram(w){
 let svg='<svg role="img" aria-label="A and C each exchange signals with B" viewBox="0 0 320 108">';
 for(let i=0;i<3;i++){
  const x=28+i*132;
  svg+='<circle cx="'+x+'" cy="54" r="22"/><text x="'+x+'" y="60" text-anchor="middle">'+'ABC'[i]+'</text>';
 }
 for(const [i,j] of [[0,1],[1,0],[1,2],[2,1]]){
  const s=j-i,x=28+i*132+24*s,y=s===1?45:63;
  svg+='<g transform="translate('+x+' '+y+') scale('+s+' 1)"><path d="M0 0 H73"/><polygon points="73,-5 83,0 73,5"/></g>';
  svg+='<text x="'+(x+s*42)+'" y="'+(s===1?35:86)+'" text-anchor="middle">'+w[i][j]+'/4</text>';
 }
 return svg+'</svg>';
}
function render(){
 const k=el('context').selectedIndex, t=el('time').selectedIndex;
 cases.forEach((w,i)=>{
  const begin=[0,1].map(b=>w.slots.indexOf(4*(k>>1)+2*b+(k%2)));
  const values=begin.map(x=>w.slots[(x+t)%8].toString(2).padStart(3,'0'));
  const ok=[0,1,2].map(j=>values[0][j]!==values[1][j]);
  let h='<small>READING '+(i?'II':'I')+'</small>'+diagram(w.weight)+'<div class="line"><span>Start tick</span><b>A</b><b>B</b><b>C</b></div>';
  for(const b of [0,1]) h+='<div class="line"><span>'+begin[b]+' (B = '+b+')</span>'+[0,1,2].map(j=>'<i class="'+(ok[j]?'good':'')+'">'+values[b][j]+'</i>').join('')+'</div>';
  el(i?'right':'left').innerHTML=h+'<strong>'+ok.filter(Boolean).length+'/3 roles can read B</strong>';
 });
 const q=el('family').selectedIndex+2,r=data[q].filters[el('test').selectedIndex?'critical':'recursive'];
 el('body').innerHTML=[['base','Before copy test'],['one','Full at tick 1'],['two','Full at 1 and 2'],['best','Best positive score']].map(([key,name])=>'<tr><td>'+name+'</td><td>'+r[key].labelings+'</td><td>'+r[key].graph+'</td><td>'+r[key].weight+'</td></tr>').join('');
 el('note').textContent=r.maximum===null?'No labeling passed this prerequisite.':('Best one-tick count: '+r.maximum+' of '+3*q*q+' input contexts. Shape ignores link strength. Counts describe encodings, not experimental probabilities.');
}
for(const id of ['time','context','family','test'])el(id).onchange=render;
el('next').onclick=()=>{el('time').selectedIndex=(el('time').selectedIndex+1)%9;render()};
render();
</script></html>
""".replace('DATA',json.dumps(data['study'],separators=(',',':')))
assert len(cases)==2
out=base/'necessity.html'
if out.exists():
    assert out.read_text()==html
else:
    with out.open('x') as f:
        f.write(html)
print('Necessity replay matches ledger')
