"""Interactive replay of conditional repair rules.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B survival_view.py
"""
from pathlib import Path
import json

base=Path(__file__).parent
records=json.loads((base/'survival.json').read_text())['geometry']
html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Does repair require a triangle?</title>
<style>
*{box-sizing:border-box}body{background:#0c1c26;color:#f9f0d9;margin:0;font:16px/1.55 system-ui}
main{margin:auto;max-width:980px;padding:clamp(14px,4vw,40px)}
h1,h2{font:normal clamp(34px,5vw,51px)/1.1 Georgia;margin:13px 0}h2{font-size:26px}
small,a,b{color:#83e0ce}p{color:#c4d6e1}label{display:inline-block;margin:3px 12px 8px 0}
select,button{padding:6px 10px;border:1px solid #68899b;color:inherit;background:#1c3548;border-radius:6px;font:inherit;cursor:pointer}
button.primary{background:#92e2d0;color:#102530;font-weight:650}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:14px;margin:14px 0}
article{background:#173243;border-radius:10px;padding:16px}
svg{display:block;max-width:100%;height:224px;margin:auto}
circle{stroke:#75c4bd;stroke-width:2;fill:#143343}text{fill:#fcf2dd;text-anchor:middle;font:17px system-ui}
.big{font:23px/1.35 monospace;letter-spacing:.09em;color:#ffce8a;margin:3px 0 10px}
strong{color:#ffce8a}section{border-top:1px solid #425b6b;padding-top:10px;margin-top:20px}
#result{padding:10px;border-left:3px solid #83e0ce;background:#173243}
</style><main><small>SURVIVAL AND SELF-REPAIR &nbsp; / &nbsp; THREE ROUNDS COMPLETE</small>
<h1>Does repair require a triangle?</h1>
<p>Damage one position before each tick. The same open system must advance its symbol and recover the expected pattern. Only the damaged pattern enters the rule. The location of the fault is never sent to it.</p>
<label>Candidate roles <select id="shape"><option>8 states / 2 x 2 x 2</option><option>16 states / 2 x 2 x 4</option><option>16 states / 2 x 2 x 2 x 2</option><option>27 states / 3 x 3 x 3</option></select></label>
<label>Table <select id="table"></select></label>
<div class="grid"><article><small>INFERRED DEPENDENCIES</small><div id="diagram"></div><div id="stats"></div></article>
<article><small>REPAIR AT TICK <span id="tick"></span></small>
<div id="healthy" class="big"></div>
<label>Change <select id="position"></select></label><label>Write <select id="value"></select></label>
<div>Received</div><div id="damaged" class="big"></div>
<div>Next healthy pattern</div><div id="next" class="big"></div>
<button id="advance" class="primary">Apply and continue</button> <button id="reset">Restart</button></article></div>
<div id="result" aria-live="polite"></div>
<p>Each arrow means that changing that input alone can change the destination for some pair of words. It is a logical dependence, not a measured physical wire. The diagram omits self links. A damaged position remains available for rewriting.</p>
<section><h2>What the closed system would need</h2>
<p id="cost"></p>
<p>The open channel discards information. It restores classical symbols but destroys coherence between them. The two 16-state menus show different interpretations of the same underlying channel. Switching tables restarts the demonstration.</p>
<a href="SURVIVAL_RESULT.md">Proof and limits</a> &nbsp; <a href="survival.json">Ledger</a></section></main>
<script>
const data=DATA,keys=['2x2x2','2x2x4','2x2x2x2','3x3x3'],el=id=>document.getElementById(id);
let t=0,symbol=0,output=0;
function options(id,labels){
 el(id).innerHTML=labels.map(x=>'<option>'+x+'</option>').join('');el(id).selectedIndex=0;
}
function setting(){
 const k=keys[el('shape').selectedIndex];return [k.split('x').map(Number),data[k].tables[el('table').selectedIndex]];
}
function diagram(r){
 const n=r.influence.length;
 const coords=r.influence.map((_,i)=>[153+106*Math.sin(2*Math.PI*i/n),112-88*Math.cos(2*Math.PI*i/n)]);
 let h='<svg viewBox="0 0 306 224" role="img" aria-label="Inferred input dependencies">';
 for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(i!==j&&r.influence[i][0]){
  const [x,y]=coords[i],[a,b]=coords[j],theta=Math.atan2(b-y,a-x)*180/Math.PI,len=Math.hypot(b-y,a-x);
  const weight=r.influence[i][0]/r.influence[i][1];
  h+='<g transform="translate('+x+' '+y+') rotate('+theta+')"><path d="M23 5 H'+(len-31)+'" stroke="#89decb" stroke-width="'+(1+3*weight)+'"/><polygon transform="translate('+(len-22)+' 5)" points="0,0 -10,5 -10,-5" fill="#89decb"/></g>';
 }
 coords.forEach(([x,y],i)=>{h+='<circle cx="'+x+'" cy="'+y+'" r="21"/><text x="'+x+'" y="'+(y+6)+'">'+'ABCD'[i]+'</text>'});
 return h+'</svg>';
}
function draw(){
 const [dims,r]=setting(),q=dims[0],x=dims.map(()=>symbol),j=el('position').selectedIndex;
 el('healthy').textContent=x.join(' ');el('tick').textContent=t;
 if(j<dims.length)x[j]=el('value').selectedIndex;
 const idx=x.reduce((z,v,i)=>z*dims[i]+v,0),decoded=r.rule[idx],next=(decoded+1)%q;
 output=next;el('damaged').textContent=x.join(' ');el('next').textContent=dims.map(()=>next).join(' ');
 el('result').textContent='Decoded '+decoded+'. Expected successor '+((t+1)%q)+'. '+(next===(t+1)%q?'Ready for the next fault.':'Mismatch.');
 el('diagram').innerHTML=diagram(r);
 el('stats').textContent=r.essential+' essential inputs. Sensitivity by input: '+r.influence.map(([a,b],i)=>'ABCD'[i]+' '+a+'/'+b).join(', ')+'.';
 const v=1+dims.reduce((n,m)=>n+m-1,0);
 el('cost').textContent='There are '+v+' distinguishable damage patterns including no damage. Four exact reversible repairs would need at least '+v**4+' hidden orthogonal states, if faults never touch that storage.';
}
function values(){
 const [dims]=setting(),i=el('position').selectedIndex;
 options('value',Array.from({length:dims[i]||1},(_,j)=>j));el('value').disabled=i===dims.length;
 el('value').selectedIndex=i===dims.length?0:(t+1)%dims[i];draw();
}
function choose(){
 const k=keys[el('shape').selectedIndex];t=0;symbol=0;
 options('table',data[k].tables.map((_,i)=>i+1));
 options('position',[...'ABCD'.slice(0,k.split('x').length),'None']);values();
}
el('shape').onchange=choose;el('position').onchange=values;el('value').onchange=draw;
el('table').onchange=el('reset').onclick=()=>{t=0;symbol=0;values()};
el('advance').onclick=()=>{symbol=output;t++;values()};choose();
</script></html>
""".replace('DATA',json.dumps(records,separators=(',',':')))
out=base/'survival.html'
if out.exists():
    assert out.read_text()==html
else:
    with out.open('x') as f:
        f.write(html)
print('Survival replay matches ledger')
