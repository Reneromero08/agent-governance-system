"""Offline comparison of causal volumes from the recorded histories.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B causal_view.py
"""
import json
from pathlib import Path
import sys

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>What does a light cone tell us?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0a1621;color:#edf5fa;font:16px/1.5 system-ui}
main{max-width:920px;margin:auto;padding:clamp(14px,4vw,38px)}small{font:600 12px monospace;letter-spacing:.11em;color:#9bdacc}
h1{font:normal clamp(32px,5vw,48px) Georgia;margin:.3em 0}h2{font-size:20px;margin:0}
p{color:#c4d4e0;margin:.65em 0}article{background:#13293b;padding:clamp(12px,3vw,24px);border-radius:14px;margin:16px 0}
svg{display:block;width:100%;height:auto}strong,a{color:#89e7db}b{color:#ffd28c}
label,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}input{flex:auto;min-width:110px;accent-color:#89e7db}
button{color:#eaf4ff;background:#24435b;font:inherit;padding:6px 11px;border:1px solid #406480;border-radius:6px;cursor:pointer}
button:hover,button[aria-pressed=true]{background:#90e3d8;color:#0a1621}nav{margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
.card{border-left:3px solid;padding-left:12px}output{font-weight:600}em{display:block;font:normal 32px Georgia;margin:5px 0}
</style>
<main><small>QUANTUM GEOMETRY &nbsp; / &nbsp; 07</small>
<h1>Does a light cone have a dimension?</h1>
<p>196,608 stations. Three possible partners each. One contact per round, with the same light-travel delay for every link. When time doubles, three-dimensional growth would reach about eight times as many stations.</p>
<article>
<h2>Change the observation window</h2>
<p>Lines show the median number reached from tested starting points. Both axes are logarithmic. The shaded band marks the time interval used below.</p>
<svg id="plot" viewBox="0 0 720 325" role="img" aria-label="Reachable station counts in random and cubic networks over 144 rounds"></svg>
<label>Start round<input type="range" id="start" min="1" max="72" value="4"><output id="range"></output></label>
<nav><button data-t="4">4 to 8</button><button data-t="8">8 to 16</button><button data-t="12">12 to 24</button><button data-t="32">32 to 64</button></nav>
<div class="grid" aria-live="polite">
<div class="card" style="border-color:#89e7db"><strong>Random contacts</strong><em id="d0"></em><span id="v0"></span></div>
<div class="card" style="border-color:#ffd28c"><b>Supplied cubic layout</b><em id="d1"></em><span id="v1"></span></div>
</div>
<p id="warning"></p>
</article>
<article>
<h2>Let the contacts form as needed</h2>
<p>Choose how many different partners each station may have. The fastest schedule builds a tree as it goes. Every successful schedule below uses exactly 196,607 links.</p>
<nav id="ports"><button data-p="1">One</button><button data-p="2">Two</button><button data-p="3">Three</button><button data-p="4">Four</button><button data-p="free">Unlimited</button></nav>
<p id="opt" aria-live="polite"></p>
</article>
<p>Growth exponent = log&#8322; of the ratio of the two station counts. This measures how fast a causal influence can spread. No detector positions, meters or physical axes were inferred.</p>
<a href="CAUSAL.md">Proof and accounting</a> &middot; <a href="causal.json">Ledger</a> &middot; <a href="preparation.html">Previous experiment</a>
</main>
<script>
const data=DATASET,get=id=>document.getElementById(id),num=x=>x.toLocaleString('en-US');
const X=t=>86+610*Math.log(t)/Math.log(144),Y=n=>275-250*Math.log(n)/Math.log(196608);
function tag(x,y,text,align='middle'){return '<text x="'+x+'" y="'+y+'" fill="#bfd4e4" font-size="16" text-anchor="'+align+'">'+text+'</text>'}
function draw(){
 const t=+get('start').value;
 get('range').textContent=t+' to '+2*t;
 for(const btn of document.querySelectorAll('[data-t]'))btn.setAttribute('aria-pressed',+btn.dataset.t===t);
 let svg='<rect x="'+X(t)+'" y="25" width="'+(X(t*2)-X(t))+'" height="250" fill="#315069"/>';
 for(const n of [1,10,100,1000,10000,196608]){
  svg+='<path d="M86 '+Y(n)+'H696" stroke="#39546a"/>'+tag(76,Y(n)+5,num(n),'end');
 }
 for(const s of [1,2,4,8,16,32,64,144])svg+=tag(X(s),298,s);
 svg+=tag(390,321,'Contact rounds');
 const colors=['#89e7db','#ffd28c'];
 data.curves.forEach((curve,i)=>{
  const v=s=>curve[Math.min(s,curve.length-1)];
  let points=[];
  for(let s=1;s<=144;s++)points.push(X(s)+','+Y(v(s)));
  svg+='<polyline points="'+points.join(' ')+'" stroke="'+colors[i]+'" stroke-width="3.5" fill="none"/>';
  for(const s of [t,2*t])svg+='<circle cx="'+X(s)+'" cy="'+Y(v(s))+'" r="5" fill="'+colors[i]+'"/>';
  get('d'+i).textContent='Exponent '+Math.log2(v(2*t)/v(t)).toFixed(2);
  get('v'+i).textContent=num(v(t))+' to '+num(v(2*t))+' stations';
 });
 get('plot').innerHTML=svg;
 get('warning').textContent=2*t>=29?'The random network has reached its median size limit. The exponent falls as the supply of new stations runs out.':'A single exponent near three can be misleading. Move the window to check whether it stays there.';
}
function choose(p){
 for(const btn of document.querySelectorAll('[data-p]'))btn.setAttribute('aria-pressed',btn.dataset.p===p);
 const a=data.opt[p];
 get('opt').textContent=a?num(a.slots)+' rounds to distribute the state, '+num(a.round_trip_slots)+' including return. The eight local gate layers are counted separately.':'One partner reaches only two stations. No complete preparation is possible.';
}
for(const btn of document.querySelectorAll('[data-t]'))btn.onclick=()=>{get('start').value=btn.dataset.t;draw()};
for(const btn of document.querySelectorAll('[data-p]'))btn.onclick=()=>choose(btn.dataset.p);
get('start').oninput=draw;draw();choose('3');
</script></html>
"""
out = Path(__file__).with_name('causal.html')
data = json.loads(out.with_suffix('.json').read_text())
payload = dict(curves=[src['summary']['median'] for src in
                       (data['panels'][str(data['sizes'][-1])], data['control'])],
               opt={k: v['networks'][-1] for k, v in data['opt'].items()})
text = PAGE.replace('DATASET', json.dumps(payload, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
elif out.read_text() != text:
    raise SystemExit('Display and ledger disagree')
else:
    print('Display matches ledger')
