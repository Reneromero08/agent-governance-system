"""Offline viewer for conserved probability, reach and path overlap.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B conservation_view.py
"""
from pathlib import Path
import json
import sys

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where does the signal go?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1722;color:#eaf3fc;font:16px/1.5 system-ui}
main{max-width:880px;margin:auto;padding:clamp(14px,4vw,36px)}small{font:600 12px monospace;letter-spacing:.12em;color:#85e9d9}
h1{font:normal clamp(32px,5vw,48px) Georgia;margin:.3em 0}h2{font-size:20px;margin:0}
p{color:#c4d4e0;margin:.65em 0}article{background:#13293b;padding:clamp(12px,3vw,24px);border-radius:14px;margin:1em 0}
svg{width:100%;display:block;margin:auto}strong,a{color:#89e7db}b{color:#ffd28c}u{color:#d7bcff;text-decoration:none}
label,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}input{flex:auto;min-width:110px;accent-color:#89e7db}
select,button{color:#eaf4ff;background:#24435b;font:inherit;padding:6px 10px;max-width:100%;border:1px solid #52728a;border-radius:6px;cursor:pointer}
button[aria-pressed=true]{background:#90e3d8;color:#0a1621}nav{margin:12px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:1em 0}
.grid div{border-top:1px solid #497087;padding-top:8px}output{font-weight:600}em{display:block;font:normal 28px Georgia;margin:5px 0}
</style>
<main><small>QUANTUM GEOMETRY &nbsp; / &nbsp; 08</small>
<h1>Where does the signal go?</h1>
<p>One quantum signal spreads along many paths. Every junction is reversible. The total detection probability stays at 100% throughout.</p>
<article>
<h2>Follow the expanding paths</h2>
<nav><label>Network<select id="case"></select></label></nav>
<p><strong>Reachable so far</strong> &nbsp; <b>Effective stations now</b> &nbsp; <u>Effective if phase is lost</u></p>
<svg id="plot" viewBox="0 0 720 310" role="img" aria-label="Reach and effective station count versus step, logarithmic vertical axis"></svg>
<label>Step<input aria-label="Step" type="range" min="1" max="16" value="8" id="t"><output id="stamp"></output></label>
<div class="grid" aria-live="polite">
<div>Reachable<em id="reach"></em></div><div>Effective<em id="eff"></em></div>
<div>Shared paths<em id="mix"></em></div><div>At least 1% chance<em id="read"></em></div></div>
<p id="delta"></p>
<p>Reach counts stations touched by possible paths. Effective count tells how many equally likely stations would give the same chance of two independent detections landing together. Shared paths end in a channel also reached by another history at that step.</p>
<p>Lines show medians. The cubic network is a calibration with a supplied layout. Steps take one contact slot per port plus local scattering.</p>
</article>
<article>
<h2>Two paths meet at one junction</h2>
<p>In the four-port square, one path takes C then D, the other D then C. Select an exit to see whether their amplitudes cancel or reinforce.</p>
<svg viewBox="0 0 660 226" role="img" aria-label="Two equal paths around a square meet at a junction that can redirect the signal">
<path d="M52 113 L214 34 L376 113" fill="none" stroke="#89e7db" stroke-width="4"/>
<path d="M52 113 L214 192 L376 113" fill="none" stroke="#ffd28c" stroke-width="4"/>
<path id="exit" d="M376 113 H605" stroke-width="5" stroke="#bcd2e5"/>
<g fill="#17354a" stroke="#bcdbef" stroke-width="2"><circle cx="52" cy="113" r="13"/><circle cx="214" cy="34" r="13"/><circle cx="214" cy="192" r="13"/><circle cx="376" cy="113" r="13"/><circle cx="605" cy="113" r="13"/></g>
<g fill="#eaf3fc" text-anchor="middle" font-size="20"><text x="52" y="152">Start</text><text x="124" y="55">C</text><text x="300" y="55">D</text><text x="124" y="190">D</text><text x="300" y="190">C</text><text x="490" y="87" id="sum"></text><text x="490" y="155" id="prob"></text></g>
</svg>
<nav><button id="cancel">Exit A</button><button id="add">Exit B</button></nav>
<p id="phase"></p>
<p>Each contribution is in units of 1/&radic;27. Losing the relative phase gives probability 2/27 at either exit. The diagram illustrates one local rule, independent of the selected network above.</p>
</article>
<a href="CONSERVATION.md">Proof and limits</a> &middot; <a href="conservation.json">Ledger</a> &middot; <a href="causal.html">Previous test</a>
</main>
<script>
const data=DATASET,get=id=>document.getElementById(id),fmt=x=>x.toLocaleString('en-US',{maximumFractionDigits:2});
const names={squares:'Forced squares',anonymous:'Anonymous',cubic:'Cubic calibration'};
get('case').innerHTML=data.map((a,i)=>'<option value="'+i+'">'+names[a.arm]+' / '+a.ports+' ports / '+fmt(a.n)+'</option>').join('');
get('case').value=data.findIndex(a=>a.arm==='squares'&&a.n===196608);
function draw(){
 const d=data[+get('case').value],t=+get('t').value,m=d.median,r=m[t];
 const X=i=>90+37*i,Y=x=>265-240*Math.log(x)/Math.log(d.n);
 const tag=(x,y,text,anchor='middle')=>'<text x="'+x+'" y="'+y+'" fill="#bfd4e4" font-size="16" text-anchor="'+anchor+'">'+text+'</text>';
 let svg='';
 for(const n of [1,10,100,1000,d.n]){
  svg+='<path d="M90 '+Y(n)+'H682" stroke="#39546a"/>'+tag(80,Y(n)+5,fmt(n),'end');
 }
 for(let i=0;i<=16;i+=2)svg+=tag(X(i),288,i);
 svg+=tag(390,308,'Steps')+'<path d="M'+X(t)+' 15V265" stroke="#b2c4d2" stroke-dasharray="4 4"/>';
 for(const [j,c] of [[0,'#89e7db'],[5,'#d7bcff'],[4,'#ffd28c']]){
  svg+='<polyline points="'+m.map((u,i)=>X(i)+','+Y(u[j])).join(' ')+'" stroke="'+c+'" stroke-width="3" fill="none"/>';
  svg+='<circle cx="'+X(t)+'" cy="'+Y(r[j])+'" r="5" fill="'+c+'"/>';
 }
 get('plot').innerHTML=svg;get('stamp').textContent=t;
 get('reach').textContent=fmt(r[0]);get('eff').textContent=fmt(r[4]);
 get('mix').textContent=fmt(100*r[3]/(3**t))+'%';get('read').textContent=fmt(r[6]);
 const h=Math.floor(t/2);
 get('delta').textContent=(t%2?'Select an even step to compare doubling.':'From step '+h+' to '+t+', reach grew by a factor of '+fmt(r[0]/m[h][0])+'. Cubic growth would give 8.')+(r[0]===d.n?' Reach has saturated.':'');
}
function phase(add){
 get('sum').textContent=add?'B    +1 + 1 = 2':'A    -1 + 1 = 0';
 get('prob').textContent=add?'Probability 4/27':'Probability 0';
 get('exit').setAttribute('stroke',add?'#89e7db':'#587080');
 get('exit').setAttribute('stroke-dasharray',add?'none':'4 5');
 get('phase').textContent=add?'The two amplitudes reinforce at B.':'A sees no signal. Reversing the full operation still restores the input.';
 get('add').setAttribute('aria-pressed',add);get('cancel').setAttribute('aria-pressed',!add);
}
get('cancel').onclick=()=>phase(false);get('add').onclick=()=>phase(true);
get('case').onchange=get('t').oninput=draw;phase(false);draw();
</script></html>
"""
out = Path(__file__).with_name('conservation.html')
panels = json.loads(out.with_suffix('.json').read_text())['panels']
data = [{k: row[k] for k in ('n', 'ports', 'arm', 'median')} for row in panels]
text = PAGE.replace('DATASET', json.dumps(data, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
elif out.read_text() != text:
    raise SystemExit('Replay differs from ledger')
else:
    print('Replay matches ledger')
