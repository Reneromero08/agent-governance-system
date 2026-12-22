"""Show the exact population and reference correlations of a passing law.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B damage_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
ledger = json.loads((base/'damage.json').read_text())
rates = {x['lateral_decay'] for x in ledger['laws'].values() if x['private']}
assert len(rates) == 1
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A private record of damage</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101e29;color:#eaf3f8;font:17px/1.55 system-ui}
main{max-width:900px;margin:auto;padding:clamp(15px,4vw,44px)}
h1{font:normal clamp(32px,5.5vw,52px)/1.08 Georgia;margin:14px 0}
p{color:#c3d5e0}a,small{color:#90e6ce}
section{padding:20px;border-radius:17px;background:#192e3d;margin:18px 0}
input{accent-color:#91e6d0}input[type=range]{width:100%}
label{display:block;margin:10px 0}select,button{font:inherit;color:inherit;background:#192e3d;border:1px solid #648194;padding:8px;border-radius:9px;max-width:100%}
.row{display:flex;justify-content:space-between;align-items:center;gap:15px}
output{font-weight:bold;white-space:nowrap}.bar{background:#091a26;border-radius:8px;margin:6px 0 17px;height:21px;overflow:hidden}
#pop,#fid{height:100%;background:#96e6d3}#fid{background:#ffcb85}#note{color:#ffcb85}
#records{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;text-align:center;font:15px system-ui}
#records span{padding:6px;border:1px solid #527281;border-radius:6px}
#records span:first-child{grid-column:1/-1}
footer{font-size:15px;color:#bed3de}
</style><main><small>PRIVATE DAMAGE RECORDS / ROUNDS 2 AND 3</small>
<h1>Can the system remember the fault and forget nothing else?</h1>
<p>Each of the 16 possible records leaves room for the same two-level quantum message. The original dynamics accept no fault address. The display uses one possible set of names for the records.</p>
<label>Damage process &nbsp; <select id="scenario">
<option>One unknown replacement</option><option>Repeated internal excitations</option>
</select></label>
<label><input type="checkbox" id="side"> Allow moves between damaged states at the same energy</label>
<section>
<div class="row"><span>Population in the clean space</span><output id="p"></output></div>
<div class="bar"><div id="pop"></div></div>
<div class="row"><span>Logical entanglement fidelity</span><output id="f"></output></div>
<div class="bar"><div id="fid"></div></div>
<p id="note"></p>
<div class="row"><label for="time">Time in mean cooling lifetimes &nbsp; <output id="t"></output></label><button id="infty">Long-time limit</button></div>
<input id="time" type="range" min="0" max="10" step=".05" value="1">
</section>
<section><div id="records"></div>
<p>Each cell shows population. A, B, C, D and E name the inferred parts. X, Y and Z are the three basic fault directions. No cell identifies the message. The isolated fault is averaged uniformly over replacement locations.</p></section>
<footer>Gold tracks the logical qubit against a maximally entangled reference, including when the qubit is still in a displaced sector. This is a diagnostic in the recovered coordinates. No physical decoder is applied. At 25% the logical channel is completely depolarizing. Cooling returns the original physical state only when the population is clean and fidelity is one.<br>
<a href="DAMAGE_RESULT.md">Proof and limits</a> &nbsp; <a href="damage.json">Ledger</a></footer></main>
<script>
const el=id=>document.getElementById(id),decay=RATE;
let limit=true;
function render(){
 const hot=el('scenario').selectedIndex===1,side=el('side').checked,t=Number(el('time').value);
 const exp=x=>limit?0:Math.exp(-x*t);
 const clean=hot?(1+exp(2))/2:1-.75*exp(1);
 let contrast=1;
 if(side && !hot)contrast=.25+.75*(1+decay*exp(1+decay))/(1+decay);
 if(side && hot){
  const s=Math.sqrt(4+decay*decay),a=(2+decay-s)/2,b=a+s;
  contrast=(b*exp(a)-a*exp(b))/s;
 }
 const fid=(1+3*contrast)/4,pct=x=>(100*x).toFixed(2)+'%';
 el('t').textContent=limit?'Limit':t.toFixed(2);
 el('pop').style.width=el('p').textContent=pct(clean);
 el('fid').style.width=el('f').textContent=pct(fid);
 el('note').textContent=side?(hot?'Moves within the damaged space eventually erase the message.':'The clean population returns. Logical damage can remain.'):
 (hot?'The qubit stays intact across all sectors even while the clean population fluctuates.':'One private fault record drains into the environment. The qubit stays intact.');
 let labels=['Clean'];
 for(const s of 'ABCDE')for(const m of 'XYZ')labels.push(s+' / '+m);
 el('records').innerHTML=labels.map((s,i)=>'<span>'+s+' &nbsp; '+pct(i?(1-clean)/15:clean)+'</span>').join('');
}
el('side').onchange=el('scenario').onchange=render;
el('infty').onclick=()=>{limit=true;render()};
el('time').oninput=()=>{limit=false;render()};render();
</script></html>
""".replace('RATE', str(rates.pop()))
out = base/'damage.html'
if out.exists():
    assert out.read_text() == html
else:
    with out.open('x') as f:
        f.write(html)
print('Interactive display matches ledger rates')
