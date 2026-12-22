"""Trace one physical step in two internal coordinate systems.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B selection_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
report = json.loads((base/'selection.json').read_text())
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>One evolution, two internal descriptions</title>
<style>
*{box-sizing:border-box}body{background:#0e1c29;color:#edf3f6;font:17px/1.55 system-ui;margin:0}
main{max-width:980px;margin:auto;padding:clamp(16px,4vw,42px)}
h1{font:normal clamp(34px,5vw,49px)/1.09 Georgia;margin:14px 0}
h2{font:normal 26px Georgia;margin:0 0 10px}
p{color:#c0d0dd}small,a{color:#8ae1cc}button{cursor:pointer;font:inherit;border-radius:12px;background:#263c51;border:1px solid #758ca2;color:inherit;padding:8px 13px;margin:4px 1px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:16px}
article{background:#1a2d40;border-radius:16px;padding:20px}
#status{color:#ffd191}output{font-weight:bold}
input{accent-color:#8ae1cc;width:100%}
.cells{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:16px 0}
.cells span{text-align:center;border-radius:9px;padding:14px 0;background:#0f2134;color:#b1c3cd}
.cells .here{background:#92e6d3;color:#11283c;font-weight:bold}
.steps{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin:12px 0}
#space{font-size:21px;color:#ffd191}
</style><main>
<small>SURVIVAL IN A CLOSED SYSTEM / THREE ROUNDS COMPLETE</small>
<h1>One evolution, two internal descriptions</h1>
<p>The same 12-level system carries a moving qubit and a six-position record. The highlighted cells give the current record in two ways of naming its parts. Step twice and watch the descriptions agree again.</p>
<div class="steps"><output id="now"></output><div>
<button id="reset">Restart</button> <button id="one">One tick</button> <button id="two">Two ticks</button></div></div>
<input aria-label="Tick" id="tick" type="range" min="0" max="36" value="0">
<p id="status"></p>
<div class="grid">
<article><h2>Independent updates</h2>
<small>ROW A / COLUMN B</small><div class="cells" id="residue"></div>
<p>A flips. B always advances two positions modulo three. Neither needs the other's value.</p></article>
<article><h2>Update with a carry</h2>
<small>ROW A / COLUMN B</small><div class="cells" id="carry"></div>
<p>A flips. B advances one position only when A changes from 1 to 0. The update depends on A.</p></article>
</div><p>In both descriptions the complete two-tick rule leaves A where it was and advances B once. The record returns after six ticks. The qubit gains a relative phase of 180 degrees on that return. It takes twelve ticks for the whole state to return.</p>
<article><h2>What if every event were fresh?</h2>
<label for="events">Independent binary events &nbsp; <output id="count"></output></label>
<input type="range" id="events" min="1" max="5" value="2">
<output id="space"></output><p id="cost"></p>
<p>This counts mutually distinguishable histories with the quantum message intact. Cycling through the same record does not create new independent events.</p></article>
<p><a href="SELECTION_RESULT.md">Proof and limits</a> &nbsp; <a href="selection.json">Ledger</a></p></main>
<script>
const data=DATA,el=id=>document.getElementById(id);
function view(){
 const t=Number(el('tick').value);
 el('now').textContent='Tick '+t+' / Relative phase '+(30*t%360)+' degrees';
 for(const mode of ['residue','carry']){
  const [a,b]=data.geometry.frames[mode].labels[t%6];
  el(mode).innerHTML=Array.from({length:6},(_,i)=>'<span class="'+(i===3*a+b?'here':'')+'">'+Math.floor(i/3)+' , '+i%3+'</span>').join('');
 }
 el('status').textContent=t%2?'The same state has different B labels.':'Both descriptions agree on the current labels.';
 const row=data.history[Number(el('events').value)-1];
 el('count').textContent=row.binary_events;
 el('space').textContent=row.histories+' histories need '+row.minimum_at_return+' dimensions at return.';
 el('cost').textContent='Keeping every away state distinguishable from every ready state requires '+row.minimum_with_away+' dimensions. '+(row.fits_with_away?'That fits in twelve.':'That exceeds twelve.');
}
el('reset').onclick=()=>{el('tick').value=0;view()};
for(const [key,n] of [['one',1],['two',2]])el(key).onclick=()=>{
 let v=Number(el('tick').value)+n;el('tick').value=v>36?v-36:v;view()
};
el('events').oninput=el('tick').oninput=view;view();
</script></html>
""".replace('DATA', json.dumps(dict(geometry=report['geometry'], history=report['history'])))
out = base/'selection.html'
if out.exists():
    assert out.read_text() == html
else:
    with out.open('x') as f:
        f.write(html)
print('Closed history display agrees with ledger')
