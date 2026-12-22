"""Interactive comparison of birth removal and flag erasure.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B novelty_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
data = json.loads((base/'novelty.json').read_text())
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Did the qubit need fresh information?</title>
<style>
*{box-sizing:border-box}body{background:#0d1c29;color:#edf4f9;font:17px/1.55 system-ui;margin:0}
main{max-width:940px;margin:auto;padding:clamp(14px,4vw,42px)}h1{font:normal clamp(34px,5vw,52px)/1.1 Georgia;margin:12px 0}
h2{font:normal 26px Georgia;margin:8px 0}small,a{color:#96e8d0}p,footer{color:#c2d2de}
section{background:#192f40;border-radius:18px;padding:20px;margin:16px 0}
select{color:inherit;background:#1c354a;border-radius:10px;border:1px solid #7995ac;font:inherit;padding:8px;max-width:100%}
label{display:block;margin:12px 0}.values{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(198px,100%),1fr));gap:10px;margin:18px 0}
article{background:#0f2231;padding:15px;border-radius:12px}
output{display:block;font-size:26px;color:#ffd187}
.bar{background:#10202d;height:16px;border-radius:7px;margin:7px 0 18px;overflow:hidden}
#safe,#flag{height:100%;background:#96e8d0}#flag{background:#ffd187}
#words{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;align-items:end;height:95px}
#words span{display:block;border-radius:4px 4px 0 0;min-height:2px;background:#8cdece}
footer{font-size:15px}
</style><main><small>CONTINUAL NOVELTY / THREE ROUNDS COMPLETE</small>
<h1>Did the qubit need fresh information?</h1>
<p>Start with an unknown qubit. At each of four steps the channel doubles the available space and generates a new two-way record. Try making one or all of the outcomes certain. The recovery stays fixed.</p>
<label>Probabilities at each step &nbsp; <select id="bias"><option>50% / 50%</option><option>25% / 75%</option></select></label>
<section><h2>Four steps of growth</h2>
<label>Make certain &nbsp; <select id="stop"><option>None</option><option>Step 1</option><option>Step 2</option><option>Step 3</option><option>Step 4</option><option>All four steps</option></select></label>
<div class="values"><article>Occupied records<output id="rank"></output></article><article>Fresh entropy<output id="entropy"></output></article><article>Message fidelity<output id="fidelity"></output></article></div>
<div id="words" role="img" aria-label="Record weights in descending order"></div>
<p>Each bar is one record weight in a compatible basis, largest first. Heights are relative to the largest weight. The output still has 32 dimensions even when only one record is occupied.</p></section>
<section><h2>Why erasing a flag gives a different answer</h2>
<p>In the one-step example a random flip comes with a flag. Both the message and the flag can be scrambled together. Compare two changes to the same physical channel.</p>
<div>Reset only the new factor &nbsp; <b id="kept"></b></div><div class="bar"><div id="safe"></div></div>
<div>Erase the visible flag and leave the flip &nbsp; <b id="lost"></b></div><div class="bar"><div id="flag"></div></div>
<p>The second change also affects the old message. The flag is part of how the message is physically represented. Knowing where the old information resides matters.</p></section>
<footer>Fidelity is measured against a maximally entangled reference. Entropy is computed from the channel output for a pure input. The expanding channel is a resource assumption. <a href="NOVELTY_RESULT.md">Proof and limits</a> &nbsp; <a href="novelty.json">Ledger</a></footer></main>
<script>
const data=DATA,el=id=>document.getElementById(id);
function draw(){
 const i=el('bias').selectedIndex,j=el('stop').selectedIndex,d=data.growing[i],q=data.knockout[i];
 const a=j?d.interventions[j-1]:{removed:[],rank:16,fresh_bits:d.entropy[3],fidelity:1};
 const pct=x=>(x*100).toFixed(0)+'%';
 el('rank').textContent=a.rank+' of 16';
 el('entropy').textContent=a.fresh_bits.toFixed(3)+' bits';
 el('fidelity').textContent=pct(a.fidelity);
 el('safe').style.width=el('kept').textContent=pct(q.controlled_fidelity[0]);
 el('flag').style.width=el('lost').textContent=pct(q.visible_flag_erase);
 let weights=[1];
 for(let k=1;k<=4;k++){
  const p=a.removed.includes(k)?[1,0]:i?[.25,.75]:[.5,.5];
  weights=weights.flatMap(x=>p.map(y=>x*y));
 }
 weights.sort((x,y)=>y-x);
 el('words').innerHTML=weights.map(x=>'<span title="'+(100*x).toFixed(4)+'%" style="height:'+100*x/weights[0]+'%;opacity:'+(x?1:.12)+'"></span>').join('');
}
el('bias').onchange=el('stop').onchange=draw;draw();
</script></html>
""".replace('DATA', json.dumps(dict(growing=data['growing'], knockout=data['knockout'])))
dest = base/'novelty.html'
if dest.exists():
    assert dest.read_text() == html
else:
    with dest.open('x') as f:
        f.write(html)
print('Novelty display matches ledger')
