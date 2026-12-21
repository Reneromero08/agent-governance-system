"""Make the offline observer comparison from the checked resolution ledger.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B resolution_view.py
"""
import json
from pathlib import Path
import sys

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The observer's resolution</title>
<style>
*{box-sizing:border-box}body{background:#0b1722;color:#eaf3fc;font:16px/1.5 system-ui;margin:0}
main{max-width:820px;margin:auto;padding:clamp(16px,4vw,36px)}
small{font:600 12px monospace;letter-spacing:.11em;color:#85e9d9}
h1{font:normal clamp(30px,5vw,46px) Georgia;margin:.35em 0}h2{font-size:20px;margin:0}
article{background:#13293b;border-radius:14px;padding:clamp(12px,3vw,24px);margin:1em 0}
p{color:#c0d0de;margin:.7em 0}nav{display:flex;flex-wrap:wrap;gap:16px}
select{margin-left:.5em;background:#1b3449;border:1px solid #567088;color:white;padding:7px;font:inherit;border-radius:6px}
strong,a{color:#89e7db}b{color:#ffd28c}table{width:100%;text-align:left;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:8px 4px;border-bottom:1px solid #2b455b}th{color:#adc2d2;font-size:14px}
td:nth-child(2){width:46%;position:relative}i{position:absolute;bottom:2px;background:#89e7db;height:3px;left:4px}
#result{font:normal 26px Georgia;color:#89e7db}footer{font-size:14px}
</style>
<main><small>QUANTUM GEOMETRY &nbsp; / &nbsp; 05</small>
<h1>What can the observer resolve?</h1>
<p>One sender and one receiver. Give the observer longer to wait or demand a more accurate prediction. Watch which hidden correlations become necessary.</p>
<article>
<h2>Fixed total coupling &middot; W = 1</h2>
<p>Each row compares two states that agree on every smaller group. The states stay fixed when you change the settings.</p>
<nav><label>Time limit<select id="time"><option>0.5</option><option>2</option><option>2&pi;</option></select></label>
<label>Allowed error<select id="eps"><option>0.1</option><option>0.01</option><option>0.001</option></select></label></nav>
<p id="result" aria-live="polite"></p>
<p id="limit"></p>
<table><thead><tr><th>Order</th><th>Peak gap</th><th>Evidence</th></tr></thead><tbody id="rows"></tbody></table>
<p>Each peak uses nine simulated times. Bar length uses a logarithmic scale from 10&#8315;&#8313; to 2. A small sampled gap leaves the question open. The upper bound covers all times and states.</p>
</article>
<article><h2>Original coupling rule &middot; 1, &frac12;, &frac13;, ...</h2>
<p>Here the total can grow. For <b>any chosen order</b>, a large enough pair of states can agree up to that order and still differ by <b>more than 0.65</b> throughout times 1.4 to 1.7. The proof uses extremely large coordinated groups of weakly coupled modes.</p>
<p>This statement uses its own fixed window. It holds even when the detector averages across that window.</p></article>
<footer><a href="RESOLUTION.md">Proof and costs</a> &middot; <a href="resolution.json">Ledger</a> &middot; <a href="hierarchy.html">Previous experiment</a></footer>
</main>
<script>
const data=DATASET, by=id=>document.getElementById(id);
function draw(){
 const t=by('time').selectedIndex,e=by('eps').selectedIndex,cut=2*data.errors[e];
 const hi=t===0&&e===0?3:data.budgets[t][e].order;
 let lo=0,rows='';
 for(const d of data.normalized){
  const gap=d.by_horizon[t].peak_pair_gap,order=d.m+2,yes=gap>cut;
  if(yes)lo=order;
  const width=96*(9+Math.log10(gap))/(9+Math.log10(2));
  rows+='<tr><td>'+order+'</td><td>'+gap.toPrecision(4)+'<i style="width:'+width+'%"></i></td><td>'+
   (yes?'<strong>Required</strong>':order>hi?'Can omit':'Unresolved')+'</td></tr>';
 }
 by('rows').innerHTML=rows;
 by('result').textContent=lo===hi?'Exactly order '+hi:'Required order between '+lo+' and '+hi;
 by('limit').textContent='A gap above '+cut+' rules out a predictor that sees only smaller groups. '+(lo===hi?'An exact calculation proves both bounds.':'The two bounds leave room for a better predictor or a stronger example.');
}
by('time').onchange=by('eps').onchange=draw;draw();
</script></html>
"""
data = json.loads(Path(__file__).with_name('resolution.json').read_text())
subset = {key: data[key] for key in ('budgets', 'errors', 'normalized')}
out = Path(__file__).with_name('resolution.html')
render = page.replace('DATASET', json.dumps(subset, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(render)
elif out.read_text() != render:
    raise SystemExit('Ledger changed')
else:
    print('Display matches resolution ledger')
