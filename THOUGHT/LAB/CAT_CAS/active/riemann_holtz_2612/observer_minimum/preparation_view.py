"""Offline display of the charged preparation ledger.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B preparation_view.py
"""
from pathlib import Path
import json
import sys

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How much does a hidden correlation cost?</title>
<style>
*{box-sizing:border-box}body{background:#0b1722;color:#eaf3fc;font:16px/1.5 system-ui;margin:0}
main{max-width:820px;margin:auto;padding:clamp(16px,4vw,36px)}
small{font:600 12px monospace;letter-spacing:.11em;color:#85e9d9}
h1{font:normal clamp(30px,5vw,46px) Georgia;margin:.35em 0}h2{font-size:20px;margin:0}
article{background:#13293b;border-radius:14px;padding:clamp(12px,3vw,24px);margin:1em 0}
p,dt{color:#c0d0de;margin:.7em 0}nav{display:flex;flex-wrap:wrap;gap:16px}
select{margin-left:.5em;background:#1b3449;border:1px solid #567088;color:white;padding:7px;font:inherit;border-radius:6px}
strong,a{color:#89e7db}b{color:#ffd28c}dd{margin:0;color:#89e7db;font-variant-numeric:tabular-nums}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}
.line{background:#274057;position:relative;height:12px;margin:16px 0}
.line:before{content:"";position:absolute;left:50%;top:-6px;height:24px;border-left:1px solid #fff}
i{position:absolute;background:#89e7db;height:100%}#b{background:#ffd28c}
</style>
<main><small>QUANTUM GEOMETRY &nbsp; / &nbsp; 06</small>
<h1>The cost of a hidden correlation</h1>
<p>Prepare two entangled states. Change how many spins must cooperate or when the receiver reads the bit.</p>
<nav><label>Spins<select id="g"><option>4</option><option>8</option><option selected>12</option><option>16</option></select></label>
<label>Read time<select id="t"><option>0</option><option>1.4</option><option>&pi;/2</option><option selected>1.7</option><option>&pi;</option><option>2&pi;</option></select></label></nav>
<article aria-live="polite"><h2 id="order"></h2>
<p>Signed response from &minus;1 to +1. The white mark is zero.</p>
<strong id="sa"></strong><div class="line"><i id="a"></i></div>
<b id="sb"></b><div class="line"><i id="b"></i></div>
<p id="gap"></p></article>
<article><h2>Resources for the pair</h2>
<p>Two estimates, each using 2,952 fresh preparations. Additive error 0.1 with at least 95% confidence per estimate under the stated model.</p>
<dl id="cost"></dl>
<p>Use either the simultaneous exchange or a digital schedule. The digital count is a conservative sufficient budget. The analog action sums pair interaction norms over evolution time in units with Planck's reduced constant equal to one.</p>
</article>
<p>Try 12 spins at 1.7 and then at 2&pi;. The same preparation can yield very different evidence as you wait.</p>
<a href="PREPARATION.md">Proof and cost model</a> &middot; <a href="preparation.json">Ledger</a> &middot; <a href="resolution.html">Previous test</a>
</main>
<script>
const data=DATASET,get=id=>document.getElementById(id);
function draw(){
 const row=data.rows[get('g').selectedIndex],j=get('t').selectedIndex,n=4*row.blocks;
 const [a,b]=row.plus_minus_u_v_fresh[j],diff=Math.abs(a-b),c=row.costs[j],r=2*data.shots;
 get('order').textContent='All initial measurements on up to '+row.equal_through+(row.equal_through===1?' spin agree':' spins agree');
 for(const [id,x,s] of [['a',a,'+'],['b',b,'-']]){
 get('s'+id).textContent='State '+s+'    '+x.toFixed(6);
 get(id).style.left=(50+50*Math.min(0,x))+'%';get(id).style.width=50*Math.abs(x)+'%';}
 get('gap').textContent='Gap '+diff.toFixed(6)+(diff>.2?' exceeds twice the tolerance. The smaller groups cannot predict both states.':' does not rule out a lower-order prediction at this precision.');
 const cells=[['Preparation gates',r*6*row.blocks],['Preparation layers per shot',row.prep.depth],['Spin resets',r*n],['Writes and reads, each',r],['Analog links per shot',c.links],['Analog action',r*c.action],['Digital gates, all stages',2*c.total_digital_gates],['Digital layers per shot',c.layers_per_shot],['Gate precision bits',c.precision_bits]];
 get('cost').innerHTML=cells.map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+v.toLocaleString('en-US')+'</dd></div>').join('');
}
get('g').onchange=get('t').onchange=draw;draw();
</script></html>
"""
out = Path(__file__).with_name('preparation.html')
data = json.loads(out.with_suffix('.json').read_text())
for row in data['rows']:
    for key in ('transfer_costs', 'truncations'):
        row.pop(key)
text = page.replace('DATASET', json.dumps(data, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
elif out.read_text() != text:
    raise SystemExit('Display and ledger disagree')
else:
    print('Display matches ledger')
