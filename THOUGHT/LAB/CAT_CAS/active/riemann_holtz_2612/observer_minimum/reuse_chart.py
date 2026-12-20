"""Render the checked cost ledger into a self-contained chart.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B reuse_chart.py
"""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'reuse_costs.json').read_text())
rows=[[round(p['medians'][k],6) for k in ('total','expanded_partial')]+
      [p['wins'].get('expanded',0),p['wins'].get('field',0)] for p in data['pooled']]
assert len(rows)==64
page="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When does the whole field pay off?</title>
<style>
*{box-sizing:border-box}body{background:#f4f5ef;color:#152e39;margin:0;font:17px/1.45 system-ui}
main{max-width:990px;margin:auto;padding:4vw}h1{font-size:clamp(26px,4.7vw,46px);line-height:1.1;margin:.4em 0}
small{font-size:13px;letter-spacing:1px}svg{display:block;width:100%;height:auto}
aside{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}
article{background:white;flex:1;min-width:235px;padding:16px;border-top:4px solid}
b{display:block;font-size:25px;font-variant-numeric:tabular-nums}input{width:100%;accent-color:#162f3d}
label{font-weight:600}button{padding:5px 12px;border:1px solid #9ba9a9;background:white;border-radius:5px;cursor:pointer}
a{color:#00665e}footer{font-size:15px;color:#465963}article:first-child{color:#a84418}article:last-child{color:#006960}
</style>
<main><small>OBSERVER MINIMUM &nbsp; / &nbsp; 018 &nbsp; / &nbsp; QEMU</small>
<h1>When does the whole field pay off?</h1>
<p>One input, one question at a time. Compare the cumulative cost of two ways to keep every score. Each line uses its own baseline. Below 1.0 means the method costs less.</p>
<aside aria-live="polite"><article>Packed field vs. best direct<b id="a"></b><span id="pa"></span></article>
<article>Expanded scores vs. best partial<b id="b"></b><span id="pb"></span></article></aside>
<svg viewBox="0 0 920 334" role="img" aria-label="The packed field beats direct only at three questions. Expanded scores cost less than partial results from four questions onward.">
<g font-family="system-ui" font-size="16" fill="#45606b">GRID</g>
<polyline points="PACKED" fill="none" stroke="#b54b1e" stroke-width="4"/>
<polyline points="EXPANDED" fill="none" stroke="#00756b" stroke-width="4"/>
<g id="cursor"><line y1="15" y2="295" stroke="#152e39" stroke-dasharray="5 4"/>
<circle id="ca" r="6" fill="#b54b1e"/><circle id="cb" r="6" fill="#00756b"/></g></svg>
<label for="q">Questions answered &nbsp; <output id="num"></output></label>
<input type="range" id="q" min="1" max="64" value="4">
<div>Jump to &nbsp; <button>1</button> <button>3</button> <button>4</button> <button>28</button> <button>64</button></div>
<p>The expanded layout stores both signed scores in the order used by the question mask. It first beats the best partial cache on the pooled median at 4 questions. It clears the variation check in all eight workloads from 28 onward.</p>
<footer>Medians of 48 paired ratios with preparation, delivery, answer checks and one final integrity scan. Wins compare each method to all five other methods, including the other complete caches. <a href="REUSE.md">Report</a> &middot; <a href="REUSE_TABLES.md">Ledger</a></footer></main>
<script>
const rows=DATA;
const el=id=>document.getElementById(id);
function update(){
  const count=+el("q").value, [a,b,expanded,packed]=rows[count-1];
  el("num").textContent=count;
  el("cursor").setAttribute("transform","translate("+(70+820*(count-1)/63)+",0)");
  for(const [id,v,w] of [["a",a,packed],["b",b,expanded]]){
    el(id).textContent=(100*Math.abs(v-1)).toFixed(2)+"% "+(v<1?"less":"more")+" time";
    el("p"+id).textContent=w+" of 48 wins overall";
    el("c"+id).setAttribute("cy",15+(1.6-v)*280);
  }
}
el("q").oninput=update;
document.querySelectorAll("button").forEach(b=>b.onclick=()=>{el("q").value=b.textContent;update()});
update();
</script></html>
"""
def points(j):
    return ' '.join(f'{70+i*820/63:.2f},{15+(1.6-r[j])*280:.2f}' for i,r in enumerate(rows))
grid=''
for i in range(6):
    y=15+i*56
    color='#546268' if i==3 else '#c4d0d0'
    grid+=f'<path d="M70 {y}H890" stroke="{color}"/><text x="23" y="{y+6}">{1.6-i/5:.1f}</text>'
for q in [1,8,16,24,32,40,48,56,64]:
    grid+=f'<text text-anchor="middle" x="{70+(q-1)*820/63:.1f}" y="322">{q}</text>'
doc=page.replace('GRID',grid).replace('PACKED',points(0)).replace('EXPANDED',points(1)).replace('DATA',json.dumps(rows))
path=HERE/'reuse.html'
if sys.argv[1:]==['--write']:
    with path.open('x') as out:
        out.write(doc)
elif sys.argv[1:] or path.read_text()!=doc:
    raise SystemExit('chart mismatch')
