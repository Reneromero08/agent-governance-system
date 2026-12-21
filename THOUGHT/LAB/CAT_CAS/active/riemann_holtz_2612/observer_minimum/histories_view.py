"""Local replay of the frozen all-history calculation.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B histories_view.py
"""
import json
from pathlib import Path

base = Path(__file__).parent
rows = json.loads((base/'histories.json').read_text())
assert len(rows) == 12
for i in range(0,12,2):
    assert dict(rows[i],seed=39042)==rows[i+1]
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two readings of one clock</title>
<style>
*{box-sizing:border-box}body{background:#0d1d25;color:#f7efdf;margin:0;font:16px/1.5 system-ui}
main{max-width:1024px;margin:auto;padding:clamp(14px,4vw,42px)}
h1,h2{font:normal clamp(32px,5vw,54px)/1.08 Georgia;margin:16px 0}
h2{font-size:26px}p{color:#c2d2da}a,small,b{color:#87e0cc}
select,button{font:inherit;color:inherit;background:#1d3846;border:1px solid #567888;padding:5px 10px;border-radius:5px}
label{margin:6px 14px 6px 0;display:inline-block}input{width:min(38vw,233px);accent-color:#87e0cc;vertical-align:middle}
article{padding:16px;background:#162f3b;border-radius:12px;min-width:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:14px;margin-top:16px}
code{font:clamp(13px,3.3vw,18px)/1.7 monospace;overflow-wrap:anywhere}
mark{color:#10242f;background:#ffc68a;border-radius:2px}
strong{display:block;font-size:24px;color:#ffc68a}
.bars{height:76px;display:flex;align-items:flex-end;gap:3px;border-bottom:1px solid #5a727d;margin:10px 0}
i{flex:1;background:#6bbfae;min-height:2px}i.now{background:#ffc68a}
section{margin-top:24px;border-top:1px solid #466272}
</style><main>
<small>ALL HISTORIES &nbsp; / &nbsp; THREE ROUNDS COMPLETE</small>
<h1>Two readings of one clock</h1>
<p>Keep the motion fixed. Each reading eventually identifies every position, and the next B always copies the current A. Do they agree on when B makes a visible difference to A?</p>
<label>System <select id="system"><option>Real 8</option><option selected>Complex 8</option><option>Complex 27</option></select></label>
<label>Start at slot <input type="range" min="0" value="0" id="start"><b id="slot"></b></label>
<br><label>Read <input type="range" min="1" value="3" id="length"><b id="span"></b> symbols</label>
<label>Delay <input type="range" min="1" value="1" id="delay"><b id="tick"></b> ticks</label>
<div class="grid" aria-live="polite"><article id="left"></article><article id="right"></article></div>
<p>The highlighted symbols come from the chosen starting slot, wrapping around at the end. The bars use every slot. They show the largest change in the distribution of future A when B is exchanged at fixed A, averaging equally over the remaining positions in each group. Gold marks the selected delay. Zero average change can hide individual responses.</p>
<section><h2>What happens on the first tick?</h2>
<p id="demo"></p>
<p>The two descriptions use different physical groupings for A and B. They agree on the underlying clock and all primitive return tests. They make different predictions for their own symbol exchanges.</p></section>
<section><h2>What can a return probe see?</h2>
<p id="rank"></p><p id="knockout"></p></section>
<a href="HISTORIES_RESULT.md">Proof and limits</a> &nbsp; <a href="histories.json">Ledger</a></main>
<script>
const rows=DATA, el=id=>document.getElementById(id);
function render(){
 const k=el('system').selectedIndex*2, clock=rows[k+1], d=clock.D, q=Math.round(Math.cbrt(d));
 for(const id of ['start','length','delay']){
   const e=el(id);e.max=id==='start'?d-1:d;e.value=Math.min(+e.value,+e.max);
 }
 const s=+el('start').value,n=+el('length').value,t=+el('delay').value;
 el('slot').textContent=s;el('span').textContent=n;el('tick').textContent=t;
 const letters=w=>Array.from(w,(c,i)=>(i-s+d)%d<n?'<mark>'+c+'</mark>':c).join('');
 const demo=[];
 clock.clock.readings.forEach((r,i)=>{
   const f=r.reverse,w=f.at_one, y=f.numerators[t-1];
   const classes=new Set(Array.from(r.B,(_,j)=>(r.B+r.B).slice(j,j+n))).size;
   const bars=f.numerators.map((m,j)=>'<i class="'+(j+1===t?'now':'')+'" style="height:'+100*m/q+'%" title="Tick '+(j+1)+' / '+m+' of '+q+'"></i>').join('');
   el(i?'right':'left').innerHTML='<small>READING '+(i?'II':'I')+'</small><br><code>A '+letters(r.A)+'<br>B '+letters(r.B)+'</code>'+
   '<strong>'+classes+' of '+d+' distinct histories</strong>All slots identified after '+r.prefix+' symbols.'+
   '<div class="bars">'+bars+'</div><b>Delay '+t+' &middot; gap '+y+'/'+q+'</b><br>First average response at tick '+f.first+
   '<br>Individual changes at this delay: '+f.changed_fixed_residual[t-1];
   demo.push('Reading '+(i?'II':'I')+' holds A = '+w.held+' and compares B = '+w.compare.join(' and ')+'. The counts for next A are ['+w.counts[0].join(', ')+'] versus ['+w.counts[1].join(', ')+'].');
 });
 el('demo').textContent=demo.join(' ');
 const g=rows[k].ranks, c=clock.ranks;
 el('rank').textContent='For the generic step, waiting and testing once spans '+g.wait_then_return+' effect directions including identity. Repeated tests span all '+g.all_measurements+'. In the clock they span only '+c.closure[0]+', leaving '+c.invisible+' directions invisible.';
 el('knockout').textContent='A coherent preparation and a separable mixture give identical clock histories. A separate global coherence test accepts them with probabilities 1 and 1/'+q+'.';
}
for(const id of ['system','start','length','delay'])el(id).oninput=render;
render();
</script></html>
""".replace('DATA',json.dumps(rows[::2],separators=(',',':')))
out = base/'histories.html'
if out.exists():
    assert out.read_text()==html
else:
    with out.open('x') as f:
        f.write(html)
print('History replay matches ledger')
