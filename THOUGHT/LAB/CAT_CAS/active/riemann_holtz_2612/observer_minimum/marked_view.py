"""Interactive replay of fixed route traces and effort.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B marked_view.py
"""
from itertools import product
import json
import math
import sys
import numpy as np
from marked_check import Station, listen, rooted_pair
from marked import BASE, decode, pass_count

words = [(i, j) for i, j in product(range(3), repeat=2) if i != j]
traces = [[listen(Station(rooted_pair(flag), 0), w, words)[1:] for w in words]
          for flag in (False, True)]
modes = []
for row in json.loads((BASE/'marked.json').read_text())['cases']:
    counts = np.array(row['counts'])
    options = []
    for i in [2, 3]:
        hits = counts[:, :, [2, 3, 6, 7] if i == 2 else [3, 7]].sum(2)
        p = row['rows'][4]['remote'+str(i)]
        options.append(dict(slopes=row['one' if i == 2 else 'slopes'][:4],
                            trials=math.ceil(math.log(.05)/math.log1p(-p)),
                            mean=p*10**6,
                            resolved=int(np.sum(np.all(hits[:, 1:] > 0, axis=1))),
                            passes=pass_count(decode(hits, i), 3)))
    modes.append([row['name'], options])

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One marker, two echoes</title>
<style>
*{box-sizing:border-box}body{background:#101823;color:#f7f1df;margin:0;font:16px/1.55 system-ui}
main{max-width:860px;margin:auto;padding:4vw}h1,h2{font:normal clamp(32px,5vw,54px)/1.2 Georgia;margin:8px 0}h2{font-size:30px}
p{color:#c0cfdf}section{border-top:1px solid #405161;margin-top:30px;padding-top:20px}
button,select{padding:10px 14px;border:1px solid #6d8ba1;border-radius:6px;background:#192b3c;color:#fff;font:inherit;cursor:pointer;margin:3px}
button[aria-pressed=true]{background:#83e2cd;color:#0a2031}strong,small{color:#83e2cd}small{letter-spacing:2px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
article{background:#1c2b3d;padding:14px;border-radius:8px}b{display:block;color:#ffcc82;font-size:20px}
.trace{font:22px monospace;letter-spacing:.18em;color:#83e2cd;margin:12px 0}
svg{width:100%;display:block}label{display:inline-block}#scale{font-variant-numeric:tabular-nums}
</style><main><small>QUANTUM GEOMETRY / 011</small>
<h1>Leave a marker. Listen again.</h1>
<p>Two networks give the same unmarked echoes forever. Pick a two-hop route to place one marker.
The observer then checks all six routes and comes home after each. Each filled circle means that route found the marker.</p>
<div id="buttons"></div><label><input type="checkbox" id="off"> Disable the marker signal</label>
<div id="traces" class="grid" aria-live="polite"></div>
<p id="note"></p>
<section><h2>Does the echo scale like three?</h2>
<p>Now each placement and query follows a fresh random walk. Select a network and how many queries must find the same marker. A near-three result requires the last three points inside the shaded band.</p>
<label>Network <select id="case"></select></label>
<label>Queries <select id="mode"><option value="0">One</option><option value="1" selected>Two</option></select></label>
<div id="scale" aria-live="polite"></div>
<p>These are ideal probabilities. The cost below uses only remote hits at 512 ticks outward. A single hit cannot measure a slope. The surveys spend a million placements at each of five scales and include home coincidences.</p>
<div id="cost" class="grid"></div><p id="noise"></p>
<p>Anonymous networks have no supplied layout. Calibrations and weighted trees have known growth laws. Retracing and marker removal are included in travel. Local work and storage are itemized in MARK.md.</p></section></main>
<script>
const data=PANELS, raw=TRACES, labels=['01','02','10','12','20','21'];
const $=x=>document.getElementById(x), fmt=x=>x.toLocaleString('en-US');
function mark(k){
 $('buttons').innerHTML=labels.map((w,i)=>'<button aria-pressed="'+(k===i)+'" onclick="mark('+i+')">'+w+'</button>').join('');
 const off=$('off').checked;
 $('traces').innerHTML=raw.map((arr,i)=>{
 const v=arr[k].map(b=>off?0:b);
 return '<article>Network '+(i?'B':'A')+'<div class="trace">'+v.map(b=>b?'&#9679;':'&#9675;').join('')+'</div><b>'+v.reduce((a,b)=>a+b)+' hits</b></article>'}).join('');
 $('note').textContent=(off?'Both traces fall silent.':'A gives one or three hits. B always gives two.')+' Each scan takes 32 travel ticks, including removal.';
 $('off').onchange=()=>mark(k);
}
function show(){
 const i=+$('mode').value,r=data[+$('case').value][1][i], d=r.slopes;
 const top=Math.max(4,Math.ceil(Math.max(...d))), y=v=>185-162*v/top;
 let svg='<svg viewBox="0 0 640 225" role="img" aria-label="Scaling exponent by doubling interval"><rect x="0" width="640" y="'+y(3.25)+'" height="'+(y(2.75)-y(3.25))+'" fill="#265655"/>';
 svg+='<polyline fill="none" stroke="#83e2cd" stroke-width="2" points="'+d.map((v,j)=>(80+160*j)+','+y(v)).join(' ')+'"/>';
 d.forEach((v,j)=>{let x=80+160*j;svg+='<circle cx="'+x+'" cy="'+y(v)+'" r="5" fill="#ffcc82"/><g text-anchor="middle" fill="white" font-size="16"><text x="'+x+'" y="'+(y(v)-10)+'">'+v.toFixed(3)+'</text><text x="'+x+'" y="215">'+(32<<j)+' to '+(64<<j)+'</text></g>'});
 $('scale').innerHTML=svg+'</svg><strong>'+(d.slice(1).every(v=>Math.abs(v-3)<=.25)?'Pass':'Miss')+'</strong> for three under the diffusion assumption.';
 $('cost').innerHTML=[['Hits per million',r.mean.toPrecision(3)],['Placements for 95% chance of a hit',fmt(r.trials)],['Travel ticks for that chance',fmt(r.trials*512*(6+2*i))]].map(a=>'<article>'+a[0]+'<b>'+a[1]+'</b></article>').join('');
 $('noise').textContent=r.resolved+' of 64 surveys had hits at every required scale. '+r.passes+' of 64 passed for three.';
}
$('case').innerHTML=data.map((z,j)=>'<option value="'+j+'">'+z[0].replace('cal-','Calibration ').replace('tree-','Weighted tree ')+'</option>').join('');
$('case').value=10;$('case').onchange=show;$('mode').onchange=show;mark(0);show();
</script></html>
"""
out = BASE/'marked.html'
text = page.replace('PANELS', json.dumps(modes)).replace('TRACES', json.dumps(traces))
if '--write' in sys.argv:
    out.write_text(text)
elif out.read_text() != text:
    raise SystemExit('Display mismatch')
else:
    print('Display matches traces and ledger')
