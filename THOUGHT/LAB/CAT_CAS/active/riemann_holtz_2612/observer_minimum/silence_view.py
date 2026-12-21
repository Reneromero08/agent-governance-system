"""Standalone view of the recorded observations and matched costs.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence_view.py
"""
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
DOC=HERE/'silence.html'
HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The price of silence</title>
<style>
*{box-sizing:border-box}body{background:#0e1721;color:#eaf1fa;font:16px/1.55 system-ui;margin:0}
main{max-width:860px;margin:auto;padding:clamp(14px,4vw,44px)}h1{font:500 clamp(30px,6vw,54px)/1.14 Georgia,serif;margin:12px 0}
small,caption{letter-spacing:.11em;color:#88dec7;font:600 12px/1.6 monospace;text-transform:uppercase}
a{color:#88dec7}p{color:#bed0e1}select{font:inherit;background:#1c3247;border:1px solid #56718a;color:inherit;padding:10px;max-width:100%;border-radius:7px}
label{display:block;font-size:14px;margin:18px 0 5px}#chart{margin-top:30px}header{display:flex;justify-content:space-between;gap:8px}
.track{height:15px;background:#1d3041;border-radius:3px;margin:6px 0 16px}.bar{height:100%;border-radius:3px}
#detail{min-height:65px;color:#fcd28a}table{width:100%;border-collapse:collapse;min-width:510px}td,th{padding:9px 5px;border-bottom:1px solid #334559;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child,caption{text-align:left}section{overflow:auto}strong{font-weight:550;color:#f6d089}
</style>
<main><small>Observer minimum &nbsp; / &nbsp; QEMU 028</small>
<h1>The price of silence</h1>
<p>Every test begins at one source. Is there a command sequence that can light the lamp? Choose how many internal states the dark device hides, or switch to devices with a real signal.</p>
<label for="band">Test group</label>
<select id="band"><option value="compact">1\u20137 states \xb7 silent</option><option value="aliases">8\u201316 states \xb7 silent</option><option value="overflow">17\u201320 states \xb7 silent</option><option value="positive">Light after 2\u20136 actions</option></select>
<div id="chart" aria-live="polite"></div><small>Mean guest ticks per decision \xb7 shorter is faster</small>
<p id="detail"></p>
<section><table><caption>Mean work per decision</caption><thead><tr><th>Method</th><th>Calls</th><th>Actions</th><th>Lamp reads</th><th>Comparisons</th></tr></thead><tbody id="body"></tbody></table></section>
<p>The endpoint sees only the final bit. The latch remembers any light along the path. Comparison adds the ability to check whether two paths reach exactly the same physical state. Recent first changes which remembered path gets compared first.</p>
<p>Each group includes 72 cases in two orders. The first three bars use the fastest direct implementation of each method within each seed and group. These choices were made after timing. Colors identify sensors. The scale resets with each group.</p>
<a href="SILENCE.md">Proof and full accounting</a> \xb7 <a href="silence_costs.json">Verified ledger</a>
</main>
<script>
const data=PAYLOAD, get=id=>document.getElementById(id);
const notes={compact:'Checking recurrence avoids most paths. Cold-start variation is large for these small devices.',aliases:'All lamps stay dark. The comparison sensor can prove that whole families of paths lead back to known states.',overflow:'The 16-path table fills. Every comparison method pays for partial exploration and then a full early-exit latch sweep. This is an implementation limit.',positive:'These devices do light up. Checking recent matches first reduces comparisons here, even though it lost on all three silent groups.'};
const names=['Endpoint','Path latch','Comparison','Recent first'],colors=['#95aacc','#89d8c8','#f9c878','#e6a7c5'];
const fmt=v=>v.toLocaleString('en-US',{maximumFractionDigits:1});
function render(){
 const group=get('band').value,items=data[group],top=Math.max(...items.map(a=>a[0]));
 get('chart').innerHTML=items.map(([t],i)=>'<header><span>'+names[i]+'</span><b>'+fmt(t)+'</b></header><div class="track"><div class="bar" style="width:'+100*t/top+'%;background:'+colors[i]+'"></div></div>').join('');
 get('body').innerHTML=items.map((a,i)=>'<tr><td>'+names[i]+'</td>'+a.slice(1).map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>').join('');
 get('detail').textContent=notes[group];
}
get('band').onchange=render;render();
</script></html>
"""


def document():
    data={}
    for family,records in json.loads((HERE/'silence_costs.json').read_text())['summary'].items():
        data[family]=[]
        for name in ('terminal','path','comparison','recent'):
            arms=[p['totals'][p['choice'].get(name,name)] for p in records]
            data[family].append([round(sum(a[k] for a in arms)/72,1)
                                 for k in ('ticks','reads','steps','lamps','comparisons')])
    return HTML.replace('PAYLOAD',json.dumps(data))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    if sys.argv[1:]:
        with DOC.open('x') as out:
            out.write(document())
    assert DOC.read_text()==document()
