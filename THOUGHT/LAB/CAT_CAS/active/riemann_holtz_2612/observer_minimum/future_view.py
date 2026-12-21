"""Interactive replay of a common continuation from two measured paths.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future_view.py
"""
import json
import sys
from pathlib import Path
from future_cases import cases,run,witness

HERE=Path(__file__).resolve().parent
DOC=HERE/'future.html'
HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Do these states have the same future?</title>
<style>
*{box-sizing:border-box}body{background:#0c1722;color:#e7f3fc;font:16px/1.5 system-ui;margin:0}
main{max-width:820px;margin:auto;padding:clamp(14px,4vw,44px)}h1{font:500 clamp(30px,6vw,54px)/1.12 Georgia,serif;margin:10px 0}
small,caption{letter-spacing:.11em;color:#88dec7;font:600 12px/1.6 monospace;text-transform:uppercase}
a{color:#88dec7}p{color:#bed0e1}button,select{font:inherit;background:#1c3247;border:1px solid #56718a;color:inherit;padding:9px 14px;max-width:100%;border-radius:7px}
button{cursor:pointer}button:hover,button:focus-visible{border-color:#88dec7}button:disabled{opacity:.5;cursor:default}
label{display:block;font-size:14px;margin:16px 0 4px}#states,nav{display:flex;gap:8px;flex-wrap:wrap}
article{flex:1;background:#162737;border-radius:10px;padding:16px}article b{display:block;font-size:22px;margin:8px 0}
i{display:inline-block;border-radius:50%;width:16px;height:16px;vertical-align:-2px;background:#081018;box-shadow:0 0 0 1px #758293;margin-right:8px}
.on{background:#ffdb87;box-shadow:0 0 14px #ffcc6688}#path{overflow-wrap:anywhere}strong,#result{color:#ffdb87}
table{width:100%;border-collapse:collapse;min-width:470px}td,th{padding:8px 4px;border-bottom:1px solid #334559;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child,caption{text-align:left}section{overflow:auto;margin:25px 0 8px}
</style>
<main><small>Observer minimum &nbsp; / &nbsp; QEMU 029</small>
<h1>Same lamp, same future?</h1>
<p>Send both states the same command. Can you make their lamps disagree? A single difference settles it. Agreement needs a proof.</p>
<label for="pair">Measured starting pair</label>
<select id="pair"><option>Different states, seven behaviors</option><option>First difference after five commands</option><option>Different states, always dark</option><option>Two paths, one physical state</option><option>Beyond the promise, eight behaviors</option></select>
<p id="path"></p><div id="states" aria-live="polite"></div>
<p id="result"></p>
<nav><button>A</button><button>B</button><button>C</button><button>D</button><button id="reset">Reset</button><button id="show">Show shortest difference</button></nav>
<p id="reason"></p>
<section><table><caption>Cost of deciding the original pair</caption><thead><tr><th>Test</th><th>Ticks</th><th>Calls</th><th>Actions</th><th>Says equal</th></tr></thead><tbody id="cost"></tbody></table></section>
<p id="note"></p>
<p>State numbers are for inspection. The first three tests see only lamp or physical comparison bits. Only the last gets state IDs. QEMU ticks average two orders for this single case. The report uses every pair.</p>
<a href="FUTURE.md">Proof and full accounting</a> &middot; <a href="future_costs.json">Verified ledger</a>
</main>
<script>
const rows=PAYLOAD, get=id=>document.getElementById(id), letters=w=>w.map(a=>'ABCD'[a]).join('')||'(empty)';
let w=[];
function render(){
 const {g,b,start,paths,sep,arms,n,d}=rows[get('pair').selectedIndex];
 const hits=start.map(s=>w.reduce((v,a)=>g[v][a],s));
 get('path').textContent='Common continuation  '+letters(w);
 get('states').innerHTML=hits.map((v,j)=>'<article><small>From '+letters(paths[j])+'</small><b>State '+v+'</b><i class="'+(b[v]?'on':'')+'"></i>Lamp '+b[v]+'</article>').join('');
 get('result').textContent=b[hits[0]]!==b[hits[1]]?'Different lamps. This word separates the original pair.':hits[0]===hits[1]?'Same physical state now. All further steps agree from here.':'Different states. The lamps agree right now.';
 get('show').disabled=sep===null;
 get('reason').textContent=sep===null?'No separating word exists. Every reachable pair under shared commands has matching lamps.':'The shortest difference from the original pair takes '+sep.length+' commands.'+(n>7?' The five-step guarantee fails here.':'');
 get('cost').innerHTML=arms.map(([label,t,c,a,e])=>'<tr><td>'+label+'</td><td>'+t.toLocaleString('en-US')+'</td><td>'+c+'</td><td>'+a+'</td><td>'+(e?'Yes':'No')+'</td></tr>').join('');
 get('note').textContent='Seed 31991, case '+d+' / '+g.length+' physical states / '+n+(n===1?' future behavior.':' future behaviors.');
}
document.querySelectorAll('nav button').forEach((el,i)=>{if(i<4)el.onclick=()=>{w.push(i);render()}});
get('pair').onchange=get('reset').onclick=()=>{w=[];render()};
get('show').onclick=()=>{w=rows[get('pair').selectedIndex].sep.slice();render()};
render();
</script></html>
"""


def document():
    rows=[]
    ledger=json.loads((HERE/'future_costs.json').read_text())['panels']
    devices=list(cases(31991))
    for d in [12,40,24,2,60]:
        info=ledger[d]
        device=devices[d][0]
        g,b,p,q=device
        w=witness(device)
        assert info['device']==d and info['seed']==31991
        assert info['depth']==(-1 if w is None else len(w))
        assert info['depth']=={40:5,60:6}.get(d,-1)
        costs=[]
        for name,label in [('physical','Physical identity'),('closure','Direct closure'),
                           ('diversity','Lamp profiles'),('indexed','Indexed closure')]:
            a=info['arms'][name]
            costs.append([label,a['ticks'],a['reads'],a['steps'],a['answer']])
        rows.append(dict(g=g,b=b,start=[run(g,p),run(g,q)],paths=[p,q],sep=w,arms=costs,n=info['classes'],d=d))
    return HTML.replace('PAYLOAD',json.dumps(rows))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    if sys.argv[1:]:
        with DOC.open('x') as f:
            f.write(document())
    assert DOC.read_text()==document()
