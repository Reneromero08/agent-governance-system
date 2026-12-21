"""Inspect measured port translations and the first visibility boundary.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B overlap_view.py
"""
import json
import sys
import numpy as np
from overlap import BASE, experiments, make, expect


def example(row, e, o, order):
    probe = make(e, o, order)
    tags = probe.ask()
    words, i, j, hit = probe.ask(challenge=True)
    frames = dict(row['learned'])
    base = tuple(range(5))
    x = expect(words, dict.fromkeys(frames, base), tags, row['vectors'])
    raw = (x[i] == x[j]).all(axis=1)
    y = expect(words, frames, tags, row['vectors'])
    assert np.array_equal((y[i] == y[j]).all(axis=1), hit)
    samples = []
    for answer in (True, False):
        pick = np.flatnonzero((hit == answer) & (raw != hit))
        k = int(pick[0] if len(pick) else np.flatnonzero(hit == answer)[0])
        def explain(w):
            maps = [frames[tags[w[:a]][0]] for a in range(4)]
            return [w, [f.index(b) for f, b in zip(maps, w)], maps]
        samples.append(dict(paths=[explain(words[i[k]]), explain(words[j[k]])],
                            raw=bool(raw[k]), hit=bool(hit[k])))
    probe.recover()
    return [row['name'], row['ranks'][0], sum(row['raw_errors']), row['frames'],
            row['bill']['hops'], samples]


page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Local directions, shared places</title>
<style>
*{box-sizing:border-box}body{font:16px/1.52 system-ui;background:#0e1824;color:#f4f0e8;margin:0}
main{max-width:920px;margin:auto;padding:clamp(15px,4vw,42px)}h1,h2{font:normal clamp(32px,5vw,50px)/1.12 Georgia;margin:12px 0}
h2{font-size:28px}p{color:#c4d1dc}section{margin:26px 0;border-top:1px solid #385061;padding-top:9px}
small,strong{color:#86e5ce}label{display:inline-block;padding:6px 8px 6px 0}
select,button{font:inherit;background:#172c40;color:inherit;border:1px solid #718fa6;border-radius:7px;padding:7px;cursor:pointer}
input{accent-color:#86e5ce}article{border-radius:10px;background:#182a3b;padding:15px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
p b{color:#ffcd87}.word{display:flex;gap:8px;margin:8px 0 12px}
.word span{font:600 20px monospace;width:40px;text-align:center;padding:6px;background:#37526b;border-radius:7px}
.word em{font:14px system-ui;color:#bfcfdb}.word div{text-align:center;display:grid;gap:3px}
#verdict{border-left:3px solid #85e6ca;padding:3px 14px;margin:12px 0}
#vol{font-size:20px;color:#ffd28d}#bar{width:100%}#r{width:min(300px,70vw)}
</style><main><small>QUANTUM GEOMETRY / 013</small><h1>Local directions, shared places</h1>
<p>Each station names its exits. Can the observer translate those names by counting shared neighbors? Choose a control and compare two actual four-step routes from the fixed marker.</p>
<label>Control <select id="panel"><option>Two layers, 2D</option><option selected>Two layers, 3D</option>
<option>Two layers, 4D</option><option>Renamed 3D from 012</option><option>Short period, 3D</option></select></label>
<label><input type="checkbox" id="local" checked> Shuffle each station independently</label>
<label>Example <select id="sample"><option>Same destination</option><option>Different destinations</option></select></label>
<section><h2>Follow the two paths</h2>
<p>Top digits give local instructions. Colored digits translate each step into the marker's convention. In the tested model add the first and third steps and subtract the second and fourth. The digits name directions, not distances.</p>
<div id="paths" class="cols"></div><div id="verdict" aria-live="polite"></div>
<label>Inspect a step <select id="step"><option>A1</option><option>A2</option><option>A3</option><option>A4</option><option>B1</option><option>B2</option><option>B3</option><option>B4</option></select></label>
<div id="frame"></div><p id="cost"></p></section>
<section><h2>How far can a local fit reach?</h2>
<p>These two controls differ in how soon one direction wraps around. Both pass the local checks. Move the radius to compare the independent counts.</p>
<label>Radius <input id="r" type="range" min="1" max="16" value="7"></label>
<div id="vol" aria-live="polite"></div><svg id="bar" viewBox="0 0 640 90" role="img" aria-label="Reachable places in the two controls"></svg>
<p>None of the 15 anonymous networks sustained cubic growth. One earlier 3D control did, but its internal ring defeated this model of directions. All counts beyond six come from the independent graph audit.</p></section>
</main>
<script>
const data=DATA,vols=VOLUMES,$=id=>document.getElementById(id),fmt=x=>x.toLocaleString('en-US');
const colors=['#99d9ff','#96ebca','#ffd387','#efa4bc','#cbadff'];
function word(v,tint=false){
 return '<div class="word">'+v.map((a,i)=>'<div><span style="color:'+(tint?colors[a]:'#f4f0e8')+'">'+a+'</span></div>').join('')+'</div>'
}
function show(){
 const row=data[2*$('panel').selectedIndex+Number($('local').checked)], s=row[5][$('sample').selectedIndex];
 $('paths').innerHTML=s.paths.map(([u,v],i)=>'<article>Route '+(i?'B':'A')+' \xb7 local'+word(u)+'Marker directions'+word(v,true)+'</article>').join('');
 const ans=x=>x?'same':'different';
 $('verdict').innerHTML='Trust local digits &nbsp; '+ans(s.raw)+'<br>After alignment &nbsp; <strong>'+ans(s.hit)+'</strong><br>Marker reading &nbsp; '+ans(s.hit);
 const k=$('step').selectedIndex,a=s.paths[Math.floor(k/4)], j=k%4;
 $('frame').innerHTML='For marker directions 0, 1, 2, 3, 4 use these local ports'+word(a[2][j])+'Here local '+a[0][j]+' means marker direction '+a[1][j]+'.';
 $('cost').innerHTML='Recovered rank <b>'+row[1]+'</b> across '+row[3]+' stations. Trusting port names missed <b>'+fmt(row[2])+'</b> of 40,960 answers. Alignment missed <b>0</b>. Full test cost '+fmt(row[4])+' hops including retrieval.';
}
function chart(){
 const r=+$('r').value, vals=vols.map(x=>x[r]);
 $('vol').textContent=r+(r===1?' hop. Difference of ':' hops. Difference of ')+fmt(vals[0]-vals[1])+(vals[0]-vals[1]===1?' place.':' places.');
 $('bar').innerHTML=vals.map((x,j)=>'<rect x="0" y="'+(8+42*j)+'" height="27" width="'+(395*x/vals[0])+'" fill="'+colors[j]+'"/><text x="410" y="'+(29+42*j)+'" font-size="19" fill="white">Period '+(j?7:17)+' \xb7 '+fmt(x)+'</text>').join('')
}
for(const key of ['panel','local','sample','step'])$(key).onchange=show;
$('r').oninput=chart;show();chart()
</script></html>
"""
rows = json.loads((BASE/'overlap.json').read_text())
audit = json.loads((BASE/'overlap_audit.json').read_text())
examples = []
for row, (_, e, o, _, order) in zip(rows, experiments(), strict=True):
    if 'pairs' in row:
        examples.append(example(row, e, o, order))
volumes = [next(x['volumes'] for x in audit if x['name'] == name)
           for name in ['layer-3', 'short-period']]
out = BASE/'overlap.html'
text = page.replace('DATA', json.dumps(examples)).replace('VOLUMES', json.dumps(volumes))
if '--write' in sys.argv:
    out.write_text(text)
else:
    assert out.read_text() == text
    print('All examples verified and display reproduced')
