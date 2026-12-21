"""Build a local interactive display of every recorded realization.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B singlet_view.py
"""
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'singlet.html'
HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One view survives</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1621;color:#edf4f9;font:16px/1.53 system-ui}
main{max-width:1020px;margin:auto;padding:clamp(14px,4vw,44px)}h1{font:500 clamp(32px,6vw,56px)/1.12 Georgia,serif;margin:12px 0}
p{color:#bdd0df}small{letter-spacing:.12em;color:#83dfcb;text-transform:uppercase;font:600 12px/1.5 monospace}
a,b{color:#87e1cc}strong{color:#ffca7a}button,select{background:#1a3044;color:inherit;border:1px solid #53758e;border-radius:6px;padding:9px;font:inherit;max-width:100%;cursor:pointer}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:9px;margin:15px 0}label{font-size:14px}
input{accent-color:#8ce1cc;flex:1;min-width:110px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
article{background:#122536;padding:12px;border-radius:10px;min-width:0}svg{width:100%;display:block;margin:auto;max-width:325px}
h2{font-size:16px;margin:3px 0 10px}.metric{font-size:14px;text-align:center;color:#c8dae9}
#context{min-height:52px}#bar{height:14px;border-radius:4px;background:#304459;margin:8px 0;position:relative}
#fill{height:100%;border-radius:4px;background:#84e2cd}#tick{position:absolute;left:66.6667%;top:-4px;height:22px;border-left:3px solid #ffca7a}
#score{font-size:20px}#desc{border-left:3px solid #84e2cd;padding-left:14px}
button:focus-visible,select:focus-visible{outline:2px solid #ffca7a}
@media(max-width:670px){.grid{grid-template-columns:1fr 1fr}article:last-child{grid-column:1/-1}article{padding:8px}h2{font-size:14px}}
</style>
<main><small>Observer geometry &nbsp; / &nbsp; Polarization</small>
<h1>One view survives</h1>
<p>Turn the entanglement off. Each site still gives a 50/50 result in every basis. The Z map stays exactly the same. Watch what happens to the other two maps and the links.</p>
<nav><label for="size">Modes</label><select id="size"><option>4</option><option selected>6</option><option>8</option><option>10</option></select><label for="state">State</label><select id="state"></select></nav>
<p id="context"></p>
<nav><button id="off">Dephase fully</button><input type="range" id="mix" min="0" max="100" value="100" aria-label="Coherent fraction"><button id="on">Restore original</button><b id="fraction"></b></nav>
<div class="grid">
<article><h2>Z distance map</h2><svg viewBox="0 0 260 260" id="z" role="img" aria-label="Distances in the retained basis"></svg><div class="metric" id="zv"></div></article>
<article><h2>X and Y distance maps</h2><svg viewBox="0 0 260 260" id="x" role="img" aria-label="Distances in the other two bases"></svg><div class="metric" id="xv"></div></article>
<article><h2>Entangled pairs</h2><svg viewBox="0 0 260 260" id="graph" role="img" aria-label="Pair entanglement links"></svg><div class="metric" id="links"></div></article>
</div>
<p>Both matrices use the same mode order. <b>Mint</b> means closer than independent modes. <strong>Gold</strong> means farther. Hover over a cell for its distance. The circle only arranges the labels. Gold links also violate the rotated Bell test.</p>
<small>Combined variance of the three totals</small>
<div id="bar"><div id="fill"></div><div id="tick"></div></div>
<div id="score" aria-live="polite"></div>
<p id="desc"></p>
<h2>Does the shape close?</h2>
<p>Use each mode as a unit normal to a plane. Keep the region inside all the planes. These diagrams show two of the distances left to the planes, in units of the number of modes. Every point in a shaded region is possible.</p>
<div class="grid"><article><h2>Z</h2><svg id="sz" viewBox="0 0 210 170" role="img" aria-label="Allowed Z slack values"></svg><div class="metric" id="zlabel"></div></article>
<article><h2>X</h2><svg id="sx" viewBox="0 0 210 170" role="img" aria-label="Allowed X slack values"></svg><div class="metric" id="xlabel"></div></article>
<article><h2>Y</h2><svg id="sy" viewBox="0 0 210 170" role="img" aria-label="Allowed Y slack values"></svg><div class="metric" id="ylabel"></div></article></div>
<p>In a closed view, the distances to all the planes sum to a fixed value. At four modes the enclosed solid is a tetrahedron. Any loss of coherence in this particular mixture opens an extra direction in X and Y. The abrupt change assumes exact data. The variance above changes continuously.</p>
<p>This slider mixes the original state with its Z-dephased version. The percentage is a mixing weight. A different choice of axes or a different quantum state can give a different result.</p>
<a href="ENTANGLEMENT.md">Read the proof and controls</a> &nbsp; <a href="singlet.json">Exact records</a>
</main>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id), fmt=x=>Number(x.toFixed(3));
function chart(C,f){
 const w=236/C.length;
 return C.map((row,i)=>row.map((x,j)=>{
   const c=i===j?1:f*x, distance=Math.sqrt(2-2*c);
   const light=c>0?'#87e1cc':'#ffca7a';
   return '<rect x="'+(12+j*w)+'" y="'+(12+i*w)+'" width="'+(w-1.3)+'" height="'+(w-1.3)+'" rx="2" fill="'+(i===j?'#08131f':light)+'" opacity="'+(i===j?1:.08+.92*Math.sqrt(Math.abs(c)))+'"><title>Modes '+(i+1)+' and '+(j+1)+' / distance '+fmt(distance)+'</title></rect>';
 }).join('')).join('');
}
function render(){
 const n=+el('size').value, t=el('mix').value/100, [seed,C]=data[n][+el('state').value];
 el('fraction').textContent=Math.round(100*t)+'% original';
 el('context').textContent=+el('state').value===0?'Structured control. A balanced input supplies two groups. The projection treats every site alike.':+el('state').value===1?'Symmetric mixture. All pairs have the same distance, even before dephasing.':'Draw '+seed+'. No positions, pair list or target shape were supplied.';
 el('z').innerHTML=chart(C,1);el('x').innerHTML=chart(C,t);
 const p=C.map((_,i)=>[130+101*Math.sin(i*2*Math.PI/n),130-101*Math.cos(i*2*Math.PI/n)]);
 let lines='',labels='',count=0,bell=0;
 p.forEach(([x,y],i)=>{
   labels+='<circle cx="'+x+'" cy="'+y+'" r="14" fill="#e2eef6"/><text x="'+x+'" y="'+(y+5)+'" text-anchor="middle" font-size="14" fill="#112233">'+(i+1)+'</text>';
   for(let j=0;j<i;j++){
     const c=C[i][j], neg=Math.max(0,(2*t*Math.abs(c)-1-c)/4);
     if(neg<=1e-12) continue;
     const violates=Math.SQRT2*(1+t)*Math.abs(c)>2+1e-12;
     count++;bell+=+violates;
     lines+='<line x1="'+x+'" y1="'+y+'" x2="'+p[j][0]+'" y2="'+p[j][1]+'" stroke="'+(violates?'#ffca7a':'#87e1cc')+'" stroke-width="'+(1.5+10*neg)+'"><title>Negativity '+fmt(neg)+'</title></line>';
   }
 });
 el('graph').innerHTML=lines+labels;el('links').textContent=count+' entangled / '+bell+' Bell violations';
 el('zv').textContent='Total variance 0';el('xv').textContent='Variance per axis '+fmt(n*(1-t));
 el('fill').style.width=100*(2/3)*(1-t)+'%';
 el('score').textContent=fmt(2*n*(1-t))+' measured in the model / '+(2*n)+' minimum for separable qubits';
 el('desc').textContent=!t?'Fully separable. A lottery over balanced bit strings preserves the entire Z map. X and Y now have uniform off-diagonal distances.':count?'Entanglement is required. The sum is below the gold mark, and some individual pairs are entangled.':'Entanglement is still required. No pair is entangled, yet the joint state beats the separable bound.';
 for(const key of ['z','x','y']){
   const bounded=key==='z'||t===1;
   const region=bounded?'<path d="M32 138V28L142 138Z" fill="#87e1cc" fill-opacity=".36" stroke="#87e1cc" stroke-width="2"/>':'<path d="M32 138V6H194V138Z" fill="#ffca7a" fill-opacity=".18"/><path d="M76 110V12m-7 8 7-8 7 8 M76 110H186m-8-7 8 7-8 7" stroke="#ffca7a" fill="none" stroke-width="2"/>';
   el('s'+key).innerHTML=region+'<path d="M32 6V138H194" fill="none" stroke="#bed0e1"/><g font-size="12" fill="#bed0e1"><text x="8" y="32">1</text><text x="139" y="156">1</text><text x="16" y="154">0</text></g>';
   el(key+'label').textContent=bounded?'Closed in '+(n-1)+' dimensions':'Unbounded in '+n+' dimensions';
 }
 return [count,bell];
}
function choose(){
 const rows=data[el('size').value];
 el('state').innerHTML=rows.map(([s],i)=>'<option value="'+i+'">'+(i===0?'Balanced string':i===1?'Symmetric mixture':'Draw '+s)+'</option>').join('');
 el('state').value=0;render();
}
el('on').onclick=()=>{el('mix').value=100;render()};el('off').onclick=()=>{el('mix').value=0;render()};
el('size').onchange=choose;el('state').onchange=el('mix').oninput=render;choose();
</script></html>
"""


def document():
    rows={}
    for n,g in json.loads((HERE/'singlet.json').read_text())['sizes'].items():
        rows[n]=[[s['seed'],[[v/s['denominator'] for v in r] for r in s['correlation_numerators']]]
                 for s in (g['structured'],g['uniform'],*g['draws'])]
    return HTML.replace('PAYLOAD',json.dumps(rows,separators=(',',':')))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    if sys.argv[1:]:
        with OUT.open('x') as f:
            f.write(document())
    assert OUT.read_text()==document()
