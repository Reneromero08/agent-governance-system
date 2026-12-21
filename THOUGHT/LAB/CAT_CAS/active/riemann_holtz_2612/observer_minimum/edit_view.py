"""Offline illustration from exact measured pairs, outside timing.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit_view.py
"""
from pathlib import Path
import json
import sys
from edit_cases import cases

HERE=Path(__file__).resolve().parent
DOC=HERE/'edit.html'
HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The moving edge of a diff</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1722;color:#ebf3fa;font:16px/1.5 system-ui}
main{max-width:940px;margin:auto;padding:clamp(14px,4vw,42px)}h1{font:500 clamp(32px,6vw,52px)/1.1 Georgia,serif;margin:14px 0}
small{color:#83e1cd;text-transform:uppercase;letter-spacing:.13em;font:600 12px monospace}
select,button{background:#1a3044;color:inherit;padding:8px 12px;border:1px solid #577594;border-radius:6px;max-width:100%;font:inherit}
button{cursor:pointer}nav{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0;align-items:center}
input{accent-color:#82e7d5;min-width:120px;flex:1}pre{background:#142639;border-radius:8px;overflow:auto;padding:14px;font:15px/1.8 monospace}
svg{display:block;min-width:610px;width:100%}section{overflow-x:auto}p{color:#bdcddd}b,a{color:#86e1cd}
#readout{display:block;color:#ffda8d;font-size:19px;min-height:56px}label{display:block;margin:16px 0 5px}
</style>
<main><small>QEMU 030 &nbsp; / &nbsp; Final readout</small>
<h1>The moving edge of a diff</h1>
<p>Each new byte moves the staircase. A rise marks the earliest position where one more byte can be kept in order. Only the last staircase needs to be counted.</p>
<label for="example">Measured line pair</label><select id="example"><option>Remove a parameter</option><option>Rename a function</option><option>Change a variable name</option><option>Repeated characters</option></select>
<pre id="text"></pre>
<nav><button id="play">Play</button><button id="back">Reset</button><input aria-label="Rows processed" type="range" id="pos" min="0" value="0"><button id="end">Finish</button></nav>
<small id="status"></small>
<section><svg id="plot" viewBox="0 0 850 265" role="img" aria-label="Staircase of prefix alignment lengths"></svg></section>
<p><b>Mint</b> shows the current boundary. The dashed line shows its previous position. Gold letters match the incoming byte. A dot stands for a space. The example runs from the axis line to the stream line.</p>
<output id="readout"></output>
<p id="cost"></p><p>This is an offline reconstruction. The measured solver made no intermediate score decisions. Single-case timings include first-use effects.</p>
<a href="EDIT.md">Full comparison and proof</a>
</main>
<script>
const samples=PAYLOAD, get=id=>document.getElementById(id), pos=get('pos');
let timer;
function stop(){clearInterval(timer);timer=null;get('play').textContent='Play'}
function render(){
 const [a,b,answer,t,caseId]=samples[get('example').selectedIndex];
 const j=+pos.value;
 let v=-1n,old=v;
 for(let i=0;i<j;i++){
   let mask=0n;
   for(let k=0;k<a.length;k++) if(a[k]===b[i])mask|=1n<<BigInt(k);
   old=v;v=(v+(v&mask))|(v&~mask);
 }
 const dx=810/a.length,dy=208/Math.min(a.length,b.length);
 function line(z,style){
   let y=226,d='M20 226';
   for(let k=0;k<a.length;k++){
     d+=' H'+(20+dx*(k+0.5));
     if(!(z&(1n<<BigInt(k)))){y-=dy;d+=' V'+y}
   }
   return '<path d="'+d+' H830" fill="none" '+style+'/>';
 }
 get('text').textContent='Axis    '+a+'\\nStream  '+b.slice(0,j)+'|'+b.slice(j);
 get('status').textContent='Row '+j+' / '+b.length+(j?'    incoming '+(b[j-1]===' '?'space':b[j-1]):'');
 const svg=get('plot');
 svg.innerHTML='<rect x="20" y="12" width="810" height="216" fill="#152638"/>'+
  line(old,'stroke="#94a6be" stroke-dasharray="5 4" stroke-width="2"')+
  line(v,'stroke="#86e1cd" stroke-width="3"');
 for(let k=0;k<a.length;k++){
   const el=document.createElementNS('http://www.w3.org/2000/svg','text');
   el.setAttribute('x',20+dx*(k+0.5));el.setAttribute('y',250);el.setAttribute('text-anchor','middle');
   el.setAttribute('font-family','monospace');el.setAttribute('font-size',Math.min(20,dx));
   el.setAttribute('fill',a[k]===b[j-1]?'#ffcc72':'#b8ccdd');
   el.textContent=a[k]===' '?'\u00b7':a[k];svg.appendChild(el);
 }
 let result='Readout pending';
 if(j===b.length){
   let n=0;
   for(let i=0;i<a.length;i++)if(!(v&(1n<<BigInt(i))))n++;
   if(a.length+b.length-2*n!==answer)throw Error('Replay mismatch');
   result='Keep '+n+' bytes in order. Delete '+(a.length-n)+' and insert '+(b.length-n)+'. Total cost '+answer+'.';
   stop();
 }
 get('readout').textContent=result;
 get('cost').textContent='Seed 33701, case '+caseId+'. Boundary solver used '+t.toLocaleString('en-US')+' guest ticks averaged over both orders.';
}
function start(){stop();pos.max=samples[get('example').selectedIndex][1].length;pos.value=0;render()}
get('example').onchange=get('back').onclick=start;
pos.oninput=()=>{stop();render()};
get('end').onclick=()=>{pos.value=pos.max;render()};
get('play').onclick=()=>{
 if(timer){stop();return}
 if(+pos.value===+pos.max)start();
 get('play').textContent='Pause';timer=setInterval(()=>{pos.value=+pos.value+1;render()},220);
};
start();
</script></html>
"""


def document():
    pairs=list(cases(33701))
    data=json.loads((HERE/'edit_costs.json').read_text())['panels']
    viewer=[]
    for i in (1,4,14,64):
        a,b=pairs[i]
        if len(a)*((len(b)+31)//32)<len(b)*((len(a)+31)//32):
            a,b=b,a
        entry=data[i]
        assert entry['device']==i and entry['seed']==33701
        viewer.append([a.decode('ascii'),b.decode('ascii'),entry['distance'],entry['arms']['field']['ticks'],i])
    return HTML.replace('PAYLOAD',json.dumps(viewer).replace('<',r'\u003c'))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    if sys.argv[1:]:
        with DOC.open('x') as f:
            f.write(document())
    assert DOC.read_text()==document()
