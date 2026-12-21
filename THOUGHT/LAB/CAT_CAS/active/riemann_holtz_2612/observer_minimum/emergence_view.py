"""Replay the joint emergence ledger without fitting a new model.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B emergence_view.py
"""
import json
from pathlib import Path

base = Path(__file__).parent
rows = json.loads((base/'emergence.json').read_text())
assert len(rows) == 18
for i in range(0, 18, 2):
    assert dict(rows[i], seed=282252) == rows[i+1]

page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Who received the signal?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1d27;color:#f8f1dd;font:17px/1.55 system-ui}
main{max-width:930px;margin:auto;padding:clamp(16px,4vw,42px)}
h1,h2{font:normal clamp(33px,6vw,58px)/1.1 Georgia;margin:14px 0}h2{font-size:27px}
p{color:#cddbe1}small,strong,a{color:#80e4d1}b{font-size:23px;color:#ffca85;display:block}
section{border-top:1px solid #415664;margin-top:24px;padding-top:8px}
label{display:inline-block;margin:4px 15px 8px 0}
select{font:inherit;color:#fff;background:#213f50;border:1px solid #789bb1;padding:6px;border-radius:6px}
input{accent-color:#80e4d1;width:18px;height:18px;vertical-align:middle}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:10px;margin-top:10px}
article{border-radius:10px;padding:15px;background:#193546}#result{border:1px solid #80e4d1}
</style><main><small>FOUNDATIONAL PHYSICS &nbsp; / &nbsp; 03 OF 03 &nbsp; / &nbsp; STOPPED</small>
<h1>Who received the signal?</h1>
<p>One reversible clock. One intervention. Two definitions of the receiver can agree on the entire calibration and still tell different stories about what happened next.</p>
<label>Clock <select id="field"><option>Real 32</option><option selected>Complex 32</option><option>Complex 243</option></select></label>
<label>Receiver B <select id="choice"><option>Definition I</option><option selected>Definition II</option><option id="third">Definition III</option></select></label>
<label><input id="flip" type="checkbox" checked> Flip A at tick 2</label>
<div class="grid" aria-live="polite">
<article>Tick 2 &middot; event zero<b>A = 0, B = 0</b>Clock slot 2</article>
<article>Immediately after<b id="after"></b><span id="slot"></span></article>
<article id="result">Tick 3 &middot; receiver<b id="next"></b><span id="arrival"></span></article></div>
<p id="count"></p>
<p>Change B while leaving the flip on. The clock still visits exactly the same slot. What changes is which slots count as a particular symbol of B. Turn the flip off and every definition agrees again.</p>
<section><h2>How much did the records determine?</h2>
<p id="scope"></p><div class="grid"><article>Random evolution<b id="random"></b></article>
<article>Periodic, generic launch<b id="periodic"></b></article><article>Timed clock launch<b>100%</b></article></div>
<p>Best one-tick binary accuracy on the first two events, with equal prior odds and an exactly blank start. Only the timed clocks pass the exact three-tick test.</p></section>
<section><h2>Where did coherence matter?</h2>
<label>Sign change <select id="when"><option>None</option><option>While blank</option><option selected>At tick 2</option></select></label>
<div class="grid"><article>Coherent return<b id="pure"></b></article><article>Incoherent return<b id="mixed"></b></article></div>
<p>Return to the original two-event superposition after one period. This global interference test uses a sign change, a different operation from the symbol flip above.</p>
<p>For an equal superposition of all events, the flip setting above gives B the following next-symbol probabilities. Dephasing into a separable mixture gives the same probabilities.</p>
<b id="distribution"></b></section>
<p>Two basis presentations per case. Conditional record definitions only. No spatial dimension inferred.</p>
<a href="JOINT_RESULT.md">Proof and limits</a> &nbsp; <a href="emergence.json">Full ledger</a>
</main><script>
const data=LEDGER;
const el=id=>document.getElementById(id);
const pct=x=>Number((x*100).toFixed(2))+'%';
function render(){
 const index=el('field').selectedIndex*3, r=data[index+2], j=r.joint;
 const choice=el('choice'), q=r.events, flip=Number(el('flip').checked);
 el('third').disabled=el('third').hidden=q===2;
 if(choice.selectedIndex>=q)choice.selectedIndex=1;
 const s=choice.selectedIndex, w=j.knockout[s], b=flip?w.next_symbol:0;
 el('after').textContent='A = '+flip+', B = 0';
 el('slot').textContent='Clock slot '+(flip?j.pulse_slot:2);
 el('next').textContent='B = '+b;
 el('arrival').textContent='Slot '+(flip?j.pulse_slot+1:3)+(b?' / changed':' / unchanged');
 el('count').textContent='With the flip on, '+j.counts[s]+' of '+j.free_columns+' free column choices give B = '+s+'. These counts describe allowed assignments, not physical odds.';
 el('scope').textContent='The three fitted ticks plus the blank fix '+(r.D-r.free)+' of '+r.D+' directions. A readout designed for the longest exact run could last '+r.lifetime+' ticks. A readout fitted only to three ticks can already fail at tick four.';
 el('random').textContent=pct(data[index].binary_opt);
 el('periodic').textContent=pct(data[index+1].binary_opt);
 const ret=r.phase.return_tests[el('when').selectedIndex];
 el('pure').textContent=pct(ret[0]);el('mixed').textContent=pct(ret[1]);
 el('distribution').textContent=w.pulse_off_on[flip].map((p,i)=>i+' = '+pct(p)).join('   /   ');
}
for(const id of ['field','choice','flip','when'])el(id).onchange=render;
render();
</script></html>
""".replace('LEDGER', json.dumps(rows[::2], separators=(',', ':')))
out = base/'emergence.html'
if out.exists():
    assert out.read_text() == page
else:
    with out.open('x') as f:
        f.write(page)
print('Interactive replay matches ledger')
