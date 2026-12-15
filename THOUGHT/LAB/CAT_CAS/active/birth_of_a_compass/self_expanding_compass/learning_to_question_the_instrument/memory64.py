"""Cold import the discrepancy policy through Reader 22's original interpreter.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
import json
import subprocess
import sys
from source64 import HERE,pin,require

R22 = HERE.parent/"learning_what_to_remember"
KEY = "0589b02d866e20ea30342b0c9dbf7e97beabbb81de1f954949820052082c07e6"

CODE = """
import json,sys
sys.path.insert(0,".")
from reliable_cold import current,NEW
from error_language import step
from short_write import WIDTH,windows
net,book = current()
p = book[-1]
table = [[step(p,state,bit) for bit in range(2)] for state in range(3)]
print(json.dumps(dict(pin=NEW,program=p,alphabet=table,width=WIDTH,groups=len(windows(22)))))
"""


def history():
    return {file:pin(R22/file) for file in ["reader22.holo","reliable_cold.py","short_write.py",
            "error_language.py","../learning_to_build_questions/slots_new.py"]}


def load22():
    inputs = history()
    require(inputs["reader22.holo"]==KEY,"old carrier")
    proc = subprocess.run([sys.executable,"-IB","-c",CODE],cwd=R22,capture_output=True)
    require(proc.returncode==0,proc.stderr[:500])
    record = json.loads(proc.stdout)
    require(record["pin"]==KEY and inputs==history(),"version")
    print("inherited discrepancy detector",record,flush=True)
    return record


if __name__=="__main__":
    load22()
