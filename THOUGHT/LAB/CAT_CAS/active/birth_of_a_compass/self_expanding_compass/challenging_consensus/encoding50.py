"""Confirm the original audit and the ASCII-source replay differ only in a verifier pin.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from blind50 import HERE,fetch,pin,require,open_record,move
from hashlib import sha256


def check():
    source = (HERE/"witness50_utf8.sha256").read_text().strip()
    raw,proof = move((HERE/"witness50_utf8.holo").read_bytes())
    require(proof["restored"],"tape")
    old = open_record(raw,source,"compass.expand.witness50")
    new,target = fetch("witness50")
    require(source=="7d43ee78c53ca0a0456a567a0c3669239cf892fba36861485dd3250d380b564e","original")
    verify = HERE/"verify50.py"
    initial = verify.read_text(encoding="ascii").replace("\\u2264",chr(0x2264)).encode()
    require(old["scalar"]==sha256(initial).hexdigest() and new["scalar"]==pin(verify)
            and old["scalar"]!=new["scalar"] and dict(old,scalar=new["scalar"])==new,
            "change beyond encoding")
    print("only scalar verifier pin changed",source,target)


if __name__=="__main__":
    check()
