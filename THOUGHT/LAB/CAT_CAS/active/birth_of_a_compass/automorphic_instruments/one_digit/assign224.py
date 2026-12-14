"""Match triples before isolating fourth roots for the four registered wave sums.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh assign224.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from band224 import scope, prior, require, options, SEALED, ASSIGNMENTS
from enclose import Sine, isolate
from forecast194 import decide
from synthesis224 import ARMS

SRC = ("assign224.py","synthesis224.py","forecast194.py","guard200.py","../hidden_41/nodes41.py",
       "../spectral_170_178/guess170.py","../hardening/strict_match.py","synthesis.json")


def match(args,rows):
    prior.committed("waves")
    src = prior.pins(*SRC,"waves.json")
    triples = [r["first_three"] for r in prior.check("waves.json")["forms"]]
    result = {k:decide(triples,[f["triple"]["roots"] for f in rows[k]])
              for k in (ARMS if args.write else reversed(ARMS))}
    print({k:(len(v["pairs"]),len(v["eligible"])) for k,v in result.items()})
    prior.finish("masked_matches.json",src,args.write,matches=result,
                 scope="Reciprocal uniqueness at .03. Only triples determine each assignment.")


def fourth(args,rows):
    prior.committed(*ASSIGNMENTS)
    src = prior.pins(*SRC,"masked_matches.json")
    require(set(prior.check("masked_matches.json")["matches"])==set(ARMS),"Missing assignment")
    out = {}
    for k in ARMS if args.write else reversed(ARMS):
        seq = []
        for f in rows[k] if args.write else reversed(rows[k]):
            q = dict(roots=[],resolved=[]) if f["abstained"] else isolate(Sine(f["b"]),f["screen"],4)
            require(q["resolved"][:3]==f["triple"]["resolved"],"Triple drift")
            seq.append(q)
        out[k] = seq if args.write else seq[::-1]
    print("Fourth forecasts",{k:sum(len(f["roots"])==4 for f in seq) for k,seq in out.items()})
    prior.finish("masked_fourths.json",src,args.write,rows=out,
                 scope="The waves are frozen. Keep every abstention, incomplete root and count fault.")


if __name__=="__main__":
    args = options(__doc__,("match","fourth"))
    with scope():
        prior.committed(*SEALED)
        if args.write:
            require(not (prior.HERE/prior.path("direct.json")).exists() and not prior.JOURNAL.exists(),
                    "Direct integration has already started")
        rows = prior.check("synthesis.json")["rows"]
        require(set(rows)==set(ARMS),"Incomplete wave bank")
        (match if args.stage=="match" else fourth)(args,rows)
