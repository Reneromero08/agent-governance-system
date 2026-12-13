"""Release only the frozen sites on the matched wave to each question, without sending the state ID.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh deliver220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from ask220 import ARMS
from band220 import SEALED, check, committed, finish, options, pins, require

SRC = ("deliver220.py", "ask220.py", "requests.json", "direct.json", "waves.json",
       "midpoint_matches.json", "midpoint_fourths.json")


def extract(request,arm,assignment,measurements):
    i,k = request["packet"],request["p"]
    sites = request[arm]
    require(len(set(sites))==len(sites)<=2 and set(sites)<=set(range(7)),"Invalid request")
    if i not in assignment:
        return dict(packet=i,p=k,matched=False,values=[])
    pair = measurements[assignment[i]]
    require(len(pair)==2 and all(len(m)==7 for m in pair),"Incomplete measurements")
    values = [dict(site=j,targets=[mesh[j] for mesh in pair]) for j in sites]
    return dict(packet=i,p=k,matched=True,values=values)


def run(args):
    committed(*SEALED, "direct", "waves", "midpoint_matches", "midpoint_fourths")
    src = pins(*SRC)
    orders = check("requests.json")["orders"]
    forms = check("waves.json")["forms"]
    pairs = check("midpoint_matches.json")["matches"]["fixed"]["pairs"]
    assignment = {j:forms[b]["index"] for b,j in pairs}
    direct = check("direct.json")["forms"]
    refs = {v["index"]:v["ratios"] for v in direct}
    require(len(pairs)==len(assignment)==len(set(assignment.values())) and
            len(refs)==len(direct)==len(forms) and set(refs)=={f["index"] for f in forms},
            "Unexpected matching or reference inventory")
    for arm in ARMS if args.write else reversed(ARMS):
        batch = [extract(r,arm,assignment,refs) for r in (orders if args.write else reversed(orders))]
        if not args.write:
            batch.reverse()
        print(arm,"delivered",sum(len(r["values"]) for r in batch),"missing",sum(not r["matched"] for r in batch))
        finish("reply_"+arm+".json",src,args.write,arm=arm,rows=batch,
               scope="Both meshes of exactly the requested sites. Unmatched questions receive no answers.")


if __name__=="__main__":
    run(options(__doc__))
