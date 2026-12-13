"""Freeze all final-weight interventions and both question lists using only blind forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh ask220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from hashlib import sha256

from band220 import committed, finish, frozen, options, pins, preflight, require, translated
from choose188 import blind_map
import reach218
from theory218 import proposal

RULE = {"reach218.py":"05ea14d2a4acb9c42a0b44b3a12bb5786a4f221d75de44f96fd2384f9728b757",
        "theory218.py":"cd92ce9c91e1bb493ba649d2fb067450b3187207d9aeeabec4369d231938fd54"}
SRC = ("ask220.py", "theory218.py", "choose188.py", *reach218.SRC)
LABELS = ("3.5", "4.5", "t=1", "t=5", "t=20", "t=50", "t=100")
ARMS = ("proposal", "high")


def requests(row):
    if row["abstained"]:
        return []
    out = []
    for k,guide in sorted(row["menu"].items(),key=lambda pair:int(pair[0])):
        if guide["status"]!="open":
            continue
        sites = proposal(guide)
        require(sites==sorted(set(sites)) and len(sites)<=2 and set(sites)<=set(range(7)), "Invalid list")
        out.append(dict(packet=row["packet"], p=int(k), proposal=sites, high=[6,5][:len(sites)]))
    return out


def cost(orders,arm):
    rows = [(r["packet"],site) for r in orders for site in r[arm]]
    return dict(total=len(rows),unique=len(set(rows)),
                per_packet={str(i):sorted({j for n,j in rows if n==i}) for i in sorted({i for i,_ in rows})})


def run(args):
    preflight(args.write)
    require(1<=args.workers<=4, "Worker limit")
    require(all(sha256(frozen(k)).hexdigest()==v for k,v in RULE.items()), "Method changed")
    committed(*reach218.DATA)
    src = pins(*SRC)
    with translated(reach218):
        cases = reach218.read()
    rows = blind_map(lambda item:reach218.forecast(*item),cases,args)
    active = [r for r in rows if not r["abstained"]]
    stats = dict(rows=dict(Counter(r["reachable"] for r in active)),
                 endpoints=dict(Counter(t["status"] for r in active for t in r["menu"].values())),
                 rescues=[[r["packet"],r["chosen"]] for r in active if r["chosen"] is not None])
    orders = [v for job in blind_map(requests,rows,args) for v in job]
    require(len(orders)==stats["endpoints"].get("open",0) and sum(stats["endpoints"].values())==10*len(active),
            "Missing products")
    costs = {arm:cost(orders,arm) for arm in ARMS}
    print("Blind",stats,"orders",orders,"costs",costs,flush=True)
    finish("reach.json",src,args.write,rows=rows,summary=stats,
           scope="Prospective. Free only the last weight in [-2,2] on each midpoint product. "
                 "One submitted change at most per packet with all unchanged products excluded.")
    finish("requests.json",pins(*SRC,"reach.json"),args.write,orders=orders,costs=costs,labels=LABELS,
           scope="Both selections precede comparison. No borrowing across products, packets or methods.")


if __name__=="__main__":
    run(options(__doc__))
