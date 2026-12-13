"""Order primary matches, fourth predictions, timed disclosures and baseline scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sealed222.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band222 import SEALED, prior, route, options, require

ORDERS = ("","stress_","shared_")
ARMS = ("proposal","high")
REPLIES = tuple(i+"reply_"+j for i in ORDERS for j in ARMS)
DECISIONS = tuple(i+"decisions_"+j for i in ORDERS for j in ARMS)
GRADE = ("grade","judge","evaluate","verify","questions")


def run(args):
    require(1<=args.workers<=4,"Worker limit")
    with route(),patch.object(prior,"COMMON",(*prior.COMMON,"sealed222.py")):
        prior.committed(*SEALED)
        if args.stage in ("match","fourth"):
            import profile_compare220
            profile_compare220.run(args)
        elif args.stage=="deliver":
            import deliver220
            import radius220
            prior.committed("profile_matches","profile_fourths")
            deliver220.run(args)
            radius220.deliver(args)
        elif args.stage=="respond":
            import reply220
            # Check only the reply bytes, not their hidden sources.
            for k in REPLIES:
                prior.frozen(prior.path(k+".json"))
            reply220.run(args)
        else:
            import score220
            prior.committed(*DECISIONS,"profile_matches","profile_fourths")
            extra = tuple(k+".json" for k in DECISIONS if k not in score220.DECISIONS)
            with patch.object(score220,"SRC",(*score220.SRC,*extra)):
                score220.run(args)


if __name__=="__main__":
    run(options(__doc__,("match","fourth","deliver","respond",*GRADE)))
