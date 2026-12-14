"""Select a continuation using only the observed prefix and complete conditional forecasts.

FRAME: bridge
CONSTRUCTION INPUTS: inherited network, recorded prefix and public two-error allowance
VERIFICATION INPUTS: fresh switch banks, literal remaining worlds and metered outcomes
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from evidence import check
from continue_reading import Follow


class Selector:
    def __init__(self,model,reader):
        self.strategies = [Follow(model,reader,a) for a in ('learned','conflict')]

    def propose(self,log):
        left,right = [s.schedule(log) for s in self.strategies]
        check(left[2]==right[2],'Different feasibility')
        choice = int(right[1][-1] and not left[1][-1])
        return choice,(left,right)
