"""Predict unresolved continuations. Walk back to the first successful change of question.

FRAME: bridge
CONSTRUCTION INPUTS: reopened scoring program, sensor predictions, machine and public problem
VERIFICATION INPUTS: separately metered outcomes after fixing all replacement questions
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from collections import Counter
from evidence import check
from future_questions import ids,unique


def plan(model,code):
    work = Counter()
    events = []
    def finished(state):
        live = state[0]|state[1]
        return not live&model.targets or unique(live) is not None

    def reduced(state,left,k):
        if finished(state):
            return True
        if not k:
            return False
        # During alternative trials only, two remaining answers to a
        # single bit cannot cover three different required outcomes.
        # Each live small support needs its own label. All other
        # supports together require at least one further label.
        if k==1:
            active = state[0]|state[1]
            small = active&model.targets
            multi = int(bool(active&model.blockers))
            while small and multi<=2:
                multi += 1
                h = ((small&-small).bit_length()-1)//2
                small &= ~(3<<(2*h))
            if multi>2:
                work['capacity_reject'] += 1
                return False
        work['tried_nodes'] += 1
        work['tried_scans'] += left.bit_count()
        q = model.choose(code,state,left,k)
        return all(reduced(model.move(state,q,z),left^(1<<q),k-1) for z in (0,1))

    def build(state,left,history):
        k = model.cap-len(history)
        if finished(state):
            return True,[]
        if not k:
            work['missed_leaves'] += 1
            return False,[]
        work['original_nodes'] += 1
        work['original_scans'] += left.bit_count()
        q = model.choose(code,state,left,k)
        tail = left^(1<<q)
        a,x = build(model.move(state,q,0),tail,history+((q,0),))
        b,y = build(model.move(state,q,1),tail,history+((q,1),))
        if a and b:
            return True,x+y
        tried = 0
        for other in ids(tail):
            tried += 1
            work['options'] += 1
            if all(reduced(model.move(state,other,z),left^(1<<other),k-1)
                   for z in (0,1)):
                events.append((history,q,other,tried))
                return True,[(history,other)]
        events.append((history,q,None,tried))
        return False,x+y
    success,changes = build(model.root,model.allq,())
    check(len(dict(changes))==len(changes),'Repeated repair')
    return dict(resolved=success,changes=changes,attempts=events,work=dict(work))
