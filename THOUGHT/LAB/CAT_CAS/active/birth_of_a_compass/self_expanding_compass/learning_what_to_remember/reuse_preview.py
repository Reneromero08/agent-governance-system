"""Store a hypothetical first query in the paid word and restore it before action.

FRAME: bridge
CONSTRUCTION INPUTS: public mask order, packed paid responses, protected observer and legal proposals
VERIFICATION INPUTS: independent direct execution, interrupted previews and external digests
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from evidence import check
from combine_queries import Strategy,volume,dispatch
from build_query import live,update
from paid_loan import Loan


class Interrupted(Exception):
    pass


def inspect(reader,wave,m,used,k,arm,loan,interrupt):
    # Same traversal as inspect_one. Send the root to the storage interface
    # when generated. A failed trial can never authorize reading that root.
    driver = Strategy(reader,wave,m,arm,k)
    def fail(state,used,h):
        if not live(state)&m.small or m.answer(state):
            return None
        if not h or m.price(state,h)>1<<h:
            return []
        q = driver.query(state,used,h)
        check(0<q<m.full and q not in used,'Illegal forecast')
        if h==k:
            loan.save(q)
            if interrupt=='write' and loan.active:
                raise Interrupted()
        col = m.column(q)
        children = [update(state,x) for x in (~col,col)]
        check(sum(volume(m,x,h-1) for x in children)==volume(m,state,h),'Lost target path')
        for z,child in enumerate(children):
            if live(child)&m.small:
                tail = fail(child,used|{q},h-1)
                if tail is not None:
                    return [[q,z]]+tail
        return None
    result = fail(m.start,used,k)
    work = driver.work()
    check(work[0]<=k*volume(m,m.start,k),'Inspection overrun')
    return result,work


def choose(reader,wave,m,qs,tape,k,mode,interrupt=None):
    used = set(qs)
    if mode=='none':
        arm,bills = dispatch(reader,wave,m,used,k,reader[31])
        return arm,bills,0,[0]*4
    if not m.small or m.price(m.start,k)>1<<k or m.answer(m.start):
        return 0,[],0,[0]*4
    a,b,c,d,e = reader[31]
    # This instance has a single fallback that has not been inspected.
    check(a==b and c==d and len({a,c,e})==3,'Unverified dispatch')
    loan = Loan(reader,m,qs,tape,mode)
    bills = []
    try:
        loan.start()
        for arm in (a,c):
            path,cost = inspect(reader,wave,m,used,k,arm,loan,interrupt)
            bills.append([arm,path,cost])
            if path is None:
                q = loan.load()
                if interrupt=='read' and loan.active:
                    raise Interrupted()
                return arm,bills,q,loan.work
        return e,bills,0,loan.work
    finally:
        loan.restore()


class Replay(Strategy):
    def play(self,used,k,ask,first):
        self.first = first
        result = self.act(used,k,ask)
        check(not self.first,'Unused query')
        return result

    def query(self,state,used,k):
        if self.first:
            q,self.first = self.first,0
            check(state==self.m.start,'Late reuse')
            return q
        return super().query(state,used,k)
