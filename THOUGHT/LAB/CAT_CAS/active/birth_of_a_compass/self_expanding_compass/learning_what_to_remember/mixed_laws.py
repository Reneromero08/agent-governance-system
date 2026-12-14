"""Use the recovered law vocabulary without being told which device is installed.

FRAME: bridge
CONSTRUCTION INPUTS: cold law tables, inherited policy and guard, paid replies and remaining questions
VERIFICATION INPUTS: independent four-law columns, literal survivors, fixed probes and withheld devices
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from evidence import check
from sensor_program import predicted
from law_language import decode,emit
from future_questions import ids
from continue_reading import start,move,live
from horizon_logic import Forecast,select
from capacity_grammar import partition,aggregate


class Family:
    def __init__(self,n,laws):
        self.n = n
        self.width = len(laws)
        self.full = (1<<n)-1
        self.allq = (1<<self.full)-2
        self.all = (1<<(self.full*self.width))-1
        self.targets = sum(((1<<self.width)-1)<<((s-1)*self.width)
                           for s in range(1,self.full+1) if s.bit_count()<=2)
        self.blockers = self.all^self.targets
        self.cols = [0]+[sum(fn(s,q)<<((s-1)*self.width+j)
                           for s in range(1,self.full+1) for j,fn in enumerate(laws))
                         for q in range(1,self.full)]

    def answer(self,state):
        x = live(state)
        if not x:
            return 0
        a = ((x&-x).bit_length()-1)//self.width
        b = (x.bit_length()-1)//self.width
        return 1+a if a==b else 0

    def worlds(self,state):
        return [(i//self.width+1,i%self.width,int((self.targets>>i)&1),j)
                for j,row in enumerate(state,1) for i in ids(row)]

    def price(self,state,code,k):
        return aggregate(code,partition(code,self.worlds(state)),k)


def model(reader,n):
    laws = [lambda s,q,d=d:predicted(d,s,q) for d in reader[20][:2]]
    if len(reader)>26:
        laws += [lambda s,q,p=p:emit(p,s,q) for p in decode(reader[26])]
    return Family(n,laws)


def act(reader,m,prefix,k,ask,mode):
    left = m.allq^sum(1<<q for q,_ in prefix)
    state = start(m,prefix)
    base = state
    price = m.price(state,reader[25],k)
    rule = None
    driver = Forecast(m)
    if live(state) and mode!='fixed':
        rule = select(reader[24],m,state,k)
        if mode=='learned' and price>1<<k:
            rule = tuple(reader[25][6:])
    while k and live(state) and not m.answer(state):
        q = (left&-left).bit_length()-1 if mode=='fixed' else driver.query(state,left,k,rule)
        check(left>>q&1,'Bad question')
        state = move(m,state,q,ask(q))
        left ^= 1<<q
        k -= 1
    return m.answer(state),base,state,price,rule,driver.work
