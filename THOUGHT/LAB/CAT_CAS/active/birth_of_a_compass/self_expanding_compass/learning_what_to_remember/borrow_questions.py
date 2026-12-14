"""Use the same reversible recurrence in the rank selector of the inherited switch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_borrow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter and a reversible sampler
"""
import inspect
from evidence import check,seal,take,source,ident
from authority_cold import current,NET
from authority_trial import fixtures
from inverse_trial import audit_wide
from packed_inverse import generate
from build_query import Bank,Search,update,live
from law_devices import load,device
from generation_controls import remaining
from pair_language import machines
from change_generator import choice
from preimage_search import proposals
from walk_register import stream,matched,WORDS,MASK

FROZEN = 'f48b9f67b0cf94cbd6edd458071fb99f37a9f13ffe7e75baba77513ec9b01a05'
RANKING = '66ea215c0e29a34699336d4665f69fe944574020dbb10a0816521a7ad98a5045'


def attach():
    check(source('preimage_search.py')['preimage_search.py']==RANKING,'Unpinned proposal')
    text = inspect.getsource(proposals)
    check(text.count('rng.randrange(fiber.size)')==1,'Wrong rank sampler')
    text = text.replace('spec,counts):','spec,counts,draw):')
    text = text.replace('rng.randrange(fiber.size)','((draw()*fiber.size)>>32)')
    env = dict(proposals.__globals__)
    exec(compile(text,'borrowed_question_rank','exec'),env)
    return env['proposals']


def act(reader,m,used,k,ask,sampler,propose):
    bank = machines(reader)
    state = m.start
    while k and not m.answer(state):
        if choice(m,state,k,reader[30]):
            check(not live(state)&m.small,'Protected action intercepted')
            salt = (171398+m.n*17+sum(used)*193+k*551)&MASK
            with sampler.session(salt) as draw:
                menu = propose(bank,m,state,used,k,reader[29][8:],[0]*4,draw)
            q = Search(m,reader[27],'control').ask(state,used,k,control=menu)
        else:
            q = Search(m,reader[27]).ask(state,used,k)
        column = m.column(q)
        state = update(state,column if ask(q) else ~column)
        check(live(state),'Empty family')
        used = used|{q}
        k -= 1
    return m.answer(state),m.rows(state)


def inquiry(mode):
    _,reader = current()
    owner = load()
    old = {r['seed']:r for r in take('score30.holo',FROZEN)['records']}
    propose = attach()
    records = []
    for n in (8,9,10,11):
        for seed,d,s,qs,flips in fixtures(owner,n,False):
            row = old[seed]
            seen,work = generate(reader,n,row['prefix'])
            check(seen==audit_wide(owner,n,row['prefix']),'Different opening')
            m = Bank(reader,n,seen)
            outcomes = []
            for word,ordinary in ((0,False),(WORDS[1],False),(WORDS[2],False),(WORDS[1],True)):
                read,bill = device(owner,n,s,d,flips,seed,len(qs)+4)
                check([[q,read(q)] for q in qs]==row['prefix'],'Different tape input')
                tail = []
                def send(q):
                    tail.append([q,read(q)])
                    return tail[-1][1]
                sampler,finish = stream(word,ordinary)
                answer,final = act(reader,m,set(qs),4,send,sampler,propose)
                report = finish()
                truth = {a for a,b,r in final}
                paid = bill()
                check(paid['issued']==len(qs)+len(tail) and paid['pre']==paid['post'] and
                      final==remaining(owner,seen,tail) and s in truth and
                      answer==(s if len(truth)==1 else 0),'Inconsistent advice')
                if s.bit_count()<=2 or not report[0]:
                    check([tail,answer]==row['logs']['switch'][:2],'Protected trajectory changed')
                outcomes.append([tail,answer,ident(final),ident(paid),report])
            a,ctrl = outcomes[1],outcomes[3]
            check(a[:4]==ctrl[:4] and matched(a[4],ctrl[4]),'Ordinary register disagreement')
            records.append(dict(seed=seed,original=row['logs']['switch'][:2],arms=outcomes))
    check(len(records)==384,'Missing cases')
    print('questions',[(sum(bool(r['arms'][j][1]) for r in records),
         sum(r['arms'][j][0]!=r['arms'][0][0] for r in records),
         sum(r['arms'][j][4][1] for r in records)) for j in range(4)],flush=True)
    seal('borrow_questions.holo',mode,dict(model=NET,origin=FROZEN,records=records,
         inputs=source('BORROW_PLAN.md','walk_register.py','borrow_questions.py','preimage_search.py',
                       'authority_trial.py','law_devices.py','change_generator.py','pair_language.py')))
