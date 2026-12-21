"""Recover and validate only the completed supply prefix of the failed trial.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_prefix.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from audit_junction import MODES,Counter,sites,run,oracle,links,paired,seal,pack
import sys

# Direct transcription of the registrar stdout, before any recovery.
CALLS = [[297,404,303,280,297],[879,983,897,778,879],[364,365,337,316,364],
         [293,294,262,273,293],[441,375,352,398,441],[268,300,293,244,268],
         [1815,1663,1676,1607,1815],[276,296,213,241,276]]
OBSERVED = dict(candidate=dict(value=379880,costs=dict(calls=1815,visits=30501)),
                baseline=dict(value=341355,costs=dict(calls=1607,visits=27883)),
                signal=1932,noise=0,valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('recover','check')
    state = {m:[[0]*64,[0]*64] for m in MODES}
    events,history,packets = [],[],[]
    cpu = Counter()
    for original,(site,prices) in zip(CALLS,sites('supply1000101'),strict=True):
        test = oracle(site)
        e = dict(site=site,prices=prices)
        saved = state['live']
        for m in MODES:
            e[m],state[m] = run(prices,test,state[m],m,cpu,history,packets)
        assert [e[m]['calls'] for m in MODES]==original
        if any(s['new'] for s in e['live']['parts'][0]['steps']):
            e['swap'],_ = run(prices,test,saved,'swap',cpu)
        links(prices,e['live'])
        events.append(e)
        print('matched',len(events),original,flush=True)
    assert paired(events)==OBSERVED, paired(events)
    seal('junction_supply.jsonl',b''.join(pack(e)+b'\n' for e in events),mode=='recover')
    seal('junction_supply.holo',packets[-1],mode=='recover')
    print('replay only',dict(cpu),sum(map(len,packets)))


if __name__=='__main__':
    main(sys.argv[1])
