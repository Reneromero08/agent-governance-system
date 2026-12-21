"""Diagnostic. Suppress every live experiment and learn from singleton receipts.

FRAME: readout
OFF-FRAME: exact aggregate diagnosis and repair of anonymous binary channels
CARRIER: catalytic_tape
REPRO: python3 -B audit_canopy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, pricing and reusing self-generated count programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
import json
from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from canopy import plan,update

KIND = 'compass.canopy.v1'


def shadow():
    state = [[],[]]
    history = []
    total = 0
    for line in (ROOT/'canopy_stream.jsonl').read_text().splitlines():
        # Lock proposed tree before looking at the technician's readings.
        proposal = plan(state,'live')
        program = proposal[0]
        item = json.loads(line)
        single = item['single']
        replies = single['reads']
        assert [m for m,_ in replies[:-1]]==[1<<i for i in range(64)]
        assert all(y in (0,1) for _,y in replies[:-1])
        assert replies[-1]==[(1<<64)-1,0]
        observed = sum(m*y for m,y in replies[:-1])
        total += 64*9+observed.bit_count()+120
        nxt = update(state,program,observed,'live')
        history.append(transition(state,nxt,'retain',len(history)))
        packet = envelope(KIND,nxt,history,'compile repair tests')
        pin = digest(packet)
        state = open_record(packet,pin,KIND)
        # Grader comparisons only after the state is sealed.
        assert pin==item['pin'] and program==item['live']['forest']
    assert packet==(ROOT/'canopy.holo').read_bytes()
    print(len(history),'unchanged programs and packet pins, technician cost',total)


if __name__=='__main__':
    assert __debug__
    shadow()
