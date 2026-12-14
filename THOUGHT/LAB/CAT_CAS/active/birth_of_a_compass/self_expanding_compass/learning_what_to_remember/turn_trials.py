"""Separate missing starting moves from failed growth in transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from sys import argv
from evidence import seal,source,ident
from turn_cold import latest,MODEL
from turn_clocks import replay,small,wide


def small_scores(rows,arm):
    plans = [r['trial'][arm]['plan'] for r in rows]
    return dict(cases=len(rows),seeds=sum(p is not None for p in plans),
                optimal=sum(p is not None and p['size']==len(r['exact'])
                            for p,r in zip(plans,rows,strict=True)),
                visits=sum(r['trial'][arm]['visits'] for r in rows),
                calls=sum(p['calls'] for p in plans if p is not None))


def wide_scores(rows):
    return dict(cases=len(rows),optimal=sum(r['plan']['size']==r['exact'] for r in rows),
                nofeedback=sum(r['simple'][0]==r['exact'] for r in rows),
                random_full=sum(r['blind'][0] for r in rows),binary_full=sum(r['binary'][0] for r in rows),
                binary_calls=sum(r['binary'][1] for r in rows),
                calls=sum(r['plan']['calls'] for r in rows),loans=sum(r['loans'] for r in rows))


def main(mode):
    _,reader = latest()
    graph = replay(reader)
    print('existing window',graph['learned'],graph['disabled'],flush=True)
    tiny,large,scores = [],[],[]
    for broken in (False,True):
        a = [small(reader,t,k,i,broken) for t in range(2,6) for k in range(3) for i in range(2)]
        b = [wide(reader,t,i,broken) for t in (8,16,32,64,128,256) for i in range(8)]
        group = dict(broken=broken,small={k:small_scores(a,k) for k in ('from_reader','given')},
                     wide=wide_scores(b))
        print('clock panel',group,flush=True)
        scores.append(group)
        # Retain one full expansion per width plus all failure traces.
        # The remaining certificates are recomputed by cold replay.
        for row in b:
            if row['draw'] and row['plan']['size']==row['exact'] and not broken:
                row['plan']['trace_digest'] = ident(row['plan'].pop('trace'))
        tiny.extend(a)
        large.extend(b)
    seal('turns36.holo',mode,dict(reader=MODEL,graph=graph,small=tiny,wide=large,summary=scores,
         inputs=source('turn_trials.py','turn_clocks.py','turn_program.py','turn_cold.py',
                       'joint_changes.py','TURN_TRANSFER.md')))


if __name__=='__main__':
    main(argv[1])
