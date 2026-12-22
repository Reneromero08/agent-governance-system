"""A finite counterexample to the unrestricted addition-chain conjecture.

FRAME: readout
OFF-FRAME: sign identification in the learned adapter coordinates with exact and approximate actuation
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ironwood_fork.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate a falsification experiment from a learned calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical certification on a finite grid only, no hardware or deployment claim
"""
from ironwood import emit


def counterexample():
    # Two progressions. Intermediate offsets never require a multiple of 3.
    r = 16
    base = 4*r*r
    core = {1<<j for j in range(base.bit_length())}
    for step in (1,r):
        for i in range(r-1):
            core.update((base+(3*i+1)*step,base+(3*i+3)*step))
    tips = {2*base+3*(i+r*j) for i in range(r) for j in range(r)}
    grid = sorted(core | tips)
    # base+16 occurs in both progressions.
    assert len(core)==70 and len(tips)==256 and len(grid)==326
    assert min(tips)>max(core) and max(grid)<2*min(tips)
    assert all(x%3 for x in grid)
    assert all((x-y) not in grid for x in tips for y in tips)
    assert all(any(z-y in grid and y<z for y in grid) for z in grid[1:])
    # Every legal balanced row with <=3 pulses has at most one distinct tip.
    for x in grid:
        for y in grid:
            if x+y in grid:
                assert len({x,y,x+y} & tips)<=1
    assert 4*len(tips)>3*len(grid)
    print("core, tips, proposed cost, lower bound on grid",len(core),len(tips),
          3*len(grid),4*len(tips))
    try:
        for rows,idx,chain,cost in emit(3,grid):
            assert chain is not None
    except ValueError as err:
        assert str(err)=="no lift"
        print("emitter refused the impossible construction")
        return
    raise AssertionError("unexpected completion")


if __name__=='__main__':
    assert __debug__
    counterexample()
