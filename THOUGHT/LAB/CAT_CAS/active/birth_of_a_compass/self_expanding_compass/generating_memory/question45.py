"""Let alternative completions of a learned memory generate the next questions.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from link45 import fetch, seal, require, build, ANCESTOR, HERE, pin
from fit45 import sources
from fork45 import teach


def recover():
    from seventh45 import lineage, recover as load
    obj, ref = fetch("reader45")
    require(obj["inputs"]==sources() and obj["parent"]==ANCESTOR,"changed reader")
    base = lineage()
    return base,load(obj["writer"],base),ref


def curriculum(mode):
    base, params, ref = recover()
    xs, _ = build(base)
    ladder = teach(xs,*params)
    print("timetable",ladder[:3],flush=True)
    ranking = seal("lessons45",dict(reader=ref,ladder=ladder),mode)
    winner = ladder[0]
    seal("policy45",dict(reader=ref,training=ranking,seed=winner["seed"],
                         mode=winner["mode"],compiler=pin(HERE/"fork45.py"),
                         course=pin(HERE/"question45.py")),mode)


if __name__=="__main__":
    import sys
    curriculum(sys.argv[1])
