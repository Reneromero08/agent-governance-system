"""Build policies for all public hypotheses without a paid challenge session.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import check,emit,ident,source
from public_models import templates,describe,PUBLIC,SUITE,VERIFY
from deploy_menu import build,validate
from recover_menu import recover,FOURTH

METHODS = ('primitive','balanced','revised','permuted','literal','always')


def seal(mode):
    _,programs = recover()
    pages,stored = {},{}
    for template,pub in templates().items():
        tag,d,buttons,t,targets = describe(pub)
        page = dict(model=ident([tag,d,buttons,t,targets]),depth=d,n=len(targets),policies={})
        for method in METHODS:
            result = build(t,tag=='pool',d,programs,method)
            solved = validate(t,tag=='pool',d,result)
            tree = result.pop('plan')
            key = ident(tree)
            stored.setdefault(key,tree)
            result.update(key=key)
            page['policies'][method] = result
            print(tag,method,solved,'/',len(targets),result['lengths'],result['total_work'],flush=True)
        check(page['policies']['literal']==page['policies']['revised'],'Literal control diverged')
        pages[template] = page
    emit('sealed.holo',mode,dict(pins=[SUITE,VERIFY,PUBLIC],reader=FOURTH,pages=pages,trees=stored,
                                 sources=source('public_models.py','compose_probe.py','seal_menu.py',
                                                'deploy_menu.py','recover_menu.py')))


if __name__=='__main__':
    seal(argv[1])
