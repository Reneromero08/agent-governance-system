"""Restricted paid-action interface. Consume only decisions and public addresses.

FRAME: readout
OFF-FRAME: verifier requires a class certificate or an explicit abstention
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from probe_history import check,ident
from public_models import describe,scrub,templates
from compose_probe import run_tree


def interface(book,method):
    routes = {}
    for key,p in templates().items():
        tag,d,buttons,t,targets = describe(p)
        page = book['pages'][key]
        check(page['model']==ident([tag,d,buttons,t,targets]),'Model mismatch')
        pin = page['policies'][method]['key']
        tree = book['trees'][pin]
        check(ident(tree)==pin,'Wrong policy')
        routes[key] = (tag,d,buttons,targets,tree)

    def act(description,session):
        pub = scrub(description)
        tag,d,buttons,targets,tree = routes[ident(pub)]
        # No access to the real task id or to internal session data below.
        def solve(query):
            binding = {}
            def probe(indices):
                if tag=='pool':
                    r = query(dict(kind='pool',items=[buttons[i] for i in indices]))
                    return int(r['hit'])
                i, = indices
                if tag=='chain':
                    return query(dict(kind='hop',node=buttons[i]))['next_node']
                level,slot = buttons[i]
                r = query(dict(kind='probe_level',level=level,slot=slot))
                if not r['unmasked']:
                    return -1
                token = r['next_slot_token']
                if level==d-1:
                    binding[i] = token
                    return min(pub['meta']['slots_per_level'],token)
                return token
            leaf,trace = run_tree(tree,probe)
            check(len(trace)<=d,'No terminal reserve')
            if leaf is None or targets[leaf] is None:
                return None
            if tag=='pool':
                u,v = targets[leaf]
                endpoint = dict(kind='read_pair',u=u,v=v)
            elif tag=='chain':
                endpoint = dict(kind='read_leaf',node=targets[leaf])
            else:
                if len(binding)!=1:
                    return None
                token = next(iter(binding.values()))
                check(min(pub['meta']['slots_per_level'],token)==targets[leaf],'Unbound token')
                endpoint = dict(kind='read_terminal',token=token)
            result = query(endpoint)
            if not result['valid']:
                return None
            answer = result['class_mod3']
            check(0<=answer<pub['n_classes'],'Class outside alphabet')
            return answer
        result = solve(session.query)
        if result is None:
            session.abstain('no_valid_certificate')
        else:
            session.certify(result)
    return act
