"""Sixth EIGEN_BUDDY view. Deploy from the weights in a new process.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from evidence44 import PINS, previous, require
from bank43 import (m, w, torch, verify, vector, mask, decode_lag, digits, fetch, recover,
                    ancestor, reopen, extra, peek, view, fourth)
from inherit43 import read_slot, fifth, output, reload
from induct44 import decode


def parent():
    base = fetch("reader43.holo", PINS["reader43.holo"])["writer"]
    prior = fetch("revision43b.holo", PINS["revision43b.holo"])
    require(prior["parent"] == PINS["reader43.holo"], "broken ancestry")
    writer = prior["writer"]
    policy, params = ancestor()
    censor, p = recover(base, policy, params)
    fourth_code, inherited = reload(base, writer, policy, params)
    require(censor+p == fourth_code and not any(censor), "fourth instruction")
    return writer, policy, params, p, inherited


def sixth():
    return w.random_phasors(64, 32, m.SEED+6), 6


@torch.no_grad()
def response(net):
    return w.observe_wide_view(net, *sixth())


@torch.no_grad()
def old_views(net):
    return torch.cat((m.outputs(net), extra(net), peek(net), output(net)))


def cold(obj, source):
    writer, policy, params, _, inherited = source
    old = reopen(writer["weights"])
    net = reopen(obj["weights"])
    require(obj["parent"] == writer["state"] == m.ident(old.export()) and
            obj["state"] == m.ident(net.export()), "stale neural packet")
    verify(net, old, policy, obj["journal"])
    require(decode_lag(net) == params and read_slot(net, 43, peek) == read_slot(old, 43, peek)
            and read_slot(net, 44, output) == inherited, "lost prior views")
    require(float((old_views(net)-old_views(old)).abs().max()) < 3e-12, "view drift")
    return decode(read_slot(net, 45, response), inherited)


def write(payload, source):
    writer, _, _, _, inherited = source
    base = reopen(writer["weights"])
    net = reopen(base.export())
    enabled = mask(net)
    original = vector(base)[enabled]
    values = torch.tensor(digits(45, payload), dtype=torch.double)*m.live.UNIT/3
    target = torch.cat((old_views(base), response(m.extend(m.project(base)))+values))
    ranks = []
    for _ in range(12):
        gap = target-torch.cat((old_views(net), response(net)))
        if float(gap.abs().max()) < 3e-12:
            break
        jac = torch.cat([w.vmap_jacobian_wide(net, x, i).detach()[:, enabled]
                         for x, i in m.views()+[view(), fourth(), fifth(), sixth()]])
        ranks.append(m.rank(jac))
        require(ranks[-1] == 384, "sixth Jacobian")
        v = vector(net)
        v[enabled] += torch.linalg.lstsq(jac, gap, driver="gels").solution
        m.write(net, v)
    else:
        raise ValueError("sixth view did not converge")
    obj = dict(parent=writer["state"], state=m.ident(net.export()), weights=net.export(),
               ranks=ranks, journal=original.numpy().astype("<f8").tobytes().hex(),
               changed=int((vector(net)[enabled]!=original).sum()), allowed=int(enabled.sum()))
    require(cold(obj, source) == decode(payload, inherited), "instruction mismatch")
    # An otherwise well-formed ancestor with no learned sixth view must fail.
    blank = dict(obj, state=writer["state"], weights=writer["weights"])
    try:
        cold(blank, source)
    except (ValueError, RuntimeError, AssertionError, TypeError):
        return obj
    raise ValueError("parent accepted as its own child")
