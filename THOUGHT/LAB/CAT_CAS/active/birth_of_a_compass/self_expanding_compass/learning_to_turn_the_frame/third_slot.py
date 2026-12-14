"""Install a third program using the existing writable columns and a fresh view.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from carry import seal,check,ident,hashes
from infer_views import learn,direct,refine,table,word_for,simulate
from read_bound import reader,SECOND
from native_store import (parent,live,w,torch,addresses,WIDTH,open_parent,reopen,lock,
                          digits,unpack,programs,old_code)


def slots():
    return addresses()+[(2,w.random_phasors(WIDTH,24,807152))]


@torch.no_grad()
def decode(net):
    first,second = programs(net,2)
    x = slots()[2:]
    delta = (parent.fresh_read(net,x)-parent.fresh_read(open_parent(),x))*3/live.UNIT
    check((delta-delta.round()).abs().max().item()<.005,'Damaged third slot')
    return old_code(net),first,second,unpack(3,delta.round().int().tolist())


def install(model,proposal):
    before = model.export()
    prior,law,choice = old_code(model),*programs(model,2)
    access = torch.cat([torch.arange(p.numel())%24>=16
                        if '.attn.' in name and p.shape==(24,24)
                        else torch.zeros(p.numel(),dtype=torch.bool)
                        for name,p in model.named_parameters()])
    check(int(access.sum())==1536,'Unexpected rights')
    reads = slots()
    with torch.no_grad():
        original = parent.fresh_read(model,reads)
        # Keep both earlier readout vectors, including sub-digit residuals.
        goal = original.clone()
        goal[-WIDTH:] = (parent.fresh_read(open_parent(),reads[-1:])+
                         torch.tensor(digits(3,proposal),dtype=torch.double)*live.UNIT/3)
    errors = []
    for _ in range(7):
        with torch.no_grad():
            delta = goal-parent.fresh_read(model,reads)
        error = delta.abs().max().item()
        errors.append(error.hex())
        if error<3e-12:
            break
        a = torch.cat([w.vmap_jacobian_wide(model,x,v) for v,x in reads]).detach()[:,access]
        gram = a@a.T
        gram.diagonal().add_(gram.diagonal().mean()*1.e-12)
        step = torch.zeros(len(access),dtype=torch.double)
        step[access] = a.T@torch.linalg.solve(gram,delta)
        with torch.no_grad():
            for p,h in zip(model.parameters(),step.split([p.numel() for p in model.parameters()]),strict=True):
                p.add_(h.view_as(p))
    cold = reopen(model.export())
    check(error<3e-12 and lock(cold)==lock(open_parent()),'Protected columns')
    check(decode(cold)==(prior,law,choice,proposal),'Instruction mismatch')
    old = reopen(before)
    check(programs(old,2)==[law,choice] and old_code(old)==prior,'Rollback failure')
    return dict(start=ident(before),finish=ident(cold.export()),locked=lock(cold),errors=errors,
                rows=(len(errors)-1)*3*WIDTH,rollback=ident(old.export()))


def train(mode):
    from trees import compile_tree,follow
    model,prior,law,choice = reader()
    result = learn()
    code = result['program']
    for seed in range(709001,709033):
        output,moves = table(seed)
        layers = direct(code,output,moves)
        check(layers==refine(code,output,moves),'Wrong compiled update')
        check(simulate(output,moves,3)[0]==[
            [[int(u!=v) for v in labels] for u in labels]
            for labels in (layers[min(i,len(layers)-1)] for i in range(4))],'Incorrect recurrence')
    case = result['obstacle']
    x,y = case['pair']
    labels = case['output']
    moves = case['moves']
    word = word_for(direct(code,labels,moves),moves,x,y)
    check(word and len(word)==3,'No new sensor')
    from infer_views import path
    t = [[labels[i] for i in (x,y)]]
    before = compile_tree(t,1,prior,law,choice)
    t.append([labels[path(i,moves,word)] for i in (x,y)])
    after = compile_tree(t,1,prior,law,choice)
    check(before['status']=='infeasible' and after['bill']==2 and
          all(follow(after['tree'],lambda k:t[k][j])[0]==j for j in range(2)),'No improvement')
    result.update(word=word,before=before,after=after,write=install(model,code),
                  sources=hashes('METHOD.md','third_slot.py','infer_views.py','carry.py',
                                 '../learning_to_bound_search/native_store.py'))
    training = seal('learning.holo',mode,result)
    seal('reader3.holo',mode,dict(weights=model.export(),parent=SECOND,stage=3,trial=training))
    print('recovered',code,'example',x,y,word,'write',result['write'])


if __name__=='__main__':
    train(argv[1])
