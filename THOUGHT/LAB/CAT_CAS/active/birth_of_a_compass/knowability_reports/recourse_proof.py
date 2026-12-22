"""FormalGen checks arithmetic implications after induction, never proposes rules.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_recourse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover and reuse certified substitutions of the observer's own experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from climb_proof import extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock
from recourse import LITS

V = ('1','n','a','b','j')


def condition(rule):
    def literal(idx):
        i,j,op = LITS[idx]
        return f'({V[i]} {op} {V[j]})'
    return ' \u2227 '.join(map(literal,rule))


def check(book):
    if not book:
        return dict(source='',status='empty')
    source = 'import Std\nset_option autoImplicit false\nnamespace Recourse\n'
    for i,rule in enumerate(book):
        source += f"""
theorem rule{i} (n a b j : Nat)
    (bounds : 1 \u2264 a \u2227 1 \u2264 b \u2227 a \u2264 j \u2227 b \u2264 j \u2227 j \u2264 n)
    (left : a = 1 \u2192 j = b) (right : b = 1 \u2192 j = a)
    (learned : {condition(rule)}) : j = b \u2227 a < b := by
-- BEGIN_PROOF:rule{i}
  omega
-- END_PROOF:rule{i}
"""
    source += 'end Recourse\n'+''.join(f'#print axioms Recourse.rule{i}\n' for i in range(len(book)))
    lock,pin = extract_locked_skeleton(source)
    assert lock.count('<PROOF_SLOT:')==len(book)
    bad = source.replace('a < b := by','a \u2264 b := by',1)
    assert bad!=source and not verify_repair_preserves_lock(lock,bad)[0]
    # Reference all assumptions explicitly in the proof. The original omega
    # proofs checked, but unused-binder warnings fail the strict output audit.
    source = source.replace('  omega\n',
                            '  have _given := And.intro bounds (And.intro left right)\n  omega\n')
    assert verify_repair_preserves_lock(lock,source)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    assert result.passed and result.status=='lean_kernel_verified',(result.audit_errors,result.compiler_output)
    assert result.compiler_output.count("'Recourse.")==len(book)
    return dict(source=source,status=result.status,lock=pin,proof=result.certificate_sha256,
                output=result.compiler_output,mutation='rejected')
