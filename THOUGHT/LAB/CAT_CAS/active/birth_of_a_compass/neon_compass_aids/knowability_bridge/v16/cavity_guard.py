"""Cross-check the field recurrence with every final incidence each step.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: require exact per-variable sums and explicit completion for every cavity client
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_cavity.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import cavity_build as cb
from cavity_build import z,g,native,require,replace,digest,HERE,MathUnit,PTR,U32,DENSE,read

CODES=(4,11,14,*z.CODES)
NAMES=("wall4_bethe_rbp","wall4_standalone","wall4_deflated_k2",*z.NAMES)
AUTO="""    if (m->opcode <= 40U && m->opcode!=4U && m->opcode!=11U && m->opcode!=14U &&
        m->opcode!=22U && m->opcode!=24U && m->opcode!=29U && m->opcode!=40U) v11_leaf_complete();"""
OLD="""                for (uint32_t i=0;i<n;++i) {
                    /* S' = S - H_start + H_end. No incidence rescan. */
                    w->sum[i]+=CV_READ(i);"""
RECOUNT="""                /* Reuse field only after its last read. This separate
                 * gather from signed messages detects even paired
                 * scatter and inverse omissions with a clean final tape. */
                for (uint32_t i=0;i<n;++i) {
                    w->sum[i]=(int32_t)((uint32_t)w->sum[i]+(uint32_t)CV_READ(i));
                    w->field[i]=0;
                }
                for (uint32_t j=0;j<m;++j)
                    for (unsigned a=0;a<3U;++a)
                        w->field[g_cav_v[j][a]]+=(uint32_t)w->u[3U*j+a];
                for (uint32_t i=0;i<n;++i) {
                    if ((uint32_t)w->sum[i]!=w->field[i]) {
                        cv_error=1;
                        w->sum[i]=(int32_t)w->field[i];
                    }"""
DECL="""static int bk_matches(const uint8_t *,uint32_t,unsigned,const int8_t *,uint32_t,int);
"""
REFUSE=r"""    if (cv_error || !restored_exact@SCORE@) {
        emit_json_begin();
        serial_puts("{\"error\":\"inconsistent_cavity\"}");
        emit_json_end();
        return;
    }
"""


def core():
    return replace(z.core(),z.AUTO,AUTO)


def harden(s,host,verify=True):
    # The unchecked timing ablation still checks the final witness, hash
    # and explicit completion. Only the per-step equality is switched off.
    s=replace(s,"static uint32_t g_cav_ntemps=4U;","static uint32_t g_cav_ntemps=4U;\nstatic unsigned cv_error;")
    if verify:
        s=replace(s,OLD,RECOUNT)
    s=replace(s,cb.END,DECL+("static " if host else "")+"void v11_leaf_complete(void);\n"+cb.END)
    for code,name in zip(CODES,NAMES,strict=True):
        a=s.index("static void run_op_"+name+"(")
        b=s.index("\n}",a)
        fn=s[a:b]
        start=fn.index(") {")+3
        fn=fn[:start]+"\n    cv_error=0;"+fn[start:]
        mark='    emit_json_begin(); serial_puts("{\\"opcode\\":'+str(code)+','
        score=""
        if code not in z.CODES:
            pos="16U+2U*(n_vars+(n_vars&1U))" if code==4 else "24U"
            count="best_final" if code==14 else "final_u"
            solved="solved_vec!=99U" if code==14 else count+"==0U"
            score=f" || !bk_matches(pay+{pos},m_cl,n_vars,clean_best,{count},{solved})"
            fn+="\n    v11_leaf_complete();"
        if code==14:
            fn=replace(fn,"best_bethe = m_cl, best_final = m_cl;","best_bethe = m_cl, best_final = m_cl+1U;")
        mark_at=fn.rindex(mark)
        fn=fn[:mark_at]+REFUSE.replace("@SCORE@",score)+fn[mark_at:]
        s=s[:a]+fn+s[b:]
    return s


def source(plan,mode,host=False,verify=True):
    return harden(cb.source(plan,mode,True,host),host,verify)


def layout(plan,mode):
    result=z.assembly(source(plan,mode))
    old=read("multiplicity_guest_plan")["layouts"][cb.LABEL[plan]]
    expected=dict(old["symbols"])
    for name in ("base","u","H","Hprior","Hreinf","h3","hard","best"):
        del expected["g_cav_"+name]
    expected["cv_error"]=4
    require(result["symbols"]==expected and old["static_bytes"]-result["static_bytes"]==62348,"Static layout")
    return result


class Candidate:
    def __init__(self,stack,plan,mode,verify=True):
        self.unit=u=stack.enter_context(MathUnit(source(plan,mode,True,verify)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),u.function("poison",None,U32))
        self.done=u.function("basis_committed",U32)
        require(u.function("basis_size",U32)()==(9715680 if plan==DENSE else z.size(plan)),"Layout")

    def invoke(self,job):
        answer=job.invoke(self.entry)
        require(self.done()==int(job.code in CODES),"Missing completion")
        return answer
