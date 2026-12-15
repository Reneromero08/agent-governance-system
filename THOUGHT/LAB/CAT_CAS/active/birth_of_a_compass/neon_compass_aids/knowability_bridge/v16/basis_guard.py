"""Keep a scored raw proposal when all cavity calls are pruned.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify every published restart witness against the original clauses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_basis.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import json
import struct

import basis_build as z
from basis_build import phase,require,replace,HERE,digest
from basis_search import choice

FAST=choice()["method"]
SMALL=choice()["by_format"]["prefix"]
CHECKED=(FAST,SMALL)

# Re-evaluate against the immutable packet, independently of the indexed
# cavity variables and their signs. Check every variable even if unused.
CHECK=r"""
static int bk_matches(const uint8_t *p,uint32_t count,unsigned n,const int8_t *w,
                      uint32_t expected,int solved) {
    for (unsigned i=0;i<n;++i) if (w[i]!=1 && w[i]!=-1) return 0;
    uint32_t violations=0;
    for (unsigned j=0;j<count;++j) {
        unsigned ok=0;
        for (unsigned k=0;k<3U;++k,p+=2) {
            int v=(int16_t)((uint16_t)p[0]|((uint16_t)p[1]<<8));
            unsigned slot=(unsigned)(v<0?-v:v);
            if (!slot || slot>n) return 0;
            ok|=(v>0)==(w[slot-1U]==1);
        }
        violations+=!ok;
    }
    return violations==expected && solved==(violations==0);
}
"""
FINAL=r"""    /* m+1 distinguishes no attempt from a legitimate residual of m. */
    int raw_fallback=(best_final==m_cl+1U);
    if (raw_fallback) {
        if (best_raw>m_cl || best_raw<=@CAP@ || solved || best_bethe!=m_cl) goto bk_failed;
        best_final=best_raw;
        /* A skipped attempt must not consume a previous job's soft state
         * even on the deliberately disturbed diagnostic tape. */
        for (unsigned i=0;i<n_vars;++i) g_cav_soft[i]=(int16_t)(clean_best[i]*16384);
    }
    if (!bk_matches(pay+@OFFSET@,m_cl,n_vars,clean_best,best_final,solved)) goto bk_failed;
"""
BETHE=r'    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe);'
FALLBACK=r'''    if (raw_fallback) serial_puts(",\"after_bethe_unsat\":null,\"raw_fallback\":true");
    else { serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe); }'''


def projections(s):
    # The input tags of rows 0..7 are dead after projection. Store the
    # corresponding raw output tags there until each extraction finishes.
    s=replace(s,"    uint32_t tags[LAN_M];","    uint32_t tags[LAN_M],out_tags[LAN_KEEP];")
    s=replace(s,"        norms[r]=0;","        norms[r]=0;\n        out_tags[r]=BK_SEED^r;")
    s=replace(s,"                bk_store_word(r,n,off+i,(uint32_t)x);",
              """                out_tags[r]=(out_tags[r]^(uint32_t)x)*16777619U;
                bk_store_word(r,n,off+i,(uint32_t)x);""")
    token="        if (at[j]!=bk_side(j)->used || tags[j]!=bk_side(j)->tag) return 0;"
    s=replace(s,token,token+"""
    for (unsigned r=0;r<LAN_KEEP;++r)
        bk_side(r)->tag=out_tags[r];""")
    s=replace(s,"    uint32_t divisor=k2_isqrt64(norm);","""    if (rank>=LAN_KEEP) return 0;
    uint32_t expected=bk_side(rank)->tag,hraw=BK_SEED^rank;
    uint64_t check_norm=0;
    uint32_t divisor=k2_isqrt64(norm);""")
    raw="        int32_t raw=bk_word(rank,n,i);"
    s=replace(s,raw,raw+"""
        hraw=(hraw^(uint32_t)raw)*16777619U;
        check_norm+=(uint64_t)((int64_t)raw*raw);""")
    return replace(s,"    side->tag=tag;","""    if (hraw!=expected || check_norm!=norm) return 0;
    side->tag=tag;""")


def harden(src):
    s=replace(projections(src),"len<off+6U*clauses","len!=off+6U*clauses")
    marker="static void run_op_wall4_thick_lanczos("
    s=replace(s,marker,CHECK+marker)
    # The three-vector helper flips the actual candidate in place. In
    # the six-vector helper the oriented signs live in g_cav_soft only
    # until the next proposal. Save signs while they are still current.
    s=replace(s,"    if (raws[0] < *best_raw) *best_raw = raws[0];",
              """    if (raws[0] < *best_raw) {
        *best_raw=raws[0];
        if (*best_final>m_cl)
            for (unsigned i=0;i<n_vars;++i) best_sol[i]=cands[0][i]>=0?1:-1;
    }""")
    s=replace(s,"        if (raws[pi] < *best_raw) *best_raw = raws[pi];",
              """        if (raws[pi] < *best_raw) {
            *best_raw=raws[pi];
            if (*best_final>m_cl)
                for (unsigned i=0;i<n_vars;++i) best_sol[i]=g_cav_soft[i]>=0?1:-1;
        }""")
    for op,name in zip(z.CODES,z.NAMES,strict=True):
        start=s.index("static void run_op_"+name+"(")
        end=s.index("\n}",start)
        f=s[start:end]
        f=replace(f,"best_raw = m_cl, best_bethe = m_cl, best_final = m_cl;",
                  "best_raw = m_cl+1U, best_bethe = m_cl, best_final = m_cl+1U;")
        target="    HoloCapV10 out_cap = in_cap;" if op==40 else "    uint8_t sha_after[32];"
        threshold={29:"(use_sky_softsign?410U:345U)",40:"410U"}.get(op,"345U")
        final=FINAL.replace("@OFFSET@","248U" if op==40 else "24U").replace("@CAP@",threshold)
        f=replace(f,target,final+target)
        f=replace(f,BETHE,FALLBACK)
        s=s[:start]+f+s[end:]
    return s


def check(op,body,wire,hard):
    report=phase.verify(op,body,wire,hard)
    if op not in z.CODES:
        return report
    msg=json.loads(wire.splitlines()[1])
    n,m=struct.unpack_from("<2I",body)
    require(msg["opcode"]==op and msg["n_vars"]==n and msg["m_clauses"]==m,"Packet shape")
    u=msg["final_unsat"]
    raw=msg["k2_best_raw_unsat"]
    bethe=msg["after_bethe_unsat"]
    require(type(raw) is int and 0<=raw<=m,"Raw result")
    cap=410 if op==40 or (op==29 and msg["use_sky_softsign"]) else 345
    if "raw_fallback" in msg:
        require(msg["raw_fallback"] is True and u==raw>cap and bethe is None,"Invalid fallback")
    else:
        require(raw<=cap and type(bethe) is int and 0<=bethe<=m,"Bethe result")
    cycle,rank=msg["solved_cyc"],msg["solved_rk"]
    require(type(cycle) is type(rank) is int and
            ((cycle==rank==99) if u else (0<=cycle<msg.get("cycles_used",6) and 0<=rank<8)),"Status")
    return report
