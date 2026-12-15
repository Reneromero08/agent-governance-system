"""Change selected words on the test tape after the solver returns, then check rollback.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare stage refusal and tape recovery with independent expected results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: record the tape state, change selected words, attempt recovery and check every word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_moment_stage.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import struct

from moment_policy import require,replace

# Each trial starts with a live bus. These word changes are used only in the test harness.
CASES={
    19:"bus_only",20:"two_halves",21:"work_tail_bus",22:"two_tail",
    23:"triple",24:"work_null",25:"tail_null",26:"alias",27:"overwrite",
    28:"drop_repair",29:"drop_rebuild",30:"cancel",31:"two_work",
}
PARTS={"generator":None,"off_by_work":3907,"off_by_tail":4094}
LOST={23,24,25,26,27,28,29}
BUS={19,21,27}
INJECT="""
static void mr_test_change(volatile uint32_t *t,uint32_t id) {
    if (id==19U || id==21U || id==27U)
        for (unsigned j=4000;j<4008;++j) t[j]^=0xffffffffU;
    switch (id) {
        case 20: t[1]^=1U; t[3999]^=0x80000000U; break;
        case 21: t[0]^=0xffffffffU; t[4095]^=0xffffffffU; break;
        case 22: t[4008]^=65535U; t[4095]^=65535U; break;
        case 23: t[0]^=1U; t[3999]^=1U; t[4095]^=1U; break;
        case 24: case 25: case 26: {
            unsigned k=id==25U?4010U:20U;
            ++t[k]; t[k+1]-=4U; t[k+2]+=6U; t[k+3]-=4U; ++t[k+4];
            if (id==26U) t[100]^=17U;
            break;
        }
        case 27:
            for (unsigned j=0;j<4096;++j)
                if (j<4000U || j>=4008U) t[j]^=0xffffffffU;
            break;
        case 28: t[21]^=1U; t[4094]^=0xffffffffU; break;
        case 29: t[99]^=1U; t[100]^=1U; t[101]^=1U; break;
        case 30: ++t[7]; --t[8]; break;
        case 31: t[0]^=0xffff0001U; t[3999]^=0xffff0001U; break;
        default: break;
    }
}
"""


def inject(s,policy,selector,condition):
    marker="int v11_execute_stage("
    # The native adapter also contains the ABI prototype.
    pos=s.rindex(marker)
    require(s.count(marker) in (1,2) and s.index("    /* Frozen callbacks")>pos,"Dispatcher")
    s=s[:pos]+INJECT+"\n"+s[pos:]
    marker="    /* Frozen callbacks"
    s=replace(s,marker,f"    if ({condition}) mr_test_change(tape,{selector});\n"+marker)
    if policy!="snapshot":
        store="t[plan.slot[j].idx]=plan.slot[j].next;"
        s=replace(s,store,f"if ({selector}!=28U || j) "+store)
    if policy=="hybrid":
        s=replace(s,"        tape[i]=value;",f"        if ({selector}!=29U || i!=99U) tape[i]=value;")
    return s


def begin(raw,kind):
    idx=PARTS[kind]
    buf=bytearray(raw)
    if idx is not None:
        buf[4*idx]^=1
    return bytes(buf)


def damaged(raw,case):
    # Python oracle excludes the bus, which must be restored in all cases.
    t=list(struct.unpack("<4096I",raw))
    if case==19:
        pass
    elif case==20:
        t[1]^=1
        t[3999]^=1<<31
    elif case==21:
        t[0]^=0xffffffff
        t[-1]^=0xffffffff
    elif case==22:
        t[4008]^=65535
        t[-1]^=65535
    elif case==23:
        for i in (0,3999,4095):
            t[i]^=1
    elif case in (24,25,26):
        k=4010 if case==25 else 20
        for j,v in enumerate((1,-4,6,-4,1)):
            require(0<=(t[k+j]&65535)+v<65536,"Alias carries")
            t[k+j]+=v
        if case==26:
            t[100]^=17
    elif case==27:
        for i in (*range(4000),*range(4008,4096)):
            t[i]^=0xffffffff
    elif case==28:
        t[21]^=1
        t[4094]^=0xffffffff
    elif case==29:
        for i in (99,100,101):
            t[i]^=1
    elif case==30:
        require(t[7]&65535!=65535 and t[8]&65535!=0,"Cancellation carries")
        t[7]+=1
        t[8]-=1
    elif case==31:
        t[0]^=0xffff0001
        t[3999]^=0xffff0001
    else:
        raise ValueError(case)
    return struct.pack("<4096I",*t)


def expected(raw,case,policy,kind):
    after=damaged(raw,case)
    generated=kind=="generator" and policy=="hybrid"
    if case==29 and generated:
        # Regeneration attempted, but one write was suppressed. The other
        # two locations are repaired. The failed readback must still stop.
        buf=bytearray(raw)
        buf[4*99]^=1
        after=bytes(buf)
    elif policy=="snapshot" or case not in LOST or generated:
        after=raw
    flags=8*int(case in BUS)+4*int(case!=19)+2*int(after!=raw)
    return after,flags
