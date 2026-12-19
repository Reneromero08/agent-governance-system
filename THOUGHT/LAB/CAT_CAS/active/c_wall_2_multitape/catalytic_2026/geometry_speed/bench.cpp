/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-width execution under changes of basis
BRANCH_STATUS: OPEN
OFF_MOONSHOT: host calibration of finite binary linear shifts with Boolean readouts
*/
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <string_view>

using U = uint32_t;
constexpr U top = 1U << 31;
struct Plan {
    U a[5][5], off[7];
    const U *mon;
    const uint8_t *lut;
    int n;
    int ops[64][2];
    uint8_t len[32];
    int8_t path[32][180];
};
#include "plans.inc"
static const Plan *cfg;
#define B5_A (cfg->a)
#define B4_A (cfg->a)
#define B4_F_OFF (cfg->off)
#define B5_F_OFF (cfg->off)
#define B4_F_MONS (cfg->mon)
#define B5_F_MONS (cfg->mon)
#define B5_GL_FWD fwd
#define B5_GL_INV inv
#include "guest.inc"

template<int S> static U lookup(int j, U r) {
    const U i = (U(j) << S) | r;
    return (cfg->lut[i >> 3] >> (i & 7)) & 1;
}

static U transform(U r, bool reverse) {
    for (int k=0; k<cfg->n; ++k) {
        const auto &op = cfg->ops[reverse ? cfg->n-1-k : k];
        r ^= ((r >> op[0]) & 1) << op[1];
    }
    return r;
}

static void convert(volatile U *t, bool reverse) {
    for (int k=0; k<cfg->n; ++k) {
        const auto &op = cfg->ops[reverse ? cfg->n-1-k : k];
        t[op[1]] ^= t[op[0]] & top;
    }
}

// One fixed implementation for all tours, including the return-to-origin control.
template<int S,bool Packed> static U readout(int j,U r) {
    if constexpr(Packed) return lookup<S>(j,r);
    return eval_b4_poly(j,r);
}
template<int S,bool Packed> __attribute__((noinline,noclone))
static U route(volatile U *t, U x, U y) {
    const bool active = S!=17 || (x >> 5)==4095;
    const U lo = active ? x & (S==17 ? 31 : 15) : 0;
    U acc = readout<S,Packed>(0,read_phase_reg(t,0,S));
    const auto *p = cfg->path[lo];
    const auto *end = p + cfg->len[lo];
    while (p != end) {
        int op = *p++;
        if (op >= 0) {
            t[op] ^= top;
        } else {
            if constexpr (S==17) {
                if (active) {
                    phase_apply_gl(t,0,S,fwd[-op-1]);
                    phase_apply_gl(t,0,S,inv[-op-1]);
                }
            }
            acc ^= readout<S,Packed>(-op,read_phase_reg(t,0,S));
        }
    }
    return y ^ (acc << 31);
}

template<int S> __attribute__((noinline,noclone))
static U guest(volatile U *t, U x, U y) {
    if constexpr (S==17) exec_b5_on_phase_tape(t,0,x,&y,0,0);
    if constexpr (S==11) y ^= exec_b4_p1_on_phase_tape(t,0,x) << 31;
    if constexpr (S==10) y ^= exec_ten(t,0,x) << 31;
    return y;
}

// Same guest body and GL pairs. Only the representation of phase bits differs.
namespace plane {
static inline U read_phase_reg(volatile U *t, U base, U n) {
    return t[base] & ((1U<<n)-1);
}
static inline void phase_xor_tape(volatile U *t, U base, U, U mask) {
    t[base] ^= mask;
}
#include "plane.inc"
}

// Fixture adapter. This involution swaps the s phase bits with s low positions
// in the first word. No bits are set to known values. Outside timed kernels.
template<int S> static void layout(U *t) {
    for (int i=0;i<S;++i) {
        U bit = ((t[0]>>i) ^ (t[i]>>31)) & 1;
        t[0] ^= bit<<i;
        t[i] ^= bit<<31;
    }
}

template<int S> __attribute__((noinline,noclone))
static U grouped(volatile U *t, U x, U y) {
    if constexpr (S==17) plane::exec_b5_on_phase_tape(t,0,x,&y,0,0);
    if constexpr (S==11) y ^= plane::exec_b4_p1_on_phase_tape(t,0,x) << 31;
    if constexpr (S==10) y ^= plane::exec_ten(t,0,x) << 31;
    return y;
}

struct Arm { const char *id; int plan; bool convert; bool anf=false; bool packed=false; };
constexpr Arm arms[] = {
    {"plane",0,false,false,true},{"plane_repeat",0,false,false,true},{"base",0,false},{"repeat",0,false},{"mask3",1,false},{"terms",2,false},
    {"mask3_io",1,true},{"terms_io",2,true},{"walk_star",3,false,true},
    {"walk_direct",4,false,true},{"walk_short",5,false,true},{"star",3,false},{"direct",4,false},{"short",5,false},
    {"geom",6,false},{"geom_io",6,true},{"gstar",7,false},{"star_repeat",3,false}
};

template<int S> static U execute(const Arm &arm, volatile U *t, U x, U y) {
    if (arm.packed) return grouped<S>(t,x,y);
    if (arm.convert) convert(t,false);
    y = arm.plan<3 ? guest<S>(t,x,y) :
        arm.anf ? route<S,false>(t,x,y) : route<S,true>(t,x,y);
    if (arm.convert) convert(t,true);
    return y;
}

static U shift(const Plan &p, int j, U x) {
    U z=0;
    if (j) for (int i=0; i<5; ++i) if ((x>>i)&1) z ^= p.a[j-1][i];
    return z;
}

template<int S> void check(const Plan *plans) {
    constexpr int n = S==17 ? 32 : 16, m = S==17 ? 5 : 4;
    constexpr U size = 1U<<S;
    // Independent subset transform of the original ANF, one byte per state.
    std::vector<uint8_t> refs((m+1)*size);
    for (int j=0; j<=m; ++j) {
        auto b = refs.data()+j*size;
        for (U i=plans->off[j]; i<plans->off[j+1]; ++i) b[plans->mon[i]] ^= 1;
        for (U d=1; d<size; d*=2)
            for (U r=0;r<size;++r) if (r&d) b[r]^=b[r^d];
    }
    for (int x=0;x<n;++x) for (U r=0;r<size;++r) {
        int parity=0;
        for (int j=0;j<=m;++j) parity ^= refs[j*size+(r^shift(*plans,j,x))];
        assert(parity==(x==n-1));
    }
    int wrong_basis=0, missing_readout=0;
    for (int i=0;i<8;++i) {
        cfg = plans+i;
        for (U r=0;r<size;++r) {
            U z = transform(r,false);
            assert(z<size && transform(z,true)==r);
            for (int j=0;j<=m;++j) {
                U v = i<3 ? eval_b4_poly(j,z) : lookup<S>(j,z);
                assert(v==refs[j*size+r]);
                if (i==1 && j==0) wrong_basis += (v!=refs[z]);
                if (i==0 && j==0) missing_readout += v;
            }
        }
        for (int x=0;x<n;++x) {
            for (int j=0;j<=m;++j)
                assert(shift(*cfg,j,x)==transform(shift(*plans,j,x),false));
            U pos=0, seen=1;
            for (int k=0;k<cfg->len[x];++k) {
                int op=cfg->path[x][k];
                if (op>=0) {
                    assert(op<S);
                    pos ^= 1U<<op;
                } else {
                    assert(-op<=m && !(seen&(1U<<-op)));
                    assert(pos==shift(*cfg,-op,x));
                    seen |= 1U<<-op;
                }
            }
            assert(pos==0 && seen==(1U<<(m+1))-1);
        }
    }
    assert(wrong_basis && missing_readout);
    std::fprintf(stderr,"S=%d unmatched basis=%d dropped f0=%d\n",S,wrong_basis,missing_readout);
}

template<int S> struct Case {
    U x, y, guard, t[S], end;
};

template<int S> Case<S> make_case(U x,U r,U seed) {
    Case<S> c{};
    c.x=x;
    c.y=seed;
    c.guard=0x12345678; c.end=0x87654321;
    for(int b=0;b<S;++b) {
        seed=1664525*seed+1013904223;
        c.t[b]=(seed & ~top) | (((r>>b)&1)<<31);
    }
    return c;
}

template<int S> U expected(const Case<S> &c) {
    return c.y ^ ((c.x == (S==17 ? 131071 : 15)) ? top : 0);
}

template<int S> void verify_all(const Plan *plans) {
    constexpr U size=1U<<S;
    std::mt19937 rng(S);
    for (auto arm:arms) {
        if (std::string_view(arm.id).find("repeat")!=std::string_view::npos) continue;
        if (arm.plan==2 && !plans[2].n) continue;
        cfg=plans+arm.plan;
        auto one=[&](U r,U x) {
            auto c=make_case<S>(x,r,rng()), original=c;
            if (arm.packed) {
                layout<S>(c.t);
                assert(plane::read_phase_reg(c.t,0,S)==r);
            }
            U y=execute<S>(arm,c.t,x,c.y);
            if (arm.packed) layout<S>(c.t);
            assert(y==expected(original) && c.guard==original.guard && c.end==original.end);
            assert(std::equal(c.t,c.t+S,original.t));
        };
        for(U r=0;r<size;++r) {
            for(U x=0;x<(S==17?32:16);++x) one(r,x+(S==17?131040:0));
            if constexpr(S==17) one(r,r%131040);
        }
    }
    std::fprintf(stderr,"S=%d exhaustive active tape checks passed\n",S);
}

template<int S> void bench(const Plan *plans,int rounds,bool inactive) {
    std::mt19937 rng(20261216+S+inactive);
    constexpr U size=1U<<S;
    constexpr U count=S==17?size:size*16;
    std::vector<Case<S>> original(count), permuted(count), cases(count);
    std::vector<U> outputs(count);
    std::vector<Arm> order;
    for(auto a:arms) if(a.plan!=2 || plans[2].n) order.push_back(a);
    for(int pass=-2;pass<rounds;++pass) {
        std::array<U,32> low;
        std::iota(low.begin(),low.end(),0);
        for(U i=0;i<count;++i) {
            if (S==17 && i%32==0) std::shuffle(low.begin(),low.end(),rng);
            U x = S==17 ? (inactive ? i%131040 : 131040+low[i%32]) : i/size;
            original[i]=make_case<S>(x,i%size,rng());
        }
        std::shuffle(original.begin(),original.end(),rng);
        permuted=original;
        for (auto &c:permuted) layout<S>(c.t);
        std::shuffle(order.begin(),order.end(),rng);
        for(auto arm:order) {
            cases=arm.packed ? permuted : original;
            cfg=plans+arm.plan;
            auto start=std::chrono::steady_clock::now();
            for(U i=0;i<count;++i) {
                auto &c=cases[i];
                outputs[i]=execute<S>(arm,c.t,c.x,c.y);
            }
            auto stop=std::chrono::steady_clock::now();
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
            for(U i=0;i<count;++i) {
                auto &c=cases[i], &o=original[i];
                if (arm.packed) layout<S>(c.t);
                assert(outputs[i]==expected(o) && c.guard==o.guard && c.end==o.end);
                assert(std::equal(c.t,c.t+S,o.t));
            }
            if(pass>=0) std::printf("%d %d %d %s %u %lld\n",S,inactive,pass,arm.id,count,(long long)ns);
        }
    }
    std::fflush(stdout);
}
template<int S> void run(const Plan *plans,int rounds,bool exhaustive) {
    check<S>(plans);
    if(exhaustive) verify_all<S>(plans);
    bench<S>(plans,rounds,false);
    if constexpr(S==17) bench<S>(plans,rounds,true);
}
#ifndef ADAPTER_TRIAL
int main(int argc,char **argv) {
    assert(argc==3);
    const int rounds=std::atoi(argv[1]);
    const bool exhaustive=std::atoi(argv[2])==1;
    run<10>(plans10,rounds,exhaustive);
    run<11>(plans11,rounds,exhaustive);
    run<17>(plans17,rounds,exhaustive);
}
#endif
