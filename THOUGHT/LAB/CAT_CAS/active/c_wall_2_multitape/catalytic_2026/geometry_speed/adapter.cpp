/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-width execution under changes of basis
BRANCH_STATUS: OPEN
OFF_MOONSHOT: host calibration of finite binary linear shifts with Boolean readouts
*/
#define ADAPTER_TRIAL
#include "bench.cpp"

// Diagnostic only. The codec also touches low positions of the first word.
// Keep these timings separate from the s-position-only experiment.
template<int S> static void compare(const Plan *plans) {
    cfg = plans;
    constexpr U size=1U<<S;
    constexpr U count=S==17?size:size*16;
    std::mt19937 rng(11813+S);
    std::vector<Case<S>> input(count), data(count), packed(count);
    std::vector<U> output(count);
    std::array<int,4> arms2={0,1,2,3};
    for(int pass=-2;pass<31;++pass) {
        std::array<U,32> low;
        std::iota(low.begin(),low.end(),0);
        for(U i=0;i<count;++i) {
            if (S==17 && i%32==0) std::shuffle(low.begin(),low.end(),rng);
            U x = S==17 ? 131040+low[i%32] : i/size;
            input[i]=make_case<S>(x,i%size,rng());
        }
        std::shuffle(input.begin(),input.end(),rng);
        packed=input;
        for(auto &c:packed) layout<S>(c.t);
        std::shuffle(arms2.begin(),arms2.end(),rng);
        for(int arm:arms2) {
            data=arm==1 ? packed : input;
            auto start=std::chrono::steady_clock::now();
            for(U i=0;i<count;++i) {
                auto &c=data[i];
                if(arm==2) layout<S>(c.t);
                output[i]=(arm==0 || arm==3) ? guest<S>(c.t,c.x,c.y) : grouped<S>(c.t,c.x,c.y);
                if(arm==2) layout<S>(c.t);
            }
            auto stop=std::chrono::steady_clock::now();
            for(U i=0;i<count;++i) {
                auto &c=data[i], &o=input[i];
                if(arm==1) layout<S>(c.t);
                assert(output[i]==expected(o) && c.guard==o.guard && c.end==o.end);
                assert(std::equal(c.t,c.t+S,o.t));
            }
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
            const char *names[]={"base","plane","adapter","repeat"};
            if(pass>=0) std::printf("%d 0 %d %s %u %lld\n",S,pass,names[arm],count,(long long)ns);
        }
    }
    std::fflush(stdout);
}

int main() {
    compare<10>(plans10);
    compare<11>(plans11);
    compare<17>(plans17);
}
