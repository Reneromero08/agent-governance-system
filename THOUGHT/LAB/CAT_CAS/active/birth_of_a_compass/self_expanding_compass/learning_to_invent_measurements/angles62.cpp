/*
FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, the locked finite families, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B audit62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
*/
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using Mask = std::uint64_t;
using Triple = std::uint32_t;
using Split = std::array<Mask,3>;

struct Game {
    std::vector<Triple> questions, worlds;
    std::vector<Split> bank;
    size_t size = 0;
    std::uint64_t roots = 0, thirds = 0, fourths = 0;

    const Split& dots(size_t a, size_t b) const {
        return bank[a*size+b];
    }

    // The first reading carries no invariant information. For each
    // legal pair, classify worlds by the dot product (+1,0,-1).
    void prepare() {
        size = questions.size();
        if (worlds.empty() || worlds.size()>63) throw std::runtime_error("size");
        bank.resize(size*size);
        for (size_t a=0; a<size; ++a) {
            for (size_t b=0; b<a; ++b) {
                Split s{};
                for (size_t i=0; i<worlds.size(); ++i) {
                    int x = std::popcount(worlds[i]&questions[a]);
                    int y = std::popcount(worlds[i]&questions[b]);
                    int angle = std::abs(x-y);
                    s[angle==3?1:angle] |= Mask{1}<<i;
                }
                bank[a*size+b] = bank[b*size+a] = s;
            }
        }
    }

    // An orthogonal observation is a second axis. Its dot product
    // splits the zero-dot class along the first axis in two.
    std::array<Mask,4> partition(Mask w,size_t axis,size_t other,size_t q) const {
        const auto& d = dots(axis,q);
        Mask mid = w&d[1];
        Mask plus = other==size ? mid : mid&dots(other,q)[0];
        return {w&d[0],w&d[2],plus,mid^plus};
    }

    bool last(Mask w,size_t a,size_t b,size_t c) {
        if (std::popcount(w)<=1) return true;
        size_t other = (w&dots(a,b)[1]) ? b : (w&dots(a,c)[1]) ? c : size;
        if (std::popcount(w)>(other==size ? 3 : 4)) return false;
        for (size_t q=0; q<size; ++q) {
            if (q==a || q==b || q==c) continue;
            ++fourths;
            auto leaves = partition(w,a,other,q);
            if (std::all_of(leaves.begin(),leaves.end(),
                    [](Mask x){return (x&(x-1))==0;})) return true;
        }
        return false;
    }

    bool next(Mask w,size_t a,size_t b) {
        if (std::popcount(w)<=1) return true;
        size_t other = (w&dots(a,b)[1]) ? b : size;
        for (size_t c=0; c<size; ++c) {
            if (c==a || c==b) continue;
            ++thirds;
            auto groups = partition(w,a,other,c);
            std::sort(groups.begin(),groups.end(),
                [](Mask x,Mask y){return std::popcount(x)>std::popcount(y);});
            bool ok = true;
            for (Mask sub:groups) {
                if (!last(sub,a,b,c)) {ok=false;break;}
            }
            if (ok) return true;
        }
        return false;
    }

    bool possible() {
        // The first two probes are an unordered pair. No answer can
        // steer probe two because the first alone has one orbit.
        for (size_t a=0; a<size; ++a) {
            for (size_t b=0; b<a; ++b) {
                ++roots;
                auto groups = dots(a,b);
                if (std::popcount(groups[0])>10 || std::popcount(groups[2])>10 ||
                    std::popcount(groups[1])>16) continue;
                std::sort(groups.begin(),groups.end(),
                    [](Mask x,Mask y){return std::popcount(x)>std::popcount(y);});
                if (next(groups[0],a,b) && next(groups[1],a,b) && next(groups[2],a,b))
                    return true;
            }
        }
        return false;
    }
};

int main() {
    int j,n,m,k,total;
    Triple y;
    while (std::cin>>j>>n>>m>>k>>total>>y) {
        if (n!=17 || m!=9 || k!=5 || total!=33) return 2;
        std::vector<Triple> wire(total);
        for (auto& q:wire) if (!(std::cin>>q)) return 3;
        std::set<Triple> excluded(wire.begin(),wire.end());
        Game g;
        for (Triple x=0;x<(1u<<n);++x) {
            int h = std::popcount(x);
            if (h==3 && !excluded.contains(x)) g.questions.push_back(x);
            if (h>k) continue;
            Triple t = 0;
            for (int l=0;l<m;++l) t |= (std::popcount(wire[l]&x)%2)<<l;
            if (t==y) g.worlds.push_back(x);
        }
        g.prepare();
        bool ok = g.possible();
        std::cout<<j<<' '<<g.worlds.size()<<' '<<g.size<<' '<<ok<<' '
                 <<g.roots<<' '<<g.thirds<<' '<<g.fourths<<std::endl;
    }
}
