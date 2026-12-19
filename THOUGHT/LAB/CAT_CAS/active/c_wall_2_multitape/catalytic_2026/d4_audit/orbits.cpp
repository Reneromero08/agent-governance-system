// Exhaustive kernel census for the binary five-shift experiment.
// FRAME: calibration
// CARRIER: catalytic_tape
// REPRO: python -B run.py census
// MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
// CORE_TARGET: Q31 and Q34, finite four-bit kernel classification
// BRANCH_STATUS: OPEN
// OFF_MOONSHOT: finite binary shifts, no hardware claim
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
using namespace std;
using Word = uint16_t;
using Space = array<Word, 7>;
using Letters = array<uint8_t, 16>;
using Perm = array<uint8_t, 5>;
constexpr unsigned order = 20160 * 120;
constexpr unsigned universe = 65536;

static void check(bool ok) {
    if (!ok) throw runtime_error("orbit consistency check failed");
}

// Tail slots are stored low to high. Slot four is the implicit XOR.
static unsigned extend(unsigned x) {
    return x | (((x ^ (x >> 4) ^ (x >> 8) ^ (x >> 12)) & 15) << 16);
}

static bool admissible(Word w) {
    unsigned t = extend(w), occupied = 0;
    for (unsigned i = 0; i < 5; ++i)
        if ((t >> (4*i)) & 15) occupied |= 1u << i;
    for (unsigned a = (occupied - 1) & occupied; a; a = (a - 1) & occupied) {
        unsigned sum = 0;
        for (unsigned i = 0; i < 5; ++i)
            if ((a >> i) & 1) sum ^= (t >> (4*i)) & 15;
        if (!sum) return true; // proper nonempty dependence
    }
    return false;
}

struct Action {
    Letters table;
    Perm shift;
    Word operator()(Word x) const {
        unsigned t = extend(x);
        return table[(t >> shift[0]) & 15] | (table[(t >> shift[1]) & 15] << 4)
             | (table[(t >> shift[2]) & 15] << 8) | (table[(t >> shift[3]) & 15] << 12);
    }
};
static vector<Action> group;
static vector<unsigned> to_seed[universe];
static bool good[universe];

static void build_group(Letters f = {}, int n = 1) {
    if (n < 16) {
        for (int c = 1; c < 16; ++c) {
            if (find(f.begin(), f.begin()+n, c) != f.begin()+n) continue;
            for (int i = 0; i < n; ++i) f[i+n] = f[i] ^ c;
            build_group(f, n*2);
        }
        return;
    }
    Perm p{0,4,8,12,16};
    do { group.push_back({f,p}); } while (next_permutation(p.begin(), p.end()));
}

static void prepare() {
    group.reserve(order);
    build_group();
    check(group.size() == order);
    int count = 0;
    for (unsigned w = 1; w < universe; ++w) count += good[w] = admissible(w);
    check(count == 30525);
    // Partition eligible words into group orbits. Save every action sending
    // a word back to the smallest word of its orbit.
    for (unsigned w = 1; w < universe; ++w) if (good[w] && to_seed[w].empty()) {
        for (unsigned i = 0; i < order; ++i) {
            const auto &a = group[i];
            Action inv{};
            for (int j = 0; j < 16; ++j) inv.table[a.table[j]] = j;
            for (int j = 0; j < 5; ++j) inv.shift[a.shift[j]/4] = 4*j;
            Word v = inv(w);
            check(v >= w && good[v] && a(v) == w);
            to_seed[v].push_back(i);
        }
    }
}

static Space reduced(const Space &s, int n, const Action &g) {
    Space out{};
    for (int i = 0; i < n; ++i) {
        Word x = g(s[i]);
        for (int j = 0; j < i; ++j) x = min<int>(x,x^out[j]);
        for (int j = 0; j < i; ++j) out[j] = min<int>(out[j],out[j]^x);
        int k = i;
        while (k && out[k-1] < x) { out[k] = out[k-1]; --k; }
        out[k] = x;
    }
    return out;
}

using Span = array<Word, 128>;
static Span span_of(const Space &b, int n) {
    Span t{};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < (1<<i); ++j) t[j+(1<<i)] = t[j]^b[i];
    return t;
}

// Restrict to transformations that send a word of the largest represented
// orbit to its seed. The choice is invariant and the subset is nonempty.
// Ties between words use ALL choices. Each transformation occurs once per
// tied word orbit, so retain only one orbit by using the seed as tie-break.
static pair<Space,unsigned> classify(const Space &b, int n) {
    const auto t = span_of(b,n);
    pair<size_t,Word> key{order+1,0};
    for (int i = 1; i < (1<<n); ++i) {
        const auto &v = to_seed[t[i]];
        check(!v.empty());
        key = min(key, make_pair(v.size(),group[v[0]](t[i])));
    }
    Space best{};
    unsigned stab = 0;
    for (int i = 1; i < (1<<n); ++i) {
        const auto &v = to_seed[t[i]];
        if (v.size() != key.first || group[v[0]](t[i]) != key.second) continue;
        for (unsigned id : v) {
            Space image = reduced(b,n,group[id]);
            if (!stab || image < best) { best = image; stab = 1; }
            else if (image == best) ++stab;
        }
    }
    check(stab && order % stab == 0);
    return {best, order/stab};
}

int main(int argc, char **argv) {
    prepare();
    if (argc == 2 && string(argv[1]) == "identify") {
        int n;
        while (cin >> n) {
            check(n >= 1 && n <= 6);
            Space b{};
            for (int j = 0; j < n; ++j) check(bool(cin >> b[j]));
            auto hit = classify(b,n);
            for (int j = 0; j < n; ++j) cout << hit.first[j] << (j+1==n?'\n':' ');
        }
        return 0;
    }
    check(argc == 1);
    map<Space,unsigned> current{{Space{},1}};
    for (int d = 0; d < 7; ++d) {
        map<Space,unsigned> next;
        map<Space,uint64_t> incidences;
        uint64_t edges = 0, total = 0;
        for (const auto &[b, mass] : current) {
            auto t = span_of(b,d);
            unsigned mask = 0;
            for (int j = 0; j < d; ++j) mask |= 1u << (31-__builtin_clz(unsigned(b[j])));
            for (unsigned v = 1; v < universe; ++v) {
                if (v & mask || !good[v]) continue;
                int i = 1;
                while (i < (1<<d) && good[t[i]^v]) ++i;
                if (i < (1<<d)) continue;
                Space ext = b;
                ext[d] = v;
                auto [rep, size] = classify(ext,d+1);
                auto [it, inserted] = next.emplace(rep,size);
                check(inserted || it->second == size);
                incidences[rep] += mass;
                edges += mass;
            }
        }
        for (const auto &[b,mass] : next) {
            check(incidences.at(b) == uint64_t(mass)*((2u<<d)-1));
            total += mass;
            cout << d+1 << ' ' << mass;
            for (int j = 0; j <= d; ++j) cout << ' ' << b[j];
            cout << '\n';
        }
        cerr << "dim " << d+1 << " classes " << next.size() << " labeled " << total
             << " incidence " << edges << endl;
        cout.flush();
        current.swap(next);
    }
    check(current.empty());
}
