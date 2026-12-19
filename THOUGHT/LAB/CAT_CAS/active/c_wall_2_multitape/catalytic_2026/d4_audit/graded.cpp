// Boolean ANF elimination, retaining every lower-degree term.
// FRAME: calibration
// CARRIER: catalytic_tape
// REPRO: python -B run.py
// MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
// CORE_TARGET: Q31 and Q34, compare the leading system with bounded readouts
// BRANCH_STATUS: OPEN
// OFF_MOONSHOT: finite binary five-shift equations
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using Bits = uint64_t;
using Map = array<array<int,4>,4>;
static int wt(int x) { return __builtin_popcount(x); }
static void check(bool ok) {
    if (!ok) throw runtime_error("graded system check failed");
}

struct Layout {
    int n, stride, leading;
    vector<int> mon, eq, slot, index;
    vector<Bits> pool;
    explicit Layout(int s) : n(1<<s), index(16*n,-1) {
        // Eliminate all degree-four equations first. Variable zero is RHS.
        // Give lower-degree variables higher pivot priority in later blocks.
        mon.push_back(0);
        slot.push_back(0);
        for (int d = 4; d >= 1; --d) {
            for (int j = 3; j >= 0; --j)
                for (int i = 1; i < n; ++i) if (wt(i)==d) {
                    mon.push_back(i);
                    slot.push_back(j);
                }
            for (int l = 1; l < 16; ++l)
                for (int k = 0; k < n; ++k) if (wt(k)+wt(l)==d) {
                    int v = k*16+l;
                    index[v] = int(eq.size());
                    eq.push_back(v);
                }
            if (d == 4) leading = int(eq.size());
        }
        stride = (int(mon.size())+63)/64;
        pool.resize(eq.size()*stride);
    }

    Bits *row(int i) { return pool.data()+size_t(i)*stride; }

    void assemble(const Map &a) {
        fill(pool.begin(),pool.end(),0);
        row(index[15])[0] = 1;
        // Value bit x of coord[i] is (A_j x)_i. For each nonempty
        // translated subset J of I, Mobius-transform the pointwise product
        // to x coefficients. The unshifted register mask is K = I minus J.
        // J empty cancels exactly against the x=0 table.
        vector<int> product(n), anf(n), coord(16);
        int previous = -1;
        for (int v = 1; v < int(mon.size()); ++v) {
            int j = slot[v];
            if (j != previous) {
                fill(coord.begin(),coord.end(),0);
                for (int x = 0; x < 16; ++x) {
                    int u = 0;
                    for (int i = 0; i < 4; ++i) if (x>>i&1) u ^= a[j][i];
                    while (u) { coord[__builtin_ctz(u)] |= 1<<x; u &= u-1; }
                }
                product[0] = 65535;
                for (int k = 1; k < n; ++k) {
                    int z = product[k] = product[k&(k-1)] & coord[__builtin_ctz(k)];
                    z ^= (z & 0x5555)<<1;
                    z ^= (z & 0x3333)<<2;
                    z ^= (z & 0x0f0f)<<4;
                    anf[k] = z ^ ((z & 255)<<8);
                }
                previous = j;
            }
            int i = mon[v];
            for (int h = i; h; h = (h-1)&i)
                for (int z = anf[h]; z; z &= z-1) {
                    int e = index[16*(i^h)+__builtin_ctz(z)];
                    check(e >= 0);
                    row(e)[v/64] ^= Bits(1)<<(v%64);
                }
        }
    }

    // Solve and evaluate the degree-bounded witness on the entire Boolean cube.
    void replay(const Map &a, const vector<int> &pivot) {
        vector<Bits> sol(stride);
        vector<uint8_t> tables(4*n);
        sol[0] = 1;
        for (int v = 1; v < int(mon.size()); ++v) if (pivot[v]>=0) {
            auto p = row(pivot[v]);
            Bits sum = 0;
            for (int i = 0; i <= v/64; ++i) sum ^= p[i]&sol[i];
            if (__builtin_parityll(sum)) {
                sol[v/64] |= Bits(1)<<(v%64);
                tables[slot[v]*n+mon[v]] = 1;
            }
        }
        for (int b = 1; b < n; b *= 2)
            for (int i = 0; i < 4*n; i += 2*b)
                for (int k = 0; k < b; ++k) tables[i+b+k] ^= tables[i+k];
        for (int x = 0; x < 16; ++x) {
            int shift[4]{};
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k) if ((x>>k)&1) shift[j] ^= a[j][k];
            for (int r = 0; r < n; ++r) {
                int z = 0;
                for (int j = 0; j < 4; ++j)
                    z ^= tables[j*n+r] ^ tables[j*n+(r^shift[j])];
                check(z == (x==15));
            }
        }
    }

    // 0 = D4 inconsistent, 1 = D4 passes but lower terms fail, 2 = verified.
    int solve(const Map &a) {
        assemble(a);
        vector<int> pivot(mon.size(),-1);
        for (int i = 0; i < int(eq.size()); ++i) {
            Bits *p = row(i);
            int w = stride-1;
            for (;;) {
                while (w >= 0 && !p[w]) --w;
                if (w < 0) break;
                int v = 64*w+63-__builtin_clzll(p[w]);
                if (!v) return i < leading ? 0 : 1;
                if (pivot[v]<0) { pivot[v] = i; break; }
                const Bits *q = row(pivot[v]);
                for (int k = 0; k <= w; ++k) p[k] ^= q[k];
            }
        }
        replay(a,pivot);
        return 2;
    }
};

int main() {
    int s;
    while (cin >> s) {
        check(10<=s && s<=16);
        Map a;
        for (auto &c : a) for (int &v : c) check(bool(cin>>v) && 0<=v && v<(1<<s));
        Layout test(s);
        cout << test.solve(a) << '\n';
    }
    check(cin.eof());
}
