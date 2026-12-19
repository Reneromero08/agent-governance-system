// Construct an unrestricted parity contradiction one degree at a time.
// FRAME: calibration
// CARRIER: catalytic_tape
// REPRO: python -B run.py
// MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
// CORE_TARGET: Q31 and Q34, check every address of every unrestricted table
// BRANCH_STATUS: OPEN
// OFF_MOONSHOT: exact finite five-shift systems
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
using namespace std;
using Bits = uint64_t;
using Row = vector<Bits>;
using Flags = vector<uint8_t>;
static int wt(int x) { return __builtin_popcount(x); }
static void check(bool ok) {
    if (!ok) throw runtime_error("parity certificate check failed");
}
static void flip(Row &row, int v) { row[v/64] ^= Bits(1)<<(v%64); }
static int high(const Row &row, int w) {
    while (w>=0 && !row[w]) --w;
    return w<0 ? -1 : w*64+63-__builtin_clzll(row[w]);
}
static void add(Row &a, const Row &b, int w) {
    for (int j = 0; j <= w; ++j) a[j] ^= b[j];
}

struct Proof {
    int s, n;
    int cols[5][4]{}, shifts[5][16]{};
    Flags selected, err;
    vector<int> masks[17], index, exterior[4][16];

    explicit Proof(int width) : s(width), n(1<<s), selected(n*16), err(4*n), index(n) {
        for (int r = 0; r < n; ++r) {
            auto &ms = masks[wt(r)];
            index[r] = int(ms.size());
            ms.push_back(r);
        }
        for (int j = 0; j < 4; ++j) {
            for (int &v : cols[j]) check(bool(cin>>v) && v>=0 && v<n);
            exterior[j][0] = {0};
            for (int l = 1; l < 16; ++l) {
                int a = cols[j][__builtin_ctz(l)];
                shifts[j][l] = shifts[j][l&(l-1)] ^ a;
                Flags p(n);
                for (int t : exterior[j][l&(l-1)])
                    for (int u = a & ~t; u; u &= u-1) p[t|(u&-u)] ^= 1;
                for (int t : masks[wt(l)]) if (p[t]) exterior[j][l].push_back(t);
            }
        }
    }

    void cube(int l, int k) {
        for (int x = l;; x = (x-1)&l) {
            for (int r = k;; r = (r-1)&k) {
                selected[x*n+r] ^= 1;
                if (!r) break;
            }
            if (!x) break;
        }
    }

    // Project the current selection onto actual addresses, then take the
    // upper subset transform. Entry I pairs with the readout monomial r_I.
    int residual() {
        int first = s+1;
        fill(err.begin(),err.end(),0);
        for (int j = 0; j < 4; ++j) {
            auto block = err.data()+j*n;
            for (int x = 0; x < 16; ++x) {
                int sh = shifts[j][x];
                for (int r = 0; r < n; ++r) block[r^sh] ^= selected[x*n+r];
            }
            for (int b = 1; b < n; b *= 2)
                for (int r = 0; r < n; r += b*2)
                    for (int u = 0; u < b; ++u) block[r+u] ^= block[r+u+b];
            for (int i = 0; i < n; ++i) if (block[i]) first = min(first,wt(i));
        }
        return first;
    }

    // A cube (L,K) has zero pairing below |L|+|K|. At that degree its
    // entries are exterior minors on L times the unshifted K. Require K
    // nonempty so the AND target parity cannot change.
    bool correct(int d) {
        const int m = int(masks[d].size()), count = 4*m, words = (count+63)/64;
        Row goal(words), used(words), row(words), history(words);
        for (int j = 0; j < 4; ++j)
            for (int r : masks[d]) if (err[j*n+r]) flip(goal,j*m+index[r]);
        vector<Row> pivot(count), parents(count);
        vector<pair<int,int>> source(count);
        for (int len = 1; len <= min(4,d-1); ++len) {
            for (int l = 1; l < 16; ++l) if (wt(l)==len) {
                for (int k : masks[d-len]) {
                    fill(row.begin(),row.end(),0);
                    fill(history.begin(),history.end(),0);
                    for (int j = 0; j < 4; ++j)
                        for (int z : exterior[j][l]) if (!(k&z)) flip(row,j*m+index[k|z]);
                    int p = count-1;
                    while ((p=high(row,p/64))>=0) {
                        if (pivot[p].empty()) {
                            pivot[p] = row;
                            parents[p] = history;
                            source[p] = {l,k};
                            break;
                        }
                        flip(history,p);
                        add(row,pivot[p],p/64);
                    }
                    while ((p=high(goal,words-1))>=0 && !pivot[p].empty()) {
                        flip(used,p);
                        add(goal,pivot[p],p/64);
                    }
                    if (p<0) {
                        // Every parent has a higher leading bit.
                        for (int i = 0; i < count; ++i) if ((used[i/64]>>(i%64))&1) {
                            cube(source[i].first,source[i].second);
                            add(used,parents[i],words-1);
                        }
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Standalone check, using only original columns and selected raw rows.
    bool verify() const {
        if (accumulate(selected.begin()+15*n,selected.end(),0)%2 != 1) return false;
        for (const auto &a : cols) {
            Flags parity(n);
            for (int x = 0; x < 16; ++x) {
                int sh = 0;
                for (int i = 0; i < 4; ++i) if ((x>>i)&1) sh ^= a[i];
                for (int r = 0; r < n; ++r) parity[r^sh] ^= selected[x*n+r];
            }
            if (any_of(parity.begin(),parity.end(),[](int x){return x;})) return false;
        }
        return true;
    }

    int solve() {
        cube(15,0);
        for (int d = 4; d <= s; ++d) {
            int first = residual();
            check(first >= d);
            if (first > s) break;
            if (first == d && !correct(d)) return -d; // unresolved, never called SAT
        }
        check(verify());
        selected[0] ^= 1;
        check(!verify());
        selected[0] ^= 1;
        selected[15*n] ^= 1;
        check(!verify());
        selected[15*n] ^= 1;
        return accumulate(selected.begin(),selected.end(),0);
    }
};

int main(int argc, char **argv) {
    bool raw = argc == 2 && string(argv[1]) == "raw";
    check(raw || argc == 1);
    int s;
    while (cin >> s) {
        check(s>=10 && s<=16);
        Proof cert(s);
        int size = cert.solve();
        if (raw) {
            check(size>0);
            cout.write(reinterpret_cast<const char *>(cert.selected.data()),cert.selected.size());
        } else cout << size << '\n';
    }
    check(cin.eof());
}
