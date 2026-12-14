/* Standalone lower-bound cross-check. No model input or Python data.

FRAME: calibration
CONSTRUCTION INPUTS: all binary tuples with sum zero
VERIFICATION INPUTS: proper zero subsums, all three-spaces in a slice
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
*/
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using namespace std;
using Flat = array<int,7>;
using Pool = vector<int>;
static bool allowed[65536];
static uint64_t nodes[5], pairs_checked, six_spaces, seven_spaces;

// A nonzero word obstructs iff its nonzero slots form a minimal dependence.
// Test for a proper nonempty zero subsum directly, without a rank routine.
bool usable(int w) {
    int v[5] = {}, n = 0, total = 0;
    while (w) {
        if (w % 16) v[n++] = w % 16;
        total ^= w % 16;
        w /= 16;
    }
    if (total) v[n++] = total;
    for (int subset=1; subset+1 < (1<<n); ++subset) {
        int s = 0;
        for (int i=0; i<n; ++i) if (subset & (1<<i)) s ^= v[i];
        if (!s) return true;
    }
    return false;
}

set<Flat> slice() {
    Pool words;
    for (int x=1; x<4096; ++x) if (allowed[x]) words.push_back(x);
    set<Flat> flats;
    for (int a: words) for (int b: words) {
        if (a>=b || b>=(a^b) || !allowed[a^b]) continue;
        for (int c: words) {
            if (c<=(a^b) || c>=(a^c) || c>=(b^c) || c>=(a^b^c)) continue;
            if (allowed[a^c] && allowed[b^c] && allowed[a^b^c]) {
                Flat f{a,b,a^b,c,a^c,b^c,a^b^c};
                sort(f.begin(),f.end());
                flats.insert(f);
            }
        }
    }
    return flats;
}

// Use only row additions on the four input bits. No call permutations.
// Every image visited is another valid initial section.
size_t take_orbit(set<Flat>& rest, const Flat &first) {
    vector<Flat> stack{first};
    rest.erase(first);
    size_t n = 0;
    while (!stack.empty()) {
        Flat f = stack.back();
        stack.pop_back();
        ++n;
        for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) if (i!=j) {
            Flat g = f;
            for (int& x: g) x ^= ((x >> i) & 0x111) << j;
            sort(g.begin(),g.end());
            if (rest.erase(g)) stack.push_back(g);
        }
    }
    return n;
}

// L is the set of least representatives of usable nonzero cosets
// compatible with the chosen suffix of increasing pivots. The binary
// minimum map clears pivot columns and is linear. For the least remaining
// x in any solution, each other pair {y,y+x} must be present in L.
void visit(const Pool& L, int need) {
    ++nodes[need];
    if (need==2) six_spaces += L.size();
    if (need==1) {
        seven_spaces += L.size();
        return;
    }
    // Keep the positive control alive through dimension six.
    if (L.size() < size_t((1<<(need-1))-1)) return;
    static unsigned char has[5][65536];
    auto mark = has[need];
    for (int x: L) mark[x]=1;
    Pool child;
    child.reserve(L.size()/2);
    for (int x: L) {
        child.clear();
        for (int y: L) if (x<y && y<(x^y)) {
            ++pairs_checked;
            if (mark[x^y]) child.push_back(y);
        }
        if (!child.empty()) visit(child,need-1);
    }
    for (int x: L) mark[x]=0;
}

int main() {
    int count=0;
    for (int i=1; i<65536; ++i) count += allowed[i] = usable(i);
    auto rest = slice();
    size_t all = rest.size(), done=0;
    while (!rest.empty()) {
        auto f = *rest.begin();
        done += take_orbit(rest, f);
        Pool initial;
        for (int x=1; x<65536; ++x) if (allowed[x] &&
            all_of(f.begin(),f.end(),[x](int p){return x<(x^p) && allowed[x^p];}))
            initial.push_back(x);
        visit(initial,4);
    }
    if (done!=all || all==0) throw runtime_error("incomplete search");
    cout << "{\"allowed\":" << count << ",\"sections\":" << all
         << ",\"representatives\":" << nodes[4] << ",\"pairs\":" << pairs_checked
         << ",\"nonempty_children\":[" << nodes[3] << "," << nodes[2]
         << "," << nodes[1] << "],\"six_space_extensions\":" << six_spaces
         << ",\"seven_spaces\":" << seven_spaces << "}" << endl;
    return (seven_spaces || !six_spaces) ? 1 : 0;
}
