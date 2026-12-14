/* Seven fixed permutations interleaved with six input XORs.

FRAME: calibration
CONSTRUCTION INPUTS: cumulative matrices, polynomial masks
VERIFICATION INPUTS: exhaustive truth and restoration checks
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
*/
#include <openssl/evp.h>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Word = uint32_t;
using Row = vector<Word>;

static void check(bool ok) {
    if (!ok) throw runtime_error("circuit invariant");
}
static Word read_num() {
    Word x;
    check(bool(cin >> x));
    return x;
}
static Word act(const Row& matrix, Word x) {
    Word y=0;
    for (auto c: matrix) {
        if (x&1) y^=c;
        x>>=1;
    }
    check(x==0);
    return y;
}

struct Hash {
    EVP_MD_CTX *md=EVP_MD_CTX_new();
    Hash() { check(md && EVP_DigestInit_ex(md,EVP_sha256(),nullptr)==1); }
    void add(const Row &a) {
        check(EVP_DigestUpdate(md,a.data(),a.size()*sizeof(Word))==1);
    }
    string digest() {
        unsigned char out[EVP_MAX_MD_SIZE];
        unsigned n=0;
        check(EVP_DigestFinal_ex(md,out,&n)==1 && n==32);
        string result;
        const char *abc="0123456789abcdef";
        for (unsigned i=0;i<n;++i) {
            result+=abc[out[i]>>4];
            result+=abc[out[i]&15];
        }
        return result;
    }
    ~Hash() { EVP_MD_CTX_free(md); }
};

int main() {
    const Word s=read_num(),m=read_num();
    check(s==13 && m==5);
    const Word size=1u<<s, clean=size>>m, states=size*clean;
    Row step[2][6], rev[2][6], offsets(5);
    for (int p=0;p<2;++p) {
        Row previous(s,0);
        for (int j=0;j<6;++j) {
            Row mat(s,0);
            if (j<5) for (auto &v:mat) v=read_num();
            if (j<5 && p) offsets[j]=act(mat,size-(1u<<m));
            Row change(s);
            for (Word i=0;i<s;++i) change[i]=mat[i]^previous[i];
            previous=mat;
            auto &forward=step[p][j], &inverse=rev[p][j];
            forward.resize(size);
            inverse.assign(size,size);
            for (Word x=0;x<size;++x) {
                Word z=act(change,x);
                check(z<size && inverse[z]==size);
                inverse[z]=x;
                forward[x]=z;
                if (!j) check(z==x);
            }
        }
    }
    check(step[0][5]==step[1][5]);
    Row f[6];
    for (auto &fn:f) {
        Row terms(read_num());
        for (auto &t:terms) {
            t=read_num();
            check(t<size);
        }
        for (Word x=0;x<size;++x) {
            Word y=0;
            for (auto t:terms) y^=Word((x&t)==t);
            fn.push_back(y);
        }
    }
    // Compile each gate before ever reading an input. Low s bits are
    // dirty, next s-m clean, top bit an XOR toggle on the existing output.
    Row gate[7];
    for (auto &g:gate) g.reserve(states);
    for (Word t=0;t<states;++t) {
        Word b=t&(size-1), c=t>>s, diff=c^(b>>m);
        gate[0].push_back(b+(diff<<s)+states*f[0][b]);
        for (int j=0;j<5;++j) {
            Word h=j?c:diff, p=Word(h==clean-1);
            Word z=step[p][j][b];
            Word emit=p ? f[j+1][z^offsets[j]] : (j==1 ? f[0][z] : 0u);
            Word u=rev[p][j+1][z];
            if (j==4) h^=u>>m;
            gate[j+1].push_back(u+(h<<s)+states*emit);
        }
        gate[6].push_back(step[0][5][b]+(diff<<s));
    }
    for (auto &g:gate) {
        vector<unsigned char> visited(states);
        for (auto t:g) check(t<2*states && !visited[t&(states-1)]++);
    }
    Hash before,after;
    uint64_t wrong_drop=0,wrong_restore=0,runs=0;
    Row expected(size),observed(size);
    for (Word x=0;x<size;++x) for (Word initial:{0u,states}) {
        for (Word loan=0;loan<size;++loan) {
            Word t=gate[0][loan]^initial;
            for (int j=1;j<=5;++j)
                t=gate[j][(t&(states-1))^x]^(t&states);
            Word broken=gate[6][t&(states-1)]^(t&states);
            t=gate[6][(t&(states-1))^x]^(t&states);
            Word want=initial^((x==size-1)?states:0);
            check(t==(loan|want));
            wrong_drop+=((t^(states*f[0][loan]))&states)!=want;
            wrong_restore+=(broken&(states-1))!=loan;
            expected[loan]=loan|initial;
            observed[loan]=t^((x==size-1)?states:0);
            ++runs;
        }
        before.add(expected);
        after.add(observed);
    }
    cout << "{\"runs\":" << runs << ",\"gates\":" << 7*states
         << ",\"wrong_drop\":" << wrong_drop << ",\"wrong_restore\":" << wrong_restore
         << ",\"before\":\"" << before.digest() << "\",\"sha256\":\""
         << after.digest() << "\"}" << endl;
}
