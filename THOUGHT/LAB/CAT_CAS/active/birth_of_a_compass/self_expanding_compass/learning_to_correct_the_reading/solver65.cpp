/*
FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
*/
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <tuple>
#include <vector>
using namespace std;
using Cost = long long;
using Bin = array<int,4>;
struct Live {
    // Spent rows contain 4*message + the constant shift (0 for a later fault).
    vector<int> clean, spent;
    int size() const {return int(clean.size()+spent.size());}
};
struct Split { Bin clean{}, spent{}; };
using Key = tuple<Cost,Cost,Cost,int>;
using Node = array<int,5>;
struct Builder {
    int m, n, k, width, layout, trust, square, screen;
    Cost budget;
    vector<int> pressure, cap, space;
    vector<vector<uint8_t>> values;
    vector<int> used;
    vector<Node> nodes;
    Cost visits=0, tests=0, labels=0, cuts=0, tried=0, discarded=0, copies=0, rejects=0;
    bool exhausted=false;
    // A relaxed game can split each row arbitrarily. Even there one
    // reply carries ceil(a/4) clean rows, plus the other rows as spent.
    void limits(){
        space={1}; cap={1};
        for(int r=0;r<k;r++){
            int a=4*cap.back();
            while(a+3*r*((a+3)/4)>space.back()) --a;
            space.push_back(4*space.back());
            cap.push_back(a);
        }
    }
    int anchor() {
        Key best={m+1,0,0,-1};
        for(int j=0;j<n;j++){
            Bin p{};
            for(int i=0;i<m;i++) ++p[values[i][j]];
            best=min(best,Key{*max_element(p.begin(),p.end()),
                               inner_product(p.begin(),p.end(),p.begin(),0LL),0,j});
        }
        int a=get<3>(best);
        for(auto &row:values){
            int bias=4-row[a];
            for(auto &v:row) v=(v+bias)&3;
        }
        used[a]=1;
        return a;
    }
    // A refused branch invalidates the entire policy. Children are
    // stored by actual reply, independent of exploration order.
    bool solve(const Live& s,int t,int& root){
        if(visits>=budget){exhausted=true;return false;}
        ++visits;
        int a=int(s.clean.size()), b=int(s.spent.size());
        if(!a && !b){root=0;return true;}
        if(a+b==1){root=-1-(a?s.clean[0]:s.spent[0]/4);return true;}
        if(!t || a*(1+3*t)+b>space[t] || (screen && a>cap[t])) return false;
        vector<Key> best;
        vector<Split> hist(2*n);
        int r=t-1;
        int mask=3;
        if(layout==1) mask=1;
        if(layout==2) mask=2;
        if(layout==3) mask=(t==k?2:1);
        if(layout==4) mask=((k-t)%2?1:2);
        for(int i:s.clean)
            for(int j=0;j<2*n;j++) ++hist[j].clean[values[i][j]];
        for(int u:s.spent)
            for(int j=0;j<2*n;j++) ++hist[j].spent[(values[u/4][j]+(u&3))&3];
        labels+=Cost(2*n)*s.size();
        for(int j=0;j<2*n;j++){
            if(used[j%n] || !(mask&(1<<(j/n)))) continue;
            tests++;
            const auto& h=hist[j];
            Cost peak=0, spread=0, live=0;
            bool legal=true;
            for(int y=0;y<4;y++){
                int x=h.clean[y], z=h.spent[y];
                if(a+3*r*x+z>space[r] || (screen && x>cap[r])){
                    legal=false;break;
                }
                Cost d=Cost(pressure[r])*x+z;
                if(square==2){
                    // Compare worst fractions of both remaining resources
                    // with a single common denominator. No floating ties.
                    peak=max({peak,Cost(a+3*r*x+z)*cap[r],Cost(x)*space[r]});
                }else peak=max(peak,d);
                spread+=d*d;
                live+=Cost(x)*x;
            }
            if(!legal){rejects++;continue;}
            best.emplace_back(square==1?spread:peak,square==1?peak:spread,live,j);
        }
        int count=min(width,int(best.size()));
        partial_sort(best.begin(),best.begin()+count,best.end());
        for(int i=0;i<count && !exhausted;i++){
            int j=get<3>(best[i]);
            tried++;
            array<Live,4> child;
            for(int x:s.clean)
                for(int y=0;y<4;y++){
                    if(values[x][j]==y) child[y].clean.push_back(x);
                    else child[y].spent.push_back(4*x);
                }
            for(int u:s.spent) child[(values[u/4][j]+(u&3))&3].spent.push_back(u);
            copies+=4*a+b;
            Bin order={0,1,2,3};
            auto weight=[&](int y){return (1+3*r)*int(child[y].clean.size())+
                                               int(child[y].spent.size());};
            sort(order.begin(),order.end(),[&](int p,int q){
                return pair{weight(p),p}>pair{weight(q),q};
            });
            size_t pos=nodes.size();
            nodes.push_back({j,0,0,0,0});
            used[j%n]=1;
            bool ok=true;
            for(int y:order){
                int id;
                if(!solve(child[y],r,id)){ok=false;break;}
                nodes[pos][y+1]=id;
            }
            used[j%n]=0;
            if(ok){root=int(pos)+1;return true;}
            ++cuts;
            discarded+=nodes.size()-pos;
            nodes.resize(pos);
        }
        return false;
    }
    int run(){
        if(!(cin>>m>>n>>k>>width>>layout>>trust>>square>>screen>>budget)
           || m<2 || m>100000 || k<2 || k>12 || n<k+1 || n>256) return 2;
        used.resize(n);
        pressure.resize(k);
        for(int& p:pressure) if(!(cin>>p) || p<0 || p>200) return 3;
        values.resize(m,vector<uint8_t>(2*n));
        for(auto &row:values) for(auto &v:row) {
            int x;
            if(!(cin>>x) || x<0 || x>=4) return 4;
            v=x;
        }
        limits();
        int ref=anchor(), root=0;
        Live initial;
        for(int i=0;i<m;i++){
            initial.clean.push_back(i);
            if(!trust) for(int d=1;d<=3;d++) initial.spent.push_back(4*i+d);
        }
        bool ok=solve(initial,k,root);
        cout<<ok<<" "<<ref<<" "<<root<<" "<<nodes.size()<<" "<<visits<<" "<<tests<<" "
            <<labels<<" "<<tried<<" "<<copies<<" "<<cuts<<" "<<discarded<<" "
            <<rejects<<" "<<exhausted<<" "<<cap.back()<<"\n";
        for(auto row:nodes) cout<<row[0]<<" "<<row[1]<<" "<<row[2]<<" "<<row[3]<<" "<<row[4]<<"\n";
        return 0;
    }
};
int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    return Builder{}.run();
}
