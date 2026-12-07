#include <cstdio>
#include <vector>
#include <algorithm>
#include <map>
#include <set>
using namespace std;
struct Hit{int r,g,row,n,v[4];};
int main(){
 int N,H,R,M,helper;scanf("%d%d%d%d%d",&N,&H,&R,&M,&helper);
 vector<int> dep(N),cost(N),on(N),dc(H);
 for(int i=0;i<N;i++)scanf("%d%d%d",&dep[i],&cost[i],&on[i]);
 for(auto &x:dc)scanf("%d",&x);
 vector<vector<Hit>> rows(R);vector<set<int>> touched(N);
 for(int j=0;j<M;j++){Hit a;scanf("%d%d%d%d",&a.r,&a.g,&a.row,&a.n);for(int k=0;k<a.n;k++)scanf("%d",&a.v[k]);rows[a.row].push_back(a);touched[a.r].insert(a.row);}
 vector<int> saved(R);vector<int> occupied(100000);int clock=0;
 auto rowgross=[&](int row){int g=0;clock++;for(auto &h:rows[row])if(on[h.r]){bool ok=true;for(int j=0;j<h.n;j++)if(occupied[h.v[j]]==clock)ok=false;if(ok){g+=h.g;for(int j=0;j<h.n;j++)occupied[h.v[j]]=clock;}}return g;};
 auto lib=[&](){int s=0;set<int> used;for(int i=0;i<N;i++)if(on[i]){s+=cost[i];if(dep[i]>=0)used.insert(dep[i]);}for(int d:used)s+=dc[d];return s+(used.empty()?0:helper);};
 for(int phase=0;phase<2;phase++){
 for(int iter=0;;iter++){
 for(int j=0;j<R;j++)saved[j]=rowgross(j);
 int old=lib(),best=0;vector<int> win;
 auto test=[&](vector<int> move){set<int> dirty;for(int i:move){on[i]^=1;dirty.insert(touched[i].begin(),touched[i].end());}int gain=old-lib();for(int row:dirty)gain+=rowgross(row)-saved[row];for(int i:move)on[i]^=1;if(gain>best){best=gain;win=move;}};
 for(int i=0;i<N;i++)if(phase||dep[i]<0)test({i});
 if(phase)for(int d=0;d<H;d++){vector<int> group;for(int i=0;i<N;i++)if(!on[i]&&dep[i]==d)group.push_back(i);if(group.size()>1)test(group);}
 if(!best)break;for(int i:win)on[i]^=1;
 }
 for(int i=0;i<N;i++)if(on[i])printf("%d ",i);puts("");fflush(stdout);
 }
}
