#include <cstdio>
#include <vector>
#include <set>
using namespace std;
struct Hit{int r,m,g,row,n,v[4];};
int main(){int N,H,R,M,over;scanf("%d%d%d%d%d",&N,&H,&R,&M,&over);
 vector<int> cost(N+H),on(N+H);for(int i=0;i<N+H;i++)scanf("%d%d",&cost[i],&on[i]);
 vector<vector<Hit>> rows(R);for(int j=0;j<M;j++){Hit h;scanf("%d%d%d%d%d",&h.r,&h.m,&h.g,&h.row,&h.n);for(int k=0;k<h.n;k++)scanf("%d",&h.v[k]);rows[h.row].push_back(h);}
 vector<int> occ(100000);int clock=0;
 auto score=[&](){int s=0,mask=0;for(int i=0;i<N+H;i++)if(on[i]){s-=cost[i];if(i>=N)mask|=1<<(i-N);}int nr=0,nh=0;for(int i=0;i<N+H;i++)if(on[i]){if(i<N)nr++;else nh++;}
 auto gamma=[](unsigned k){return 2*(31-__builtin_clz(k+1))+1;};
 s-=gamma(nr)+gamma(nh)-2;if(mask)s-=over;
 for(auto &row:rows){++clock;for(auto &h:row)if(on[h.r]&&!(h.m&~mask)){bool ok=true;for(int j=0;j<h.n;j++)if(occ[h.v[j]]==clock)ok=false;if(ok){s+=h.g;for(int j=0;j<h.n;j++)occ[h.v[j]]=clock;}}}return s;};
 for(int phase=1;phase<2;phase++){
 int curr=score();while(true){int best=curr,w=-1;for(int i=0;i<N+(phase?H:0);i++){on[i]^=1;int s=score();on[i]^=1;if(s>best){best=s;w=i;}}if(w<0)break;on[w]^=1;curr=best;}
 printf("%d",curr);for(int i=0;i<N+H;i++)if(on[i])printf(" %d",i);puts("");fflush(stdout);}
}
