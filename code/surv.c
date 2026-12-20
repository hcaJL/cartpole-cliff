// Max survival steps T(s) (number of +1 rewards) for CartPole-v1 dynamics (gymnasium, euler),
// capped at H: exhaustive search to depth D, then a linear controller rollout.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static const double G=9.8,MC=1.0,MP=0.1,TM=1.1,L=0.5,PML=0.05,F=10.0,TAU=0.02;
static const double THR=12*2*M_PI/360, XTHR=2.4;
static int H=200, D=10;
typedef struct {double x,xd,th,thd;} S;
static S step(S s,int a){
  double f=a?F:-F, c=cos(s.th), sn=sin(s.th);
  double tmp=(f+PML*s.thd*s.thd*sn)/TM;
  double tha=(G*sn-c*tmp)/(L*(4.0/3.0-MP*c*c/TM));
  double xa=tmp-PML*tha*c/TM;
  S n; n.x=s.x+TAU*s.xd; n.xd=s.xd+TAU*xa; n.th=s.th+TAU*s.thd; n.thd=s.thd+TAU*tha; return n;
}
static int term(S s){return s.x<-XTHR||s.x>XTHR||s.th<-THR||s.th>THR;}
static int ctrl(S s){return (0.5*s.xd+5*s.th+1.0*s.thd)>0;}
// steps survived from nonterminal s, at most rem
static int rollout(S s,int rem){int n=0;while(n<rem){s=step(s,ctrl(s));n++;if(term(s))break;}return n;}
static int rec(S s,int depth,int rem){ // s nonterminal; returns max rewards collectable, <= rem
  if(rem<=0) return 0;
  if(depth==D) return rollout(s,rem);
  int first=ctrl(s), best=0;
  for(int i=0;i<2;i++){int a=i?1-first:first; S n=step(s,a); int v=1; if(!term(n)) v+=rec(n,depth+1,rem-1);
    if(v>best)best=v; if(best>=rem)break;}
  return best;
}
int main(int argc,char**argv){
  if(argc>1)H=atoi(argv[1]); if(argc>2)D=atoi(argv[2]);
  S s; while(scanf("%lf %lf %lf %lf",&s.x,&s.xd,&s.th,&s.thd)==4){
    int q[2]; for(int a=0;a<2;a++){S n=step(s,a); q[a]=1; if(!term(n)) q[a]+=rec(n,0,H-1);}
    printf("%d %d\n",q[0],q[1]);
  }
}
