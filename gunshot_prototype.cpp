// Reference prototype for GUNSHOT_SIM_PLAN.md stages 1 and 2 (.308 rifle). Rough code: use for behavior, not style.
// Build: g++ -O3 -march=native -o proto gunshot_prototype.cpp   Run: ./proto 620 0.002  (burn coefficient, cell size in m)
// Prints ballistics for a sweep of burn coefficients, then writes time/pressure (s, Pa) at 0.5, 1 and 3 m to m*.txt
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdlib>
using namespace std; const double PI=M_PI;
struct IB{double pmax,v,p,T,rho,z,t;};
// lumped Noble-Abel + Vieille, Lagrange gradient
IB interior(double C,double m,double V0,double A,double L,double B,double n,double f,double g,double b,double rs,double T0,double loss,double pr){
 double x=0,v=0,z=0,t=0,pm=0,P=5e6,dt=1e-7,Eh=0;
 z=0.01;
 while(x<L&&t<0.01){
  double V=V0+A*x-C*(1-z)/rs-C*z*b;
  double E=C*z*f/(g-1)-(1+loss)*(0.5*(m*1.05+C/3)*v*v);
  P=max(1e5,(g-1)*E/V); pm=max(pm,P);
  double Pb=P/(1+C/(3*m))/(1+C/(6*m))*(1+C/(6*m)); // base pressure approx
  z=min(1.0,z+dt*B*pow(P/1e8,n)*sqrt(max(0.05,1-z*0.6)));
  if(P>pr||v>0){v+=dt*A*(Pb-(x<0.01?pr:0.0))/(m*1.05); v=max(v,0.0);}
  x+=v*dt;t+=dt;}
 double V=V0+A*L; double E=C*z*f/(g-1)-(1+loss)*(0.5*(m*1.05+C/3)*v*v);
 double R=f/T0; double Pm=(g-1)*E/(V-C*b); return {pm,v,Pm,Pm*(V-C*b)/(C*R),C/V,z,t};
}
int main(int c,char**a){
 double A=PI/4*pow(7.82e-3,2)*0.98,Lb=0.559,V0=3.5e-6,C=2.85e-3,m=10.9e-3,g=1.24;
 for(double B=600;B<=2600;B+=200){auto r=interior(C,m,V0,A,Lb,B,0.85,1.0e6,g,1e-3,1600,2900,0.25,25e6);
  printf("B%4.0f pmax %.0f MPa v %.0f m/s pmuz %.1f MPa T %.0f K z %.2f t %.2f ms\n",B,r.pmax/1e6,r.v,r.p/1e6,r.T,r.z,r.t*1e3);}
 if(c<2)return 0;
 double B=atof(a[1]),dx=atof(a[2]);auto r=interior(C,m,V0,A,Lb,B,0.85,1.0e6,g,1e-3,1600,2900,0.25,25e6);
 int nb=lround(0.61/dx); double Rm=3.3; int N=nb+int(Rm/dx); double r0=sqrt(A/(4*PI));
 auto area=[&](int i){double x=(i-nb)*dx;return x<=0?A:4*PI*(r0+x)*(r0+x);};
 vector<double>Af(N+1),V(N);for(int i=0;i<=N;i++)Af[i]=area(i);
 for(int i=0;i<N;i++){double x0=(i-nb)*dx; V[i]=i<nb?A*dx:4*PI/3*(pow(r0+x0+dx,3)-pow(r0+x0,3));}
 double V0fix=1; (void)V0fix;
 vector<double>q(N),mo(N),e(N),G(N),p(N),u(N);// G=1/(g-1)
 for(int i=0;i<N;i++){bool in=i<nb;double rh=in?C/(V0+A*Lb):1.204,uu=in?r.v*(i+.5)/nb:0,pp=in?r.p:101325;G[i]=in?1/(g-1):2.5;q[i]=rh;mo[i]=rh*uu;e[i]=pp*G[i]+.5*rh*uu*uu;}
 vector<double>F0(N+1),F1(N+1),F2(N+1),F3(N+1),us(N+1);
 double t=0;int steps=0;struct M{double r;double pk=0,tp=0,tz=0,arr=0,mn=0;FILE*f;};vector<M>ms={{0.5},{1},{3}};for(auto&k:ms){char s[32];sprintf(s,"m%.1f.txt",k.r);k.f=fopen(s,"w");}
 while(t<0.022){double sm=0;for(int i=0;i<N;i++){u[i]=mo[i]/q[i];p[i]=max(1.0,(e[i]-.5*mo[i]*u[i])/G[i]);sm=max(sm,fabs(u[i])+sqrt((1+1/G[i])*p[i]/q[i]));}
  double dt=.45*dx/sm;
  auto mm=[](double a,double b){return a*b<=0?0:(fabs(a)<fabs(b)?a:b);};
  #define SL(w,i) ((i)>0&&(i)<N-1?mm(w[i]-w[(i)-1],w[(i)+1]-w[i]):0)
  for(int j=0;j<=N;j++){double rl,ul,pl,gl,rr,ur,pr,gr;
   if(j>0){int i=j-1;rl=q[i]+.5*SL(q,i);ul=u[i]+.5*SL(u,i);pl=p[i]+.5*SL(p,i);gl=G[i];}
   if(j<N){rr=q[j]-.5*SL(q,j);ur=u[j]-.5*SL(u,j);pr=p[j]-.5*SL(p,j);gr=G[j];}
   if(j==0){rl=rr;ul=-ur;pl=pr;gl=gr;} if(j==N){rr=rl;ur=ul;pr=pl;gr=gl;}
   double cl=sqrt((1+1/gl)*pl/rl),cr=sqrt((1+1/gr)*pr/rr),Sl=min(ul-cl,ur-cr),Sr=max(ul+cl,ur+cr);
   double Ss=(pr-pl+rl*ul*(Sl-ul)-rr*ur*(Sr-ur))/(rl*(Sl-ul)-rr*(Sr-ur));
   auto fl=[&](double R,double U,double P,double g_,double S,bool L){double E=P*g_+.5*R*U*U;double f0=R*U,f1=R*U*U+P,f2=U*(E+P);
     if(L?Sl<0:Sr>0){double k=R*(S-U)/(S-Ss);f0+=S*(k-R);f1+=S*(k*Ss-R*U);f2+=S*(k*(E/R+(Ss-U)*(Ss+P/(R*(S-U))))-E);}F0[j]=f0;F1[j]=f1;F2[j]=f2;};
   if(Ss>=0)fl(rl,ul,pl,gl,Sl,true);else fl(rr,ur,pr,gr,Sr,false);
   us[j]=Ss;}
  for(int i=0;i<N;i++){double k=dt/V[i];double nr=q[i]-k*(Af[i+1]*F0[i+1]-Af[i]*F0[i]);
   // gamma: quasi-conservative G advection
   double gL=i?G[i-1]:G[i],gR=i<N-1?G[i+1]:G[i];F3[i]=G[i]-dt/dx*(max(us[i],0.0)*(G[i]-gL)+min(us[i+1],0.0)*(gR-G[i]));
   mo[i]+=-k*(Af[i+1]*F1[i+1]-Af[i]*F1[i])+k*p[i]*(Af[i+1]-Af[i]);e[i]-=k*(Af[i+1]*F2[i+1]-Af[i]*F2[i]);q[i]=nr;}
  for(int i=0;i<N;i++)G[i]=F3[i];
  t+=dt;steps++;
  for(auto&k:ms){double P=p[nb+int(k.r/dx)]-101325;if(!k.arr&&P>500)k.arr=t;if(P>k.pk){k.pk=P;k.tp=t;}if(k.arr&&!k.tz&&t>k.tp&&P<0)k.tz=t;k.mn=min(k.mn,P);if(steps%4==0)fprintf(k.f,"%g %g\n",t,P);}
  if(!(p[nb]>0)){puts("nan");return 1;}}
 printf("steps %d cells %d\n",steps,N);
 for(auto&k:ms)printf("r=%.1f m peak %.0f Pa = %.1f dB, arrive %.2f ms, positive phase %.2f ms, min %.0f Pa\n",k.r,k.pk,20*log10(k.pk/2e-5),k.arr*1e3,(k.tz-k.arr)*1e3,k.mn);
}
