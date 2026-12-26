/* mean of Lambda_t/t over the torus for the kicked map, for the right side of figure 1. usage: lyap K nx T */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
int main(int c,char**v){double K=atof(v[1]);int n=atoi(v[2]);long T=atol(v[3]);double tot[64]={0};int nt=0;long ts[64];for(long t=1;t<=T;t=t<40?t+1:t*2)ts[nt++]=t;double pos=0;
#pragma omp parallel for reduction(+:tot[:64],pos)
for(int i=0;i<n*n;i++){double x=2*M_PI*(i%n+.5)/n,p=2*M_PI*(i/n+.5)/n,a=1,b=0,e=0,d=1,l=0;int k=0;for(long t=1;t<=T;t++){double q=K*cos(x);e+=q*a;d+=q*b;a+=e;b+=d;p=fmod(p+K*sin(x),2*M_PI);x=fmod(x+p,2*M_PI);double f=sqrt(a*a+b*b+e*e+d*d);l+=log(f);a/=f;b/=f;e/=f;d/=f;if(t==ts[k]){double L=l>20?l:.5*acosh(fmax(1,exp(2*l)/2));tot[k++]+=L;if(t==ts[nt-1])pos+=L/t>0.01;}}}
for(int k=0;k<nt;k++)printf("%ld %.6f\n",ts[k],tot[k]/n/n/ts[k]);fprintf(stderr,"fraction with rate > 0.01: %.3f\n",pos/n/n);}
