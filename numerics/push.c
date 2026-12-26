/* transport a signed density along the classical pendulum map (kicks of length h) and deposit it (cloud in cell). gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC */
#include <math.h>
#include <stdlib.h>
#include <string.h>
static inline void cub(double t,double*w){double u=1-t;w[0]=u*u*u/6;w[1]=(3*t*t*t-6*t*t+4)/6;w[2]=(3*u*u*u-6*u*u+4)/6;w[3]=t*t*t/6;}
/* c: B-spline coefficients of W on nq x np, origin q0,p0, steps dq,dp ; points: centre (xc,pc) + u eu + s es */
double push(const double*c,long nq,long np,double q0,double p0,double dq,double dp,double xc,double pc,double u0,double hu,long nu,double s0,double hs,long ns,int steps,double h,double*D,long nx,long ny,double x0,double y0,double dx,double dy){
 const double r=sqrt(0.5);double lost=0;enum{B=256};
 #pragma omp parallel reduction(+:lost)
 {double*E=calloc(nx*ny,sizeof(double));
 #pragma omp for schedule(dynamic,8)
 for(long j=0;j<ns;j++){double s=s0+hs*j;double X[B],P[B],V[B];
  for(long i0=0;i0<nu;i0+=B){long m=nu-i0<B?nu-i0:B;int any=0;
   for(long k=0;k<m;k++){double u=u0+hu*(i0+k);double x=xc+r*(u-s),p=pc+r*(u+s);X[k]=x;P[k]=p;double a=(x-q0)/dq,b=(p-p0)/dp;long ia=(long)floor(a),ib=(long)floor(b);double v=0;
    if(ia>=1&&ib>=1&&ia<nq-2&&ib<np-2){double wa[4],wb[4];cub(a-ia,wa);cub(b-ib,wb);for(int e=0;e<4;e++){const double*row=c+(ia-1+e)*np+ib-1;v+=wa[e]*(wb[0]*row[0]+wb[1]*row[1]+wb[2]*row[2]+wb[3]*row[3]);}}
    V[k]=v*hu*hs;if(fabs(v)>1e-7)any=1;}
   if(!any)continue;
   for(int t=0;t<steps;t++){
    #pragma omp simd
    for(long k=0;k<m;k++){P[k]-=h*sin(X[k]);X[k]+=h*P[k];}}
   for(long k=0;k<m;k++){double a=(X[k]-x0)/dx,b=(P[k]-y0)/dy;long ia=(long)floor(a),ib=(long)floor(b);if(ia<0||ib<0||ia>=nx-1||ib>=ny-1){lost+=fabs(V[k]);continue;}double f=a-ia,g=b-ib;double*o=E+ia*ny+ib;o[0]+=V[k]*(1-f)*(1-g);o[1]+=V[k]*(1-f)*g;o[ny]+=V[k]*f*(1-g);o[ny+1]+=V[k]*f*g;}
  }}
 #pragma omp critical
 for(long k=0;k<nx*ny;k++)D[k]+=E[k];
 free(E);}
 return lost;}
