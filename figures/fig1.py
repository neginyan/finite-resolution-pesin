"""Figure 1: growth of the Wehrl entropy of coherent states of the kicked rotor.
Reads fig1_data.csv (from fig1_data.py, torus.py), lyap_K5.txt, lyap_K05.txt (from lyap.c); writes fig1.pdf, fig1.png."""
import csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.5,'font.family':'serif','mathtext.fontset':'cm','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42})
H=[('1e-2',r'$\hbar=10^{-2}$','#6da7ec','o'),('1e-3',r'$\hbar=10^{-3}$','#2a78d6','s'),('1e-4',r'$\hbar=10^{-4}$','#104281','^')]
R=list(csv.DictReader(open('fig1_data.csv'))); ink,mute='#222222','#777777'
col=lambda K,h,c:np.array([float(r[c]) for r in R if float(r['K'])==K and r['hbar']==h])
ly={5.:np.loadtxt('lyap_K5.txt'),.5:np.loadtxt('lyap_K05.txt')}; rate={k:v[-1,1] for k,v in ly.items()}
fig,ax=plt.subplots(1,2,figsize=(7.05,2.75))
for h,lab,c,m in H:
    t,S,e=col(5.,h,'t'),col(5.,h,'mean_growth'),col(5.,h,'standard_error')
    ax[0].plot(t,S,color=c,marker=m,ms=4.2,lw=1.3,label=lab,zorder=3); ax[1].plot(t,S/t,color=c,marker=m,ms=4.2,lw=1.3,zorder=3)
    t,S=col(.5,h,'t'),col(.5,h,'mean_growth'); s=np.isin(t,[1,2,3,4,6,8,12,16,24,32,40]); ax[1].plot(t[s],S[s]/t[s],color=c,marker=m,ms=4.2,lw=1.3,zorder=3)
t,L=col(5.,'1e-2','t'),col(5.,'1e-2','mean_Lambda_t')
ax[0].fill_between(t,L-np.log(2),L,color='#dddddd',lw=0,zorder=1); ax[0].plot(t,L,color=mute,lw=1,ls='--',zorder=2)
ax[0].annotate(r'$\int\;\Lambda_t\,d\mu$',(6.4,L[5]+.8),color=ink,ha='right')
ax[0].plot([6.6,9.6],[1.6,1.6+3*rate[5.]],color=ink,lw=1); ax[0].annotate('slope\n'+r'$\int\;\Sigma^+\,d\mu$',(8.7,3.3),color=ink,va='top',ha='left')
ax[0].set(xlabel='number of kicks $t$',ylabel=r'mean growth of $S_W$',xlim=(.6,10.8),ylim=(0,10.4),title='(a) $K=5$'); ax[0].legend(frameon=False,loc='upper left',handlelength=1.8,fontsize=8.5)
for k in (5.,.5):
    l=ly[k]; s=l[:,0]<=45; ax[1].plot(l[s,0],l[s,1],color=mute,lw=1,ls='--',zorder=2); ax[1].axhline(rate[k],color=ink,lw=1,zorder=1)
ax[1].annotate('$K=5$',(4.6,.80),color=ink,ha='right',va='top',fontsize=9.5)
ax[1].annotate('$K=0.5$',(1.9,.235),color=ink,ha='left',va='bottom',fontsize=9.5)
ax[1].annotate(r'$\int\;\Sigma^+d\mu=%.3f$'%rate[5.],(44,rate[5.]+.03),color=ink,ha='right',va='bottom',fontsize=8)
ax[1].annotate(r'$\frac{1}{t}\int\;\Lambda_t\,d\mu$',(1.5,1.40),color=ink,ha='left')
ax[1].set(xscale='log',xlabel='number of kicks $t$',ylabel=r'mean growth of $S_W$ divided by $t$',xlim=(.9,45),ylim=(0,1.6),title='(b) growth rates'); ax[1].set_xticks([1,2,5,10,20,40]); ax[1].set_xticklabels(['1','2','5','10','20','40']); ax[1].minorticks_off()
for a in ax: a.title.set_fontsize(9); a.tick_params(length=3)
fig.tight_layout(w_pad=2,pad=.3); fig.savefig('fig1.pdf'); fig.savefig('fig1.png',dpi=200)
print(rate, 'K=0.5 at t=40:',{h:round(col(.5,h,'mean_growth')[-1]/col(.5,h,'t')[-1],3) for h,*_ in H})
