"""Figure 2: pendulum, excess of the entropy growth over the mean net stretching, beyond the proven time window.
Reads fig2_data.csv; writes fig2.pdf, fig2.png."""
import csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.5,'font.family':'serif','mathtext.fontset':'cm','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42})
H=[(1e-2,r'$\hbar=10^{-2}$','#6da7ec','o'),(10**-2.5,r'$\hbar=10^{-2.5}$','#4a90dd','D'),(1e-3,r'$\hbar=10^{-3}$','#2a78d6','s'),(10**-3.5,r'$\hbar=10^{-3.5}$','#104281','^')]
R=[{k:(float(v) if v else None) for k,v in r.items()} for r in csv.DictReader(open('fig2_data.csv'))]
fig,ax=plt.subplots(figsize=(3.4,2.75)); hd=[]
for h,lab,c,m in H:
    r=sorted((r for r in R if abs(np.log(r['hbar']/h))<.01),key=lambda r:r['t'])
    l,=ax.plot([a['sigma_exp_t'] for a in r],[a['excess_quantum'] for a in r],color=c,marker=m,ms=4.4,lw=.7,label=lab,zorder=3); hd.append(l)
    k=[a for a in r if a['excess_classical_flow'] is not None]
    ax.plot([a['sigma_exp_t'] for a in k],[a['excess_classical_flow'] for a in k],color='#222222',marker=m,ms=6.6,mfc='none',mew=.8,ls='none',zorder=4)
hd.append(plt.Line2D([],[],color='#222222',marker='o',ms=6.6,mfc='none',mew=.8,ls='none',label='classical flow only'))
ax.axhline(0,color='#777777',lw=.8,zorder=1)
ax.set_xlabel(r'$\sigma e^{t}$',labelpad=1); ax.set(xscale='log',ylabel=r'excess $\Delta S_W-\int\;\Lambda_tQ_0\,dz$',ylim=(-.03,.28)); ax.legend(handles=hd,frameon=False,loc='upper left',fontsize=8,handlelength=1.5,labelspacing=.35); ax.tick_params(length=3)
fig.tight_layout(pad=.3); fig.savefig('fig2.pdf'); fig.savefig('fig2.png',dpi=250)
