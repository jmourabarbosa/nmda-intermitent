import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
sys.argv=['x']; import sbi_group as G, sbi_model as M
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200,'legend.frameon':False})
G.TAG='wide'; q,y,w=G.combined('stpd'); names=list(M.PRIOR['stpd']); lim=[np.log(M.PRIOR['stpd'][k]) for k in ('tau_f','tau_d','U')]
rng=np.random.default_rng(0); n=int(1/(w**2).sum()); k=rng.choice(len(w),40000,p=w)
print('sets',len(w),'ess',n,'largest weight',w.max().round(3))
fig,ax=plt.subplots(1,3,figsize=(13,3.8))
T={}
for a,p,l,x,u in zip(ax,('tau_f','tau_d','U'),lim,('facilitation time constant (ms)','depression time constant (ms)','U'),(' ms',' ms','')):
    t=q[:,names.index(p)]; T[p]=t; e=np.linspace(*l,16); h=np.histogram(t,e,weights=w)[0]
    B=np.array([np.histogram(t[rng.choice(len(t),n,p=w)],e)[0]/n for _ in range(2000)]); L,H=np.percentile(B,(2.5,97.5),axis=0)
    a.bar(np.exp(e[:-1]),h,np.diff(np.exp(e)),align='edge',color='#1baf7a',alpha=.5,lw=0,label='posterior')
    a.vlines(np.exp((e[1:]+e[:-1])/2),L,H,color='#1baf7a',lw=1,label='sampling uncertainty, 95%')
    a.axhline(1/len(h),color='#999999',ls='--',lw=1,label='prior')
    md,lo,hi=np.exp(np.percentile(t[k],(50,2.5,97.5))); f='{:.2f}' if p=='U' else '{:.0f}'
    a.axvline(md,color='#333333',lw=1.5,label='median')
    a.set(xscale='log',xlim=np.exp(l),xlabel=x,ylabel='posterior probability per bin',title=f'{f.format(md)}{u} ({f.format(lo)}–{f.format(hi)})')
    tk=[v for v in ((.02,.05,.1,.2,.5) if p=='U' else (2,10,50,100,200,500,1000,3000)) if np.exp(l[0])<=v<=np.exp(l[1])*1.01]; a.set_xticks(tk,tk); a.minorticks_off()
    print(p,'median, 95%',md,lo,hi)
ax[0].legend(fontsize=7.5,loc='upper left')
P=lambda f:w[f].sum().round(3); td=np.exp(T['tau_d']); tf=np.exp(T['tau_f'])
print('P(tau_d<20)',P(td<20),'P(tau_d>100)',P(td>100),'>200',P(td>200),'P(tau_f<300)',P(tf<300),'<500',P(tf<500))
print('weighted correlations (tau_f, tau_d, U)\n',np.cov(np.array(list(T.values())),aweights=w)/np.sqrt(np.outer(*[np.diag(np.cov(np.array(list(T.values())),aweights=w))]*2)))
fig.tight_layout(); fig.savefig('cache/sbi/depression_posterior.png')
