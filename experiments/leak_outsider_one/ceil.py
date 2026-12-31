"""Building part of the peat map only (part 1, less the Fylde box). Expected before running: floor adds about 0.01 AUC and 2 points right; till's edge 100-300 mm wetter than hard rock's."""
import sys, numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
W=__import__('os').path.expanduser('~/worldtree/personal/wold/')
z=np.load(W+'out/evaporation-peat/in-sun-upfar.npz'); u=np.load(W+'out/ground-units/units-3.npz'); m=np.load(W+'checks/data/peat_map.npz')
at=z['at']; r,c=at.T; km=1230-r
ok=(m['part'][r,c]==1)&~((c>=325)&(c<=355)&(km>=420)&(km<=455))
S=lambda k: np.asarray(z[k]).reshape(len(at),-1)
P,E,T=[S(k).astype(float) for k in('k_pr','k_sun','k_tas')]
ok&=np.isfinite(P).all(1)&np.isfinite(E).all(1)&np.isfinite(S('p_slope')[:,0])
r,c,km=r[ok],c[ok],km[ok]; P,E,T=P[ok],E[ok],T[ok]
slope,h,far,wet=[S(k)[ok][:,0].astype(float) for k in('p_slope','p_height','p_to_channel','p_wetness')]
y=(m['percent'][r,c]>=50).astype(int); share=m['percent'][r,c]/100.
rock,drift=u['rock_unit'][r,c].astype(int),u['drift_unit'][r,c].astype(int)
rn,dn=list(u['rock_names']),list(u['drift_names'])
sp=(P-E).sum(1); summer=(P-E)[:,3:9].sum(1)
g=np.unique(np.c_[r//50,c//50],axis=0,return_inverse=True)[1].ravel()
clim=np.c_[P.sum(1),E.sum(1),sp,summer,(P-E)[:,5:8].sum(1),T.mean(1),T[:,6],T[:,0]]; land=np.c_[slope,h,far,wet]
if __name__=='__main__':
    print('squares',len(y),'mapped %',round(100*y.mean(),2),'peat drift',(drift==6).sum(),'of which mapped',round(y[drift==6].mean(),2),'slope quantiles',np.quantile(slope,[.1,.5,.9]).round(2))
    def cv(X,cat,use,seeds=(0,)):
        out=np.zeros((len(seeds),use.sum())); gg=g[use]
        for s in seeds:
            q=np.random.default_rng(s).permutation(g.max()+1)[gg]
            for a,b in GroupKFold(8).split(X[use],y[use],q):
                out[s,b]=H(max_iter=120,learning_rate=.06,min_samples_leaf=60,l2_regularization=1,categorical_features=cat,random_state=s).fit(X[use][a],y[use][a]).predict_proba(X[use][b])[:,1]
        return out
    def right(p,t): k=t.sum(); return 100*t[np.argsort(-p,kind='stable')[:k]].mean()
    d2=np.where(drift==6,0,drift); fl=np.c_[rock,d2]
    base=np.c_[clim,land]
    regions={'all':np.ones(len(y),bool),'north of 550 km':km>550,'south of 550 km':km<=550}
    for title,keep in(('peat drift called none',np.ones(len(y),bool)),('squares with peat drift dropped',drift!=6)):
        print('\n##',title)
        res={}
        for n,X,cat in(('climate',clim,None),('climate+land',base,None),('climate+land+floor',np.c_[base,fl],[base.shape[1],base.shape[1]+1]),('climate+land+shuffled floor',np.c_[base,fl[np.random.default_rng(9).permutation(len(y))]],[base.shape[1],base.shape[1]+1])):
            res[n]=cv(X,cat,keep)
        t=y[keep]; gg=g[keep]
        for rg,q in regions.items():
            q=q[keep]; print(rg,'n',q.sum(),'mapped',round(100*t[q].mean(),1),'| rain-evap right',round(right(sp[keep][q],t[q]),1))
            for n,p in res.items(): print(f"   {n:30s} AUC {np.mean([roc_auc_score(t[q],v[q]) for v in p]):.3f} logloss {np.mean([log_loss(t[q],v[q]) for v in p]):.3f} right {np.mean([right(v[q],t[q]) for v in p]):.1f}")
        a,b=res['climate+land'].mean(0),res['climate+land+floor'].mean(0); rows=[np.flatnonzero(gg==i) for i in np.unique(gg)]; rng=np.random.default_rng(1); o=[]
        for _ in range(300):
            ix=np.concatenate([rows[i] for i in rng.integers(len(rows),size=len(rows))]); o.append([right(b[ix],t[ix])-right(a[ix],t[ix]),roc_auc_score(t[ix],b[ix])-roc_auc_score(t[ix],a[ix])])
        print('floor adds: right',round(right(b,t)-right(a,t),2),np.quantile([v[0] for v in o],[.05,.95]).round(2),'AUC',np.quantile([v[1] for v in o],[.05,.5,.95]).round(4))
        if title.startswith('peat drift called'): np.savez(sys.argv[1],r=r,c=c,clim=res['climate'].mean(0),land=a,floor=b)
