"""What do wold's bogs answer to, beside the mapped ones? Same squares, same logistic form."""
import sys; sys.argv=['x']; sys.path.insert(0,__import__('os').path.expanduser('~/orchestrator/hillwater/evidence/outsider'))
from ceil import *
from sklearn.linear_model import LogisticRegression
w=np.load('grown.npz'); tight=np.asarray(z['p_tight']).reshape(len(at),-1)[ok][:,0].astype(float)
idx={(a,b):i for i,(a,b) in enumerate(zip(r,c))}; j=np.array([idx.get((a,b),-1) for a,b in zip(w['r'],w['c'])]); k=j>=0; j=j[k]
deg=np.degrees(np.arctan(slope)); X=np.c_[sp/100,T[:,6],np.sqrt(deg),tight][j]
V=dict(mapped=y[j].astype(float),**{n:w[n][k] for n in w.files[3:]})
b_=g[j]; rows=[np.flatnonzero(b_==v) for v in np.unique(b_)]; rng=np.random.default_rng(1); draws=[np.concatenate([rows[i] for i in rng.integers(len(rows),size=len(rows))]) for _ in range(150)]
def fit(ix,t):  # shares as weights
    A=np.r_[X[ix],X[ix]]; return LogisticRegression(C=100,max_iter=500).fit(A,np.r_[np.ones(len(ix)),np.zeros(len(ix))],sample_weight=np.r_[t[ix],1-t[ix]]+1e-9).coef_[0]
print('log odds of bog for: +100 mm spare rain | +1 degC July | + root of slope | tight by wold; 90 % over blocks')
al=np.arange(len(j))
for n,t in V.items():
    q=np.quantile([fit(d,t) for d in draws],[.05,.95],axis=0); m_=fit(al,t); print(f'{n:24s}',' | '.join(f'{a:+.2f} ({lo:+.2f} to {hi:+.2f})' for a,lo,hi in zip(m_,*q)))
print('share bog by July warmth, squares with spare rain over 600 mm:'); s6=sp[j]>600
B=[(0,11.5),(11.5,12.5),(12.5,13.5),(13.5,14.5),(14.5,20)]; print(' '*24,B,[int((s6&(T[j,6]>=a)&(T[j,6]<b)).sum()) for a,b in B])
for n,t in V.items(): print(f'{n:24s}',[round(100*t[s6&(T[j,6]>=a)&(T[j,6]<b)].mean(),1) for a,b in B])
print('and by tight, same squares:',{n:[round(100*t[s6&(tight[j]==v)].mean(),1) for v in(0,1)] for n,t in V.items()})
# lime front
q=np.random.default_rng(0); n=200000; d=q.choice([.45,.6,.68,.48,.65,1.1,.4,.5,.65],n); C=q.uniform(.2,.4,n); rho=q.uniform(1.5,1.8,n)*1000; sol=np.exp(q.uniform(np.log(.18),np.log(.40),n)); yr=q.uniform(11000,16000,n)
f=d*rho*C/(1-C)/sol/yr*1000; print('water past the lime front, mm a year, 5/50/95 %',np.quantile(f,[.05,.5,.95]).round(0))
