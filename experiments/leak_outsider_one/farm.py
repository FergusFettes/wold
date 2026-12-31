"""Is the cool-July signal only farming? Peat soils (subgroup 10) in LandIS building borings, England and Wales, on squares that are also building squares of the peat map. Expected first: if farming made it, July's effect falls by half or more on rough ground."""
import sys; sys.argv=['x']; sys.path.insert(0,__import__('os').path.expanduser('~/orchestrator/hillwater/evidence/outsider'))
from ceil import *
from sklearn.linear_model import LogisticRegression
import collections
def table(p):
    with open(p) as f: next(f); return [json.loads(l) for l in f]
s=table(__import__('os').path.expanduser('~/orchestrator/tree-lib/landis/AUGERsite.build.jsonl')); idx={(a,b):i for i,(a,b) in enumerate(zip(r,c))}; deg=np.degrees(np.arctan(slope))
rows=[(idx[k],str(q['SUBGROUP']).startswith('10'),str(q['LANDUSE'] or '').lower()) for q in s if q['EASTING'] and q['SUBGROUP'] and (k:=(1229-int(q['NORTHING'])//1000,int(q['EASTING'])//1000)) in idx]
i=np.array([q[0] for q in rows]); pt=np.array([q[1] for q in rows]); lu=np.array([q[2] for q in rows]); on=sp[i]>400
print('borings',len(i),'with over 400 mm to spare',on.sum(),'peat',pt[on].sum()); print(collections.Counter(lu[on]).most_common(25))
rough=np.array([any(w in v for w in('rough','moor','heath','bog','upland','semi-nat')) for v in lu]); farm=np.array([any(w in v for w in('arable','ley','cereal','permanent','grassland','crop','root')) and not q for v,q in zip(lu,rough)])
def fit(k):
    X=np.c_[sp[i[k]]/100,T[i[k],6],np.sqrt(deg[i[k]])]; return LogisticRegression(C=100,max_iter=500).fit(X,pt[k]).coef_[0]
rng=np.random.default_rng(1)
for n_,q in(('all',on),('rough',on&rough),('farmed',on&farm)):
    k=np.flatnonzero(q); bl=(r[i[k]]//20)*100+c[i[k]]//20; v=np.unique(bl); G=[k[bl==a] for a in v]; o=[]
    if pt[k].sum()<20: print(n_,len(k),'peat',pt[k].sum(),'too few'); continue
    for _ in range(200):
        d=np.concatenate([G[a] for a in rng.integers(len(G),size=len(G))])
        if pt[d].sum()>5: o.append(fit(d))
    lo,hi=np.quantile(o,[.05,.95],axis=0); m_=fit(k); print(f'{n_:7s} n {len(k)} peat {pt[k].sum()} blocks {len(v)} | log odds +100 mm {m_[0]:+.2f} ({lo[0]:+.2f} to {hi[0]:+.2f}) | +1 degC July {m_[1]:+.2f} ({lo[1]:+.2f} to {hi[1]:+.2f}) | slope {m_[2]:+.2f} ({lo[2]:+.2f} to {hi[2]:+.2f})')
    print('     peat % by July <13, 13-14, 14-15, >15:',[(round(100*pt[k][w_].mean(),1),int(w_.sum())) if (w_:=(T[i[k],6]>=a)&(T[i[k],6]<b)).sum()>20 else '-' for a,b in((0,13),(13,14),(14,15),(15,20))])
