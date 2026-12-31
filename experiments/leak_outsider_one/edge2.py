"""Doubts on edge.py: (a) map blur at contacts, by squares deep inside a unit and further pairs; (b) a control where the floor must matter; (c) shift in mm with each 50 km block given its own level."""
import sys; sys.argv=['x']; sys.path.insert(0,__import__('os').path.expanduser('~/orchestrator/hillwater/evidence/outsider'))
from ceil import *
deg=np.degrees(np.arctan(slope))
F={'till':np.isin(drift,(1,12,14)),'sand, gravel':np.isin(drift,(2,5,8)),'granite':(drift==0)&np.isin(rock,(9,12,14)),'schist':(drift==0)&np.isin(rock,(13,23,24)),'mudstone, slate':(drift==0)&np.isin(rock,(4,5,21)),'sandstone':(drift==0)&np.isin(rock,(3,6,18,19,20,22)),'chalk, limestone':(drift==0)&np.isin(rock,(1,2)),'peat drift':drift==6}
N=list(F); fam=np.full(len(y),-1)
for i,k in enumerate(N): fam[F[k]]=i
# family of EVERY land square (ground maps are not shut), for the core test
R,Dd=u['rock_unit'].astype(int),u['drift_unit'].astype(int); A=np.full(R.shape,-1)
for i,(d,ro) in enumerate((((1,12,14),None),((2,5,8),None),((0,),(9,12,14)),((0,),(13,23,24)),((0,),(4,5,21)),((0,),(3,6,18,19,20,22)),((0,),(1,2)),((6,),None))): A[np.isin(Dd,d)&(True if ro is None else np.isin(R,ro))]=i
assert (A[r,c]==fam).all()
core=np.ones(len(y),bool)
for a in(-1,0,1):
    for b in(-1,0,1): core&=A[np.clip(r+a,0,1229),np.clip(c+b,0,659)]==fam
idx={(a,b):i for i,(a,b) in enumerate(zip(r,c))}
def pairs(i0,i1,use,rad,seed=1):
    d=[];bl=[];off=[(a,b) for a in range(-rad,rad+1) for b in range(-rad,rad+1) if 0<a*a+b*b<=rad*rad]
    for i in np.flatnonzero((fam==i0)&use&(sp>400)):
        m_=[j for a,b in off if (j:=idx.get((r[i]+a,c[i]+b))) is not None and fam[j]==i1 and use[j] and abs(deg[i]-deg[j])<1.5 and abs(sp[i]-sp[j])<.08*abs(sp[i]) and abs(h[i]-h[j])<40]
        if m_: d.append(share[i]-share[m_].mean()); bl.append(g[i])
    if len(d)<40: return f'only {len(d)}'
    d,bl=np.array(d),np.array(bl); rng=np.random.default_rng(seed); v=np.unique(bl); q=[np.mean(np.concatenate([d[bl==w] for w in rng.choice(v,len(v))])) for _ in range(300)]
    return f'{100*d.mean():6.1f} ({100*np.quantile(q,.05):.1f} to {100*np.quantile(q,.95):.1f}) n {len(d)} blocks {len(v)}'
every=np.ones(len(y),bool)
for i1 in range(1,8): print(f'till less {N[i1]:18s} within 2 km:',pairs(0,i1,every,2),'| both deep inside, within 8 km:',pairs(0,i1,core,8))
print('national, same rain band 900-1300, deg<3: till',round(100*share[(fam==0)&(sp>900)&(sp<1300)&(deg<3)].mean(),1),'granite',round(100*share[(fam==2)&(sp>900)&(sp<1300)&(deg<3)].mean(),1))
from sklearn.linear_model import LogisticRegression
def fit(ix,block):
    X=np.c_[sp[ix]/100,np.minimum(deg[ix],15)/5,h[ix]/100,(fam[ix][:,None]==np.arange(1,7))].astype(float)
    if block: X=np.c_[X,(g[ix][:,None]==np.unique(g[ix]))]
    b=LogisticRegression(C=10,max_iter=3000).fit(X,y[ix]).coef_[0]; return b[0],b[3:9]
k=(fam>=0)&(fam<7)&(deg<6)&(sp>200)
for bl in(False,True):
    b0,s=fit(np.flatnonzero(k),bl); print('block levels' if bl else 'no block levels','| log odds per 100 mm of spare rain',round(b0,3),'| floor against till, log odds',dict(zip(N[1:7],s.round(2))),'| as mm',dict(zip(N[1:7],(-100*s/b0).round(0))))
