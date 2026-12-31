import sys; sys.argv=['x']; sys.path.insert(0,__import__('os').path.expanduser('~/orchestrator/hillwater/evidence/outsider'))
from ceil import *
import urllib.request
from matplotlib.path import Path as MP
w=np.load(__import__('os').path.expanduser('~/orchestrator/hillwater/evidence/outsider/grown.npz'))
# England by its outline
from pyproj import Transformer
gj=json.load(open(W+'data/raw/ons/england_buc.geojson')); 
polys=[p for f in gj['features'] for p in (f['geometry']['coordinates'] if f['geometry']['type']=='MultiPolygon' else [f['geometry']['coordinates']])]
first=polys[0][0][0]; e,n=c*1000+500,(1229-r)*1000+500
XY=np.c_[e,n] if abs(first[0])>400 else np.c_[Transformer.from_crs(27700,4326,always_xy=True).transform(e,n)]
eng=np.zeros(len(y),bool)
for p in polys: eng|=MP(np.array(p[0])[:,:2]).contains_points(XY)
scot=(~eng)&(km>=530); wal=(~eng)&(km<530)&(c>=200)
print('England',eng.sum(),'Scotland',scot.sum(),'Wales',wal.sum(),'mapped %',[round(100*y[v].mean(),1) for v in(eng,scot,wal)])
def cv(X,cat,size,use=None,seed=0):
    use=np.ones(len(y),bool) if use is None else use; out=np.full(len(y),np.nan)
    b=np.unique(np.c_[r//size,c//size],axis=0,return_inverse=True)[1].ravel(); q=np.random.default_rng(seed).permutation(b.max()+1)[b]; ix=np.flatnonzero(use)
    for a,t in GroupKFold(min(8,len(np.unique(q[ix])))).split(ix,groups=q[ix]):
        out[ix[t]]=H(max_iter=120,learning_rate=.06,min_samples_leaf=60,l2_regularization=1,categorical_features=cat,random_state=0).fit(X[ix[a]],y[ix[a]]).predict_proba(X[ix[t]])[:,1]
    return out
def right(p,t,k=None): k=t.sum() if k is None else k; return 100*t[np.argsort(-p,kind='stable')[:int(round(k))]].mean()
base=np.c_[clim,land]; fl=np.c_[rock,np.where(drift==6,0,drift)]; XF=np.c_[base,fl]; CF=[base.shape[1],base.shape[1]+1]
P={}
for size in(50,100,200):
    P['land',size]=cv(base,None,size); P['floor',size]=cv(XF,CF,size)
    for t,q in(('all',np.ones(len(y),bool)),('England',eng),('Scotland',scot)): print(f"blocks {size} km {t:9s} rain-evap {right(sp[q],y[q]):.1f} land {right(P['land',size][q],y[q]):.1f} floor {right(P['floor',size][q],y[q]):.1f}",flush=True)
print('learnt in one nation, blocks 50 km:')
for t,q in(('England',eng),('Scotland',scot)): print('  within',t,'rain-evap',round(right(sp[q],y[q]),1),'land',round(right(cv(base,None,50,q)[q],y[q]),1),'floor',round(right(cv(XF,CF,50,q)[q],y[q]),1),flush=True)
def cross(a,b,X,cat): return right(H(max_iter=120,learning_rate=.06,min_samples_leaf=60,categorical_features=cat,random_state=0).fit(X[a],y[a]).predict_proba(X[b])[:,1],y[b])
print('  learnt in Scotland, told of England',round(cross(scot,eng,base,None),1),'| the other way',round(cross(eng,scot,base,None),1))
print('single and paired plain variables, all / England / Scotland, right at the mapped amount:')
deg=np.degrees(np.arctan(slope)); pots={'rain less evap':sp,'summer half rain less evap':summer,'June-Aug rain less evap':clim[:,4],'rain':P_ if (P_:=clim[:,0]) is not None else 0,'coolest July':-T[:,6],'coolest year':-T.mean(1),'height':h,'nearest stream far':far}
z_=lambda v:(v-v.mean())/v.std()
from sklearn.linear_model import LogisticRegression
for k,v in pots.items(): print(f'   {k:28s}',*[round(right(v[q],y[q]),1) for q in(np.ones(len(y),bool),eng,scot)])
def lin(cols,size=50):
    X=np.c_[tuple(z_(v) for v in cols)]; b=np.unique(np.c_[r//size,c//size],axis=0,return_inverse=True)[1].ravel(); o=np.zeros(len(y))
    for a,t in GroupKFold(8).split(X,y,np.random.default_rng(0).permutation(b.max()+1)[b]): o[t]=LogisticRegression(max_iter=500).fit(X[a],y[a]).decision_function(X[t])
    return o
L={'rain-evap + slope':(sp,deg),'rain-evap + July':(sp,T[:,6]),'rain-evap + July + slope':(sp,T[:,6],deg),'rain-evap + July + slope, log rain':(np.log(np.maximum(sp,1)+200),T[:,6],np.sqrt(deg)),'summer + July + slope':(clim[:,4],T[:,6],np.sqrt(deg))}
for k,v in L.items():
    o=lin(v); print(f'   {k:36s}',*[round(right(o[q],y[q]),1) for q in(np.ones(len(y),bool),eng,scot)])
print("wold's grown bogs beside it, on the sample, at each run's own amount (weighted by ground):")
idx={(a,b):i for i,(a,b) in enumerate(zip(r,c))}; j=np.array([idx.get((a,b),-1) for a,b in zip(w['r'],w['c'])]); ok=j>=0; jj=j[ok]; t=y[jj].astype(float); print('sample squares',ok.sum())
def top(s,B):
    o=np.argsort(-s,kind='stable'); m=np.clip(B-np.arange(len(s)),0,1); return 100*(m*t[o]).sum()/m.sum()
blk=np.unique(np.c_[r[jj]//50,c[jj]//50],axis=0,return_inverse=True)[1].ravel(); rows=[np.flatnonzero(blk==v) for v in np.unique(blk)]
for n_ in w.files[3:]:
    b=w[n_][ok]; print(f"   {n_:26s} bog {100*b.mean():.1f} % right {100*(b*t).sum()/b.sum():.1f} | rain-evap {top(sp[jj],b.sum()):.1f} | land {top(P['land',50][jj],b.sum()):.1f}, 200 km {top(P['land',200][jj],b.sum()):.1f} | land+floor {top(P['floor',50][jj],b.sum()):.1f}")
