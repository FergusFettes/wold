"""The water, acidity and nitrogen that Highland trees meet 5,000 years ago, with the usual peat and without it (bare_highlands.yaml, "which door").

uv run python experiments/bare_highlands_door.py     WOLD_RAW_PATH set; ten seconds"""

import os
import numpy as np
from dataclasses import replace
from pathlib import Path
from wold.exchange import MapGround, aged
from wold.history.grown import Grown
W=Path(os.path.expanduser("~/worldtree/personal/wold/out"))
S=W/"gb-68f4a91/natural"
B=(0,690_000,352_000,1_230_000)
L=W/"rivers/britain-recorded-3f8ee24f.npz"
a=MapGround(S,B,every=4,rivers=L)
grown=Grown.read(W/"peat-nation-68f4a91/in-sea-open.npz",W/"peat-nation-68f4a91/nation-washes-3.0-lakes.npz",*a.squares,11700,bare=True)
rows=(a.squares[0]-0,a.squares[1])
base=aged(S,B,rows,11700)
Y=6700
res={}
for name,g in (("usual",grown),("no peat",replace(grown,bog=grown.bog*0))):
    for steps in (4,):
        G=MapGround(S,B,10,lambda y,r,c:base(y),steps,g,L,every=4)
        G.forcing(range(Y,Y+10))
        f=G.forcing(range(Y+10,Y+20))
        wd=f["water_depth"][-1][G.at]
        res[name]=(wd,f["base_status"][-1][G.at],f["n_avail"][-1][G.at],f["aet_pet_tm"][-1][G.at],G.wet.copy(),G.engine.places.area,f["tas"][-1][G.at])
wet=res["usual"][4]
area=res["usual"][5]
hill=np.arange(8)>=3
print("squares",len(wet),"usual bog",wet.sum())
for name in res:
    wd,b,n,idx,_,_,tas=res[name]
    w=area[wet][:,hill]
    for where,q in (("bog squares",wet),("others",~wet)):
        w=area[q][:,hill]
        d=wd[q][:,hill]
        s=d[:,:,3:9].mean(-1)
        mon=(d[:,:,3:9]<=0.3).sum(-1)
        def av(v):
            return (v*w).sum()/w.sum()
        print(name,where,"Apr-Sep depth mean",round(av(np.minimum(s,3)),2),"driest month",round(av(np.minimum(d.max(-1),3)),2),"share of ground with water within 0.3 m in 0,1-2,3-4,5-6 of 6 months",[round(av((mon>=lo)&(mon<=hi)),2) for lo,hi in ((0,0),(1,2),(3,4),(5,6))],"base",round(av(b[q][:,hill]),2),"N",round(av(np.minimum(n[q][:,hill],999)),0),"index",round(av(idx[q][:,hill]),2))
