import sys; sys.path.insert(0,'experiments')
import numpy as np
from finer_peat import bogs
from wold import fetch
from wold.history.guard import BRITAIN
q=np.load('experiments/peat_sample.npz'); r,c=q['at'].T
f=fetch(BRITAIN,'open','out/gb-68f4a91/natural').fields
free=np.nan_to_num(f['site_fraction[class]'][r,c])[:,3:].sum(1)
o={'r':r,'c':c,'warm':(f['pr'][r,c]-f['pet'][r,c]).sum(-1)}
for n in('default-warmth-streams','default-sun-streams','working-warmth-streams','working-sun-streams','default-sun','working-sun'): o[n]=bogs(np.load(f'out/evaporation-peat/{n}.npz'),free)[-1]
np.savez(sys.argv[1],**o)
