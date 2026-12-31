"""Depth to lime in building borings and pits. A boring that ends before lime is met only says 'deeper than'."""
import json,collections,numpy as np
F=__import__('os').path.expanduser('~/orchestrator/tree-lib/landis/')
def table(p):
    with open(p) as f:
        n=[q['name'] for q in json.loads(next(f))['fields']]; return [json.loads(l) for l in f]
CAL={'slightly calcareous','calcareous','very calcareous','extremely calcareous'}; NO={'non-calcareous','very slightly calcareous'}
for name,key,s,p in(('borings','AUGERID',table(F+'AUGERsite.build.jsonl'),table(F+'AUGERprofile.build.jsonl')),('pits','NSI_ID',table(F+'NSIsite.build.jsonl'),table(F+'NSIprofile.build.jsonl'))):
    if name=='pits': print('pits CARBONATE',collections.Counter(q['CARBONATE'] for q in p).most_common(8)); 
    H=collections.defaultdict(list)
    for q in p: H[q[key]].append(q)
    out=collections.defaultdict(list)
    for q in s:
        hs=sorted(H.get(q[key],[]),key=lambda v:v['UPPER_DEPTH'] if v['UPPER_DEPTH'] is not None else 0)
        if not hs or any(v['UPPER_DEPTH'] is None or v['LOWER_DEPTH'] is None for v in hs): continue
        cs=[str(v['CARBONATE']).strip().lower() for v in hs]
        if any(v not in CAL|NO for v in cs): continue
        top=next((v['UPPER_DEPTH'] for v,k in zip(hs,cs) if k in CAL),None); out[str(q.get('SERIES_NAME') or q.get('SERIESNAME')).upper()].append((top,hs[-1]['LOWER_DEPTH']))
    print('\n',name,'series | n | lime met % | quarters of depth to lime, cm, by survival (deeper than the hole counts as such) | middle depth of hole')
    for k in('HANSLOPE','STRETHAM','FAULKBOURNE','ASHLEY','RAGDALE','BECCLES','BURLINGHAM','HOLDERNESS','SALOP','CREWE','CLIFTON','DUNKESWICK','BRICKFIELD','DENCHWORTH','WICKHAM','EVESHAM'):
        v=out.get(k,[])
        if len(v)<15: continue
        t=np.array([a if a is not None else 1e9 for a,b in v]); print(f'   {k:12s}{len(v):5d} {100*(t<1e8).mean():4.0f}  ',[int(x) if x<1e8 else '>' for x in np.quantile(t,[.25,.5,.75],method="higher")],int(np.median([b for a,b in v])))
