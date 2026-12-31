"""Which open site-investigation holes carry permeability or soakaway tests? One look at 240 projects, up to 8 holes each. Only group names, test groups and strata are read; every other group, water levels among them, is dropped unread."""
import csv,random,urllib.request,io,zipfile,collections,json,sys,time
from concurrent.futures import ThreadPoolExecutor
D=sys.argv[1]; rows=list(csv.reader(open(D+'/ags/index.csv'))); P=collections.defaultdict(list)
for q in rows: P[q[4]].append(q)
random.seed(0); ks=sorted(P); random.shuffle(ks); KEEP={'IPRG','IPRT','IPRM','ISAG','ISAT','GEOL'}
def get(k):
    hs=sorted(P[k],key=lambda q:-float(q[3] or 0)); hs=random.Random(k).sample(hs,min(8,len(hs)))
    u='https://agsapi.bgs.ac.uk/v7/ags_export/?bgs_loca_id='+';'.join(q[0] for q in hs)
    for t in range(2):
        try: z=zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u,timeout=90).read())); break
        except Exception as e: z=None; err=repr(e)[:80]
    if z is None: return k,len(hs),None,err
    G=collections.Counter(); kept={}
    for n in z.namelist():
        if not n.lower().endswith('.ags'): continue
        cur=None; head=None
        for line in io.TextIOWrapper(z.open(n),errors='replace'):
            v=next(csv.reader([line]),[]) 
            if not v: continue
            if v[0]=='GROUP': cur=v[1]
            elif v[0]=='HEADING': head=v
            elif v[0]=='DATA':
                G[cur]+=1
                if cur in KEEP: kept.setdefault(cur,[]).append(dict(zip(head,v)))
    return k,len(hs),G,kept
out=[]
with ThreadPoolExecutor(4) as ex:
    for q in ex.map(get,ks[:240]): out.append(q)
ok=[q for q in out if q[2] is not None]; print('asked',len(out),'answered',len(ok),'holes',sum(q[1] for q in ok)); print('errors',collections.Counter(q[3] for q in out if q[2] is None).most_common(3))
for g in('IPRG','IPRT','IPRM','ISAG','ISAT','GEOL'): print(g,'projects',sum(g in q[2] for q in ok),'rows',sum(q[2][g] for q in ok))
json.dump([(k,n,q) for k,n,G,q in ok if any(g in q for g in KEEP-{'GEOL'})],open(D+'/ags/tests.json','w'))
