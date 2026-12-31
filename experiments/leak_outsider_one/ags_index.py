import json,urllib.request,sys,collections,random,csv,time
out=sys.argv[1]; rows=[]
B='https://ogcapi.bgs.ac.uk/collections/agsboreholeindex/items?f=json&limit=1000&offset=%d'
for o in range(0,76000,1000):
    for k in range(3):
        try: f=json.load(urllib.request.urlopen(B%o,timeout=60))['features']; break
        except Exception as e: err=e; f=None; time.sleep(2)
    if f is None: print('failed',o,err); continue
    if not f: break
    rows+=[(p['bgs_loca_id'],p['x'],p['y'],p['loca_fdep'],p['item_index_id']) for p in (q['properties'] for q in f)]
csv.writer(open(out,'w')).writerows(rows)
n=collections.Counter(r[4] for r in rows); print(len(rows),'holes',len(n),'projects; largest',n.most_common(3))
