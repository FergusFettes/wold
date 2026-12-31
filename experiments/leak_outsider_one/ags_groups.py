import csv,random,urllib.request,io,zipfile,collections,sys
D=sys.argv[1]; P=collections.defaultdict(list)
for q in csv.reader(open(D+'/ags/index.csv')): P[q[4]].append(q)
rng=random.Random(5); G=collections.Counter(); H=collections.Counter(); n=0
for k in rng.sample(sorted(P),25):
    u='https://agsapi.bgs.ac.uk/v7/ags_export/?bgs_loca_id='+';'.join(q[0] for q in rng.sample(P[k],min(5,len(P[k]))))
    try: z=zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u,timeout=60).read()))
    except Exception as e: print(repr(e)[:80]); continue
    n+=1; s=set()
    for f in z.namelist():
        H[f.split('.')[-1]]+=1
        if f.lower().endswith('.ags'):
            for l in io.TextIOWrapper(z.open(f),errors='replace'):
                if l.startswith('"GROUP"'): s.add(l.split('"')[3])
    G.update(s)
print(n,'projects; files',dict(H)); print(G.most_common(60))
