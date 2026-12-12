from compare import *
ds=[Lesson(n) for n in train]
cache={}
table=[]
for cut,up,pair in itertools.product([.1,.15,.2,.25,.3,.35,.4,.45,.5],[0,.08,.16],[False,True]):
 scores=np.zeros((7,3),int)
 for d in ds:
  labels,profiles=d.classify(cut,up,pair)
  key=d.i,tuple(labels),tuple(None if x is None else x.tobytes() for x in profiles)
  if key not in cache:
   cache[key]=[]
   for v in [.015,.03,.05,.07,.09,.12,.15]:
    ev=d.infer(labels,profiles,v);r,x=diff(d.ref,ev)
    cache[key].append((len(r),len(x),sum(a!=b for a,b in zip(labels,d.labels))))
  scores+=np.array(cache[key])
 for (miss,extra,err),v in zip(scores,[.015,.03,.05,.07,.09,.12,.15]):
  table.append((3*miss+extra,miss,extra,err,cut,up,int(pair),v))
table.sort()
with open('sweep.csv','w') as f:
 w=csv.writer(f);w.writerow('loss missing extra label_changes enrollment update paired gap_margin'.split());w.writerows(table)
print(table[:8])
