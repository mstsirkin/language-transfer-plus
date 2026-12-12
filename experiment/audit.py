from compare import *
d=Lesson(3)
centers=[norm(d.v[np.array(d.labels)==k].mean(axis=0)) for k in [0,1]]
for n in train+test:
 d=Lesson(n);l,c=d.classify(.2,.08,False)
 pairs=np.array([x@np.stack(centers).T for x in d.v])
 print(n,'incremental T/S',l.count(0),l.count(1),'global',d.labels.count(0),d.labels.count(1),'vs 3',sum(pairs.argmax(axis=1)!=l),[np.round(pairs[np.array(l)==k].mean(axis=0),2).tolist() for k in [0,1] if k in l])
