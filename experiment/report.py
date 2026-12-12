from compare import *
rows=[];events=[];matched=0;alltime=[]
for n in train+test:
 d=Lesson(n)
 l,c=d.classify(.2,.08,False)
 ev=d.infer(l,c,.07)
 miss,extra=diff(d.ref,ev)
 q=diff(d.basic,d.infer(d.labels,c,include_recovery=False))
 lead=[(pub-s)/1000 for s,pub,t in ev]
 startup=max([p/3000-s/1000 for s,p,_ in ev]+[0])
 print(n,round(d.size/F),len(d.ref),len(ev),miss,extra,round(startup,2),ev[:1],q)
 part='tune' if n in train else 'held-out'
 rows.append([n,part,d.size/F,len(d.ref),len(ev),len(d.ref)-len(miss),len(miss),len(extra),round(startup,3),(ev[0][0]/1000 if ev else ''),(ev[0][1]/1000 if ev else '')])
 for s,pub,t in ev:
  events.append([n,part,s,pub,t,'additional' if s in extra else 'matched'])
 for s in miss:events.append([n,part,s,'','','global only'])
 alltime+=lead
 if n==3:
  gold=json.load(open('gold.json'))
  print('known',sum(any(a<=s/1000<=b for s,_,_ in ev) for a,b in gold))
print('lookahead',np.percentile(alltime,[50,95,100]))
for sub in (rows[:6],rows[6:],rows):print(np.sum(np.array([r[2:8] for r in sub]),axis=0))
for name,h,data in [('summary','lesson split duration_s global incremental matched missing extra startup_at_3x_s first_stop_s first_published_at_audio_s',rows),('stops','lesson split stop_ms available_at_audio_ms rule comparison',events)]:
 with open(name+'.csv','w') as f:
  w=csv.writer(f);w.writerow(h.split());w.writerows(data)
