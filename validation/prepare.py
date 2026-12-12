from compare import *
def spans(d,stop,known):
 p,t,j=d.bounds[stop]
 x=stop*16
 g=[(a,min(b,known)) for a,b in d.q if a<known and min(b,known)-a>=1600]
 left,right=next(((a,b) for a,b in g if a<=x<b),(x,x))
 # Use only a local slice. Avoid drifting into adjacent speech or across another pause.
 left=max(p[0],min(left,p[1]+960))
 right=min(t[1],max(right,t[0]-960))
 lo=max(p[0],left-16000)
 hi=min(t[1],right+16000,known)
 a=max([b for a,b in g if b<=left and left-b>=4000 and b-a>=4800]+[lo])
 b=min([a for a,b in g if a>=right and a-right>=2000 and b-a>=2400]+[hi])
 return (a,left),(right,b)
if __name__=='__main__':
 for i in (list(map(int,sys.argv[1:])) or train+test):
  d=Lesson(i);l,c=d.classify(.2,.08,False)
  with open(f'{i}.ranges','w') as f:
   for s,p,k in d.infer(l,c,.07):
    if k=='turn':
     for a,b in spans(d,s,p*16):
      if b-a>=1600:print(a,b,file=f)

def alternatives(d,stop,known):
 left,right=spans(d,stop,known)
 t=stop*16
 gaps=[(a,min(b,known)) for a,b in d.q if a<known and min(b,known)-a>=1600]
 # A short sound followed by a stronger gap may belong to the prompt.
 for i,(a,b) in enumerate(gaps):
  if not 0 < a-right[0] <= 12800 or b-a<8000 or b>=known:continue
  hi=min(known,b+16000,gaps[i+1][0] if i+1<len(gaps) else known)
  if hi-b>=3200:yield (right[0],a),(b,hi)
def extend(d,stop,known):
 # Broaden context only on the teacher side of a possibly interrupted answer.
 left,right=spans(d,stop,known)
 a,b=left
 return max(0,b-24000),b
if __name__=='__main__':
 for i in (list(map(int,sys.argv[1:])) or train+test):
  d=Lesson(i);l,c=d.classify(.2,.08,False)
  with open(f'{i}.ranges','a') as f:
   for s,p,k in d.infer(l,c,.07):
    if k=='turn':
     x,y=spans(d,s,p*16)
     if y[1]-y[0]<8800:
      for pair in alternatives(d,s,p*16):
       for a,b in pair:print(a,b,file=f)
     if x[1]-x[0]<11200: print(*extend(d,s,p*16),file=f)
