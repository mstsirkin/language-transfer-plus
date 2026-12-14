import numpy as np, ast,sys,os,json,itertools,bisect,csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
F=16000; H=270; STEP=144000
train=[2,3,6,15,30,50]; test=[9,35,60,80,90]
def norm(v):return v/max(1e-9,np.linalg.norm(v))
def runs(mask):
 b=np.flatnonzero(mask[1:]!=mask[:-1])+1
 return np.r_[0,b,len(mask)][int(not mask[0]):].reshape(-1,2) if mask[-1] else np.r_[0,b][int(not mask[0]):].reshape(-1,2)
class Lesson:
 def __init__(self,i):
  self.i=i;self.win=[];self.q=[];vec=[];em={}
  for line in Path(f'data/{i}.log').read_text().splitlines():
   z=line.split();k=z[0]
   if k=='SIZE':self.size=int(z[1])
   if k=='Q':self.q.append(tuple(map(int,z[1:])))
   if k=='W':
    m=np.frombuffer(z[5].encode(),np.uint8)-48
    s=int(z[1]);frame=round(s/H); t=np.arange(len(m))
    ww=.1+.9*np.minimum(1,np.minimum(t,len(m)-1-t)/59)
    nodes=list(map(int,z[2:5]))
    rows=[(node,(m & (1<<l))!=0,int((m==1<<l).sum()),int(np.argmax(m & (1<<l)>0))) for l,node in enumerate(nodes) if node>=0]
    rows.sort(key=lambda a:a[-1])
    unk=np.isin(m,[1<<l for l,node in enumerate(nodes) if node<0])
    self.win.append((frame,ww,rows,unk))
   if k=='V':assert len(vec)==int(z[1]);vec.append(np.array(z[2:],float))
   if k=='EM':em[int(z[1]),int(z[2])]=np.array(z[3:],float)
   if k=='LABELS':self.labels=list(map(int,z[1]))
   if k=='BASIC':self.basic=sorted(int(x)//16 for x in z[1:])
   if k=='result':self.ref=ast.literal_eval(line[7:])
  if Path(f"data/{i}.extra").exists():
   for line in Path(f"data/{i}.extra").read_text().splitlines():
    z=line.split()
    if z[0]=="EM":em[int(z[1]),int(z[2])]=np.array(z[3:],float)
  self.v=np.stack(vec);self.recovery=[]
  g=[(a,b) for a,b in self.q if b-a>=2399]
  for j,(a,b) in enumerate(g):
   if b-a<12000:continue
   lo=max(g[j-1][1] if j else 0,a-32000);hi=min(g[j+1][0] if j+1<len(g) else self.size,b+32000)
   if (lo,a) in em and (b,hi) in em:self.recovery.append((a,b,em[lo,a],em[b,hi]))
  assert len(self.labels)==len(vec)
 def classify(self,cut,margin,paired):
  labels=[-1]*len(self.v); c=[None,None];tot=[0,0];profiles=[]
  for frame,w,rows,u in self.win:
   scores=[]
   for node,_,length,at in rows:
    x=self.v[node]
    if c[0] is None:score=1 if not scores else -1
    elif c[1] is None:score=x@c[0]-cut
    else:score=x@(c[0]-c[1])
    scores.append(score)
   y=[int(v<0) for v in scores]
   if paired and len(y)==2 and y[0]==y[1] and abs(scores[0]-scores[1])>.10:
    y[int(np.argmin(scores))]=1;y[int(np.argmax(scores))]=0
   for (node,_,length,at),score,k in zip(rows,scores,y):
    labels[node]=k
    if c[k] is None or (abs(score)>=margin and k==int(score<0)):
     weight=min(length,240)
     c[k]=self.v[node] if c[k] is None else norm(c[k]*tot[k]+weight*self.v[node])
     tot[k]+=weight
   profiles.append(None if c[1] is None else c[0]-c[1])
  return labels,profiles
 def infer(self,labels,profiles,threshold=.05,include_recovery=True):
  n=(self.size+H-1)//H
  wt=np.zeros(n+640);votes=np.zeros((2,len(wt)));unk=np.zeros(len(wt),bool)
  self.bounds={};events=[];gidx=0; onsetset=[]; end=0
  for j,(f,w,rows,u) in enumerate(self.win):
   sl=slice(f,f+len(w));wt[sl]+=w;unk[sl]|=u
   active=np.zeros((2,len(w)),bool)
   for node,mask,l,_ in rows:active[labels[node]]|=mask
   votes[:,sl]+=active*w
   final=j==len(self.win)-1
   known=min(self.size,j*STEP+160000)
   # Finalize only frames outside next window's taper. Leave time to confirm speech.
   end=n if final else round((j+1)*STEP/H)
   until=self.size if final else end*H-16000
   seg=[]
   for k in [0,1]:
    intervals=runs((votes[k,:end]*2>=wt[:end]) & (wt[:end]>0))
    if not len(intervals):continue
    keep=(intervals[1:,0]-intervals[:-1,1])*H>=8000
    for a,b in zip(intervals[np.r_[True,keep],0],intervals[np.r_[keep,True],1]):
     if (b-a)*H>=4800:seg.append((360+a*H,360+b*H,k))
   seg.sort(key=lambda x:x[0])
   def emit(stop,onset,why):
    if any(abs(onset-old)<4000 for old in onsetset):return
    if why=="turn":self.bounds[int(stop//16)]=(p,t,j)
    events.append((int(stop//16),int(known/16),why));onsetset.append(onset)
   for p,t in zip(seg,seg[1:]):
    if p[2]==0 and t[2]==1 and p[1]<=t[0]<=until:emit(min(p[1]+3200,(p[1]+t[0])//2),t[0],'turn')
   for a,b in runs(unk[:end] & (votes[0,:end]==0) & (votes[1,:end]==0)):
    onset=360+a*H
    if onset>until or (b-a)*H<1920:continue
    p=next((t for t in reversed(seg) if t[0]<onset),None)
    if p is None or p[2] or p[1]>=onset:continue
    stop=min(p[1]+3200,(p[1]+onset)//2)
    qi=bisect.bisect_right(self.q,(stop,10**10))-1
    if qi<0:continue
    lo,hi=self.q[qi];lo=max(lo,p[1]-1600);hi=min(hi,onset+1600)
    if hi-lo>=8000 and min(stop-lo,hi-stop)>=800 and hi>=onset-1600:emit(stop,onset,'short')
   while include_recovery and gidx<len(self.recovery):
    a,b,x,y=self.recovery[gidx]
    if b+34400>known and not final:break
    gidx+=1
    d=profiles[j]
    if d is not None and recover_gap(b-a,x@d,y@d,threshold):emit(a+3200,b,'gap')
  return sorted(events)
def recover_gap(samples,before,after,threshold=.07):
 return ((before>=threshold and after<=-threshold) or
         (samples>=16000 and abs(before)<threshold and after<=-.35))

def diff(ref,p,tol=250):
 r=sorted(ref);extra=[]
 for stop,_,_ in p:
  if r and min(abs(stop-x) for x in r)<=tol:r.remove(min(r,key=lambda x:abs(stop-x)))
  else:extra.append(stop)
 return r,extra
if __name__=='__main__':
 for n in map(int,sys.argv[1:]):
  a=Lesson(n);l,c=a.classify(.25,.08,True)
  print(n,len(a.ref),len(a.v),sum(x!=y for x,y in zip(l,a.labels)),diff(a.ref,a.infer(l,c)),diff(a.basic,a.infer(a.labels,c,include_recovery=False)))
