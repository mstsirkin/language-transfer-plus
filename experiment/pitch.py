from compare import *
import subprocess
def pitch(n):
 pcm=np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-i',f'data/{n}.mp4','-map','0:a:0','-ar','8000','-ac','1','-f','f32le','-']),'<f4')
 x=np.lib.stride_tricks.sliding_window_view(pcm,320)[::160].copy()
 x-=x.mean(axis=1,keepdims=True)
 t=(np.arange(len(x))*.02+.02)
 x*=np.hanning(320)
 ac=np.fft.irfft(abs(np.fft.rfft(x,n=640))**2,n=640)[:,:120]
 peaks=np.argmax(ac[:,23:110],axis=1)+23
 good=(ac[np.arange(len(x)),peaks]>.47*ac[:,0])&(ac[:,0]>.02)
 return t[good],8000/peaks[good]
with open('pitch.csv','w') as file:
 w=csv.writer(file);w.writerow(['lesson','stop_s','pre_Hz','post_Hz'])
 for i in [3,9,60]:
  d=Lesson(i);l,c=d.classify(.2,.08,False);ev=d.infer(l,c,.07)
  t,f=pitch(i);out=[]
  for a,b,reason in ev:
   if i!=3 and any(abs(r-a)<250 for r in d.ref):continue
   s=a/1000
   x=f[(t>=s-1.2)&(t<s)];y=f[(t>=s)&(t<s+2)]
   if len(x)<4 or len(y)<4:continue
   v=[round(np.median(x[-18:])),round(np.median(y[:18]))];out.append(v);w.writerow([i,s]+v)
  print(i,len(out),np.median(out,axis=0),sum(y>x for x,y in out))
