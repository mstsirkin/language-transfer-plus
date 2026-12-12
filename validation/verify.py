"""Verify proposed turn boundaries from incremental inference, using only published audio."""
from prepare import Lesson,F,H,spans,alternatives,extend,train,test
import numpy as np
import csv, json, sys
from pathlib import Path

def local_verdict(d,labels,profiles,s,p,k,embed):
    # A short unknown reply is an intentional exception. Gap recovery already
    # compares local embeddings on both sides against the two running profiles.
    if k!='turn': return s,k,None,None
    before,after,j=d.bounds[s]
    # Prefer the snapshot before this window to avoid training on the claim.
    diff=profiles[j-1] if j and profiles[j-1] is not None else profiles[j]
    if diff is None:return s,'no profiles',None,None
    horizon=p*16
    x,y=spans(d,s,horizon)
    def score(ab):
        a,b=ab
        assert 0<=a<=b<=horizon, (d.i,s,ab,horizon)
        if b-a<1600:return None
        return float(embed(a,b)@diff)
    a,b=score(x),score(y) # positive = teacher, negative = student
    def result(value,reason):return value,reason,a,b
    gap=y[0]-x[1]
    if b is not None and b > 0 and not any(u <= s*16 < min(v,horizon) and min(v,horizon)-u >= 1600 for u,v in d.q):
        return result(None,"teacher after short gap")
    # If both sides sound like the student, verify the earlier context too.
    # A clipped one-word teacher interjection is not reliable negative evidence.
    if a is not None and a<0 and b is not None and b<-.20 and x[1]-x[0]>=6400:
        if score(extend(d,s,horizon))<-.15:
            return result(None,'student continues')
    # The speaker index can be wrong for just part of a mixed window.
    # Protect replies after long silences, including overlapping feedback.
    if b is not None and b>.20 and gap<8000:
        return result(None,'teacher continues')
    if gap<=0 and after[0]==before[1] and y[1]-y[0]<3200:
        return result(None,'no gap and clipped response')
    # With poor local evidence, require the original speaker match to be
    # confident. Reconstruct the match using only the corresponding window.
    if b is not None and b>-.15 and gap<8000:
        margins=[]
        onset=round((after[0]-360)/H)
        for h in range(max(1,j-2),j+1):
            f,w,rows,_=d.win[h]
            if profiles[h-1] is None:continue
            for node,mask,*_ in rows:
                if labels[node] and any(0<=t-f<len(mask) and mask[t-f] for t in range(onset,onset+8)):
                    margins.append(float(d.v[node]@profiles[h-1]))
        if margins and min(margins)>-.05:
            return result(None,'weak window and weak local match')
    # An ambiguous short sound followed by a long silence can be the end
    # of the prompt. Move the stop only if a clear answer follows that silence.
    if b is not None and abs(b)<.05 and y[1]-y[0]<8800:
        for lead,reply in alternatives(d,s,horizon):
            lead_score,reply_score=score(lead),score(reply)
            if lead_score is not None and abs(lead_score)<.05 and reply_score is not None and reply_score<-.20:
                return result((lead[1]+3200)//16,'move past prompt tail')
    return result(s,'retain')

def verified(d,embed):
    labels,profiles=d.classify(.20,.08,False)
    events=d.infer(labels,profiles,.07)
    result=[]
    for s,p,k in events:
        new,reason,a,b=local_verdict(d,labels,profiles,s,p,k,embed)
        if new is not None and new!=s and any(abs(new-other)<250 for other,published,_ in events if other!=s and published<=p):
            new,reason=None,'duplicate of adjacent turn'
        result.append((d.i,s,new,p,k,reason,a,b))
    return result

def replay(i):
    # Cached ONNX embeddings allow repeated runs without audio downloads.
    vectors={}
    for line in Path(f'{i}.vec').read_text().splitlines():
        a,b,*v=line.split()
        vectors[int(a),int(b)]=np.asarray(v,float)
    return verified(Lesson(i),lambda a,b:vectors[a,b])

if __name__=='__main__':
    ids=list(map(int,sys.argv[1:])) or train+test+[4,27,85]
    with open('decisions.csv','w') as f:
        w=csv.writer(f);w.writerow('lesson original_ms verified_ms available_at_audio_ms rule decision before_margin after_margin'.split())
        for i in ids:
            rows=replay(i);w.writerows(rows)
            print(i,len(rows),sum(r[2]!=None for r in rows))
            for r in rows:
                if r[1]!=r[2]:print(' ',r[:6])
