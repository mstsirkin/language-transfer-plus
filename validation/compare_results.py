from pathlib import Path
import ast,csv
base=Path(__file__).resolve().parent
rows=list(csv.DictReader((base/'decisions.csv').open()))
n=0
for i in [2,3,9,60,6,15,30,50,35,80,90,4,27,85]:
 p=base/f'{i}.log'
 assert p.exists()
 data=p.read_text().splitlines()
 assert data and data[-1].startswith('result')
 expected={int(r['verified_ms']) for r in rows if r['lesson']==str(i) and r['verified_ms']}
 seen=set();horizon=-1
 for line in data:
  t,s=line.split(' ',1);values=set(ast.literal_eval(s))
  assert seen<=values
  if any(v<horizon for v in values-seen):print('late',i,horizon,values-seen)
  seen=values
  if t!='result':horizon=int(t)
 assert seen==expected
 print(i,len(seen),sorted(expected-seen),sorted(seen-expected))
 n+=len(seen)
print(n)
