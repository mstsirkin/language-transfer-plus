import json, hashlib, subprocess, concurrent.futures, pathlib
items={int(line.split()[0]):line.split()[1] for line in open('get.log')}
def get(n):
 x={'object':items[n]}
 p=pathlib.Path(f'data/{n}.mp4')
 if not p.exists():subprocess.run(['curl','-fsSL','--max-time','100','--retry','2','https://downloads.languagetransfer.org/cas/'+x['object'],'-o',str(p)],check=True)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==x['object']
 print(n,x['object'],flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as e:list(e.map(get,[2,3,6,15,30,50,9,35,60,80,90]))
