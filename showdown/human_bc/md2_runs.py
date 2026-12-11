"""Desglose descriptivo de md2 (protocolo §5.47): N2a por corrida y md1 + md2 juntos. Lee ~/iapsvgc_runs/md1 y md2.

``python -m showdown.human_bc.md2_runs``
"""
import json,sys,os
from showdown.human_bc import bc6_ab as AB
from pathlib import Path
def ld(D,p,a,s,c): return {(g['rival'],int(g['g'])):g['res']=='win' for g in json.load(open(D/f'{p}_ppo_{a}_s{s}_{c}.json',encoding='utf-8'))['partidas']}
R=Path(os.path.expanduser('~/iapsvgc_runs'))
S=(0,1,2,10,11,12);C=('trick_room','clima','tailwind')
def pr(D,a,b,ss=S,cc=C):
    o=[]
    for s in ss:
        for c in cc:
            x,y=ld(D,'n2a',a,s,c),ld(D,'n2a',b,s,c); o+=[(int(x[k]),int(y[k])) for k in sorted(set(x)&set(y)) if k[0] in('mcts_h','human_bc')]
    return o
D1,D2=R/'md1/diag',R/'md2/diag'
def f(l,p):
    e=AB.boot_effect(p)[0]; print(f"{l:34s} n={len(p)} {e['diff']:+.1f} [{e['lo']:+.1f},{e['hi']:+.1f}]")
for a,b in (('C5MD','BCMDW'),('C5MD','BCMD'),('BCMD','BCMDW')):
    d=[]
    for s in S:
        p=pr(D2,a,b,(s,)); d.append(100*sum(y-x for x,y in p)/len(p))
    m=sum(d)/6; sd=(sum((x-m)**2 for x in d)/5)**.5
    print(a,b,[round(x,1) for x in d],'media',round(m,2),'t(5)',round(m/(sd/6**.5),2))
for c in C: f('md2 C5->BCMD '+c,pr(D2,'C5MD','BCMD',cc=(c,)))
f('md1+md2 C5->BCMD',pr(D1,'C5MD','BCMD')+pr(D2,'C5MD','BCMD'))
for c in C: f('md1+md2 C5->BCMD '+c,pr(D1,'C5MD','BCMD',cc=(c,))+pr(D2,'C5MD','BCMD',cc=(c,)))
