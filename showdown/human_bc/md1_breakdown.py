"""Desglose descriptivo de md1 (protocolo §5.46): N2a por clase, rival, regulación del equipo rival y corrida.

``PS_TEAM_POOL=v2 python -m showdown.human_bc.md1_breakdown <root>``
"""
import json, sys, collections
from pathlib import Path
from showdown.human_bc import bc6_ab as AB
from showdown.human_bc.level2_report import mcnemar_better
from showdown.inference_sim import team_factory as F, team_split as S
R=Path(sys.argv[1]); D=R/'diag'
pool=json.load(open('showdown/inference_sim/team_pool_v2.json',encoding='utf-8'))
reg=pool['regulacion']
print('equipos',len(reg),collections.Counter(reg.values()))
def load(p,a,s,c):
    f=D/f'{p}_ppo_{a}_s{s}{"_"+c if c else ""}.json'
    return {(g['rival'],int(g['g'])):g for g in json.load(open(f,encoding='utf-8'))['partidas']}
rows=[]
for s in (0,1,2,10,11,12):
    for c in ('trick_room','clima','tailwind'):
        X={a:load('n2a',a,s,c) for a in ('C5MD','BCMD','BC6TRmc')}
        for k in X['C5MD']:
            if k[0] not in ('mcts_h','human_bc'): continue
            e=X['C5MD'][k].get('equipo')
            assert all(X[a][k].get('equipo')==e for a in X),(s,c,k)
            rows.append((s,c,k[0],reg.get(e,'?'),*[int(X[a][k]['res']=='win') for a in ('C5MD','BCMD','BC6TRmc')]))
def show(lab,f):
    q=[r for r in rows if f(r)]
    if not q: return
    pr=[(r[4],r[5]) for r in q]; e=AB.boot_effect(pr)[0]; m=mcnemar_better(pr)
    n=len(q); print(f"{lab:34s} n={n:5d} C5 {100*sum(r[4] for r in q)/n:.1f} BC {100*sum(r[5] for r in q)/n:.1f} MC {100*sum(r[6] for r in q)/n:.1f} d={e['diff']:+.1f} [{e['lo']:+.1f},{e['hi']:+.1f}] p={m['p']:.4f}")
show('total',lambda r:1)
for c in ('trick_room','clima','tailwind'):
    show(c,lambda r:r[1]==c)
    for f in ('mcts_h','human_bc'): show(f'  {c} {f}',lambda r:r[1]==c and r[2]==f)
    for g in sorted({r[3] for r in rows}): show(f'  {c} reg {g}',lambda r:r[1]==c and r[3]==g)
for f in ('mcts_h','human_bc'): show(f,lambda r:r[2]==f)
for g in sorted({r[3] for r in rows}): show('reg '+g,lambda r:r[3]==g)
for s in (0,1,2,10,11,12): show(f's{s}',lambda r:r[0]==s)
