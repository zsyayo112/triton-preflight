"""新版预检重编的 458 次，和封存的那份（旧版重编）逐条比：结论、共享内存、上限、溢出、报错首行"""
import json,collections,sys
A='results/raw/preflight-switch-20261231/again/'; B='$OUT/redo458/'
KEY=('verdict','shared','limit','over','vgpr','vgpr_spill','sgpr_spill','scratch','insts','matmul'); tot=diff=0
for f in ('F23-pre','F23-post','F34-pre','F34-post','F34-pre-370','F34-post-370'):
    try: new=[json.loads(l) for l in open(B+f+'.jsonl')]
    except FileNotFoundError: print(f,'还没有'); continue
    old=[json.loads(l) for l in open(A+f+'-replay.jsonl')]
    k=lambda r:(r['was'],r['kernel']); o={k(r):r for r in old}; n={k(r):r for r in new}
    same=[x for x in o if x in n]; d=[(x,[q for q in KEY if o[x].get(q)!=n[x].get(q)]) for x in same]; e=[x for x in same if (o[x]['error'] or '').split('\n')[0]!=(n[x]['error'] or '').split('\n')[0]]
    bad=[(x,q) for x,q in d if q]; tot+=len(same); diff+=len(bad)
    print(f,'原来',len(o),'新版',len(n),'都有',len(same),'任一项不同',len(bad),'报错首行不同',len(e),'走法',dict(collections.Counter(r.get('how') for r in new)))
    for x,q in bad[:3]: print('   ',x[1],q,[(o[x].get(z),n[x].get(z)) for z in q][:3])
    for x in e[:2]: print('   报错',repr((o[x]['error'] or '').split('\n')[0][:150]),'→',repr((n[x]['error'] or '').split('\n')[0][:150]))
print('合计比了',tot,'不同',diff)
