"""新版截取的记录，和按这份记录重编的结果，逐条比"""
import json,sys
V='$OUT/verify/'; a,b=sys.argv[1:3]
A={r['launch']:r for r in map(json.loads,open(V+a)) if r['kernel']}; B={}
for r in map(json.loads,open(V+b)): B[r['was']]=r
K=('verdict','shared','limit','over','vgpr','vgpr_spill','sgpr_spill','scratch','insts','matmul','launch')
print('截取',len(A),'重编',len(B),'都有',len(A.keys()&B.keys()))
for k in A.keys()&B.keys():
    d=[x for x in K if A[k].get(x)!=B[k].get(x)]
    if d: print(A[k]['kernel'],[(x,A[k].get(x),B[k].get(x)) for x in d][:4],B[k].get('how'))
