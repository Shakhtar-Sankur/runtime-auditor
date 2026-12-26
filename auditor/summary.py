"""usage: summary.py a.pkl b.pkl ..."""
import pickle,sys,collections
W={};C=collections.Counter();S=collections.Counter();V=collections.Counter()
for f in sys.argv[1:]:
    w,c,s,v=pickle.load(open(f,'rb')); C+=c;S+=s;V+=v
    for k,x in w.items():
        if x[0]>W.get(k,(0,))[0]: W[k]=x
print('total',sum(C.values()))
for k in sorted(C): print(f'{k[0]:16}{k[1]:6}{k[2]:10} n={C[k]:6} worst={float(W[k][0]) if k in W else 0:9.3f} models>1.01: {V[k]:3}', W[k][1:] if k in W and W[k][0]>1.01 else '')
print('SKIP'); [print('  ',v,k) for k,v in sorted(S.items())]
