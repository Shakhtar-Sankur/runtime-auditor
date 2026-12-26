"""Reductions over image-sized tensors: does the internal accumulator overflow? Exact answer by integer sums. usage: lite_large.py int8|uint8|int16"""
import sys, numpy as np; from fractions import Fraction as F; from lite import *
t = sys.argv[1]; i = np.iinfo(t); z = 0 if t == 'int16' else 3; s = .01
for hw in ((64,64),(256,256),(257,256),(320,320),(512,512),(1024,1024)):
    for level in (.1,.5,.99):
        x = np.full((1,*hw,2), int(i.max*level), t); x[...,1] = int(i.min*level) if i.min < 0 else 1
        for op in ('MEAN','AVERAGE_POOL_2D','SUM'):
            real = [F(int(x[...,c].astype(np.int64).sum()) - z*x[...,c].size) * F(np.float32(s).item()) for c in (0,1)]
            if op != 'SUM': real = [r/(hw[0]*hw[1]) for r in real]
            os = s if op != 'SUM' else float(np.float32(float(max(map(abs,real)))/(i.max*.9)))
            sh = (1,1,1,2); out = dict(shape=sh,t=t,scale=os,zp=z); inn = dict(shape=x.shape,t=t,scale=s,zp=z)
            if op == 'AVERAGE_POOL_2D': b = model(op,[inn,out],[0],[1],O('Pool2DOptions',padding=1,strideW=1,strideH=1,filterWidth=hw[1],filterHeight=hw[0]),version=2 if t=='int8' else 3 if t=='int16' else 1)
            else: b = model(op,[inn,dict(shape=(2,),t='int32',data=np.array([1,2],np.int32)),out],[0],[2],O('ReducerOptions',keepDims=True),version=2 if t!='int16' else 3)
            ex = [round(float(min(max(r/F(np.float32(os).item())+z, i.min), i.max)),2) for r in real]
            for mode in MODES:
                try: r = run(b,[x],mode).ravel().tolist()
                except Exception as e: r = str(e).split('\n')[0][:90]
                if isinstance(r,str) or max(abs(a-b) for a,b in zip(r,ex)) > 1.01: print('WRONG' if not isinstance(r,str) else 'ERROR', op, t, hw, 'level', level, mode, 'exact', ex, 'got', r)
print('done', t)
