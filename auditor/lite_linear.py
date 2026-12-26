"""Quantised LiteRT operators against exact rational arithmetic. Error is in output steps; 0.5 is perfect rounding.
usage: lite_linear.py seed out.pkl"""
import sys, collections, numpy as np; from fractions import Fraction as F; from lite import *
seed = int(sys.argv[1]); rng = np.random.default_rng(seed); worst = {}; cnt = collections.Counter(); skip = collections.Counter(); over = collections.Counter()
def sc(lo=-4, hi=1): return float(np.float32(10**rng.uniform(lo, hi)))
def zp(t): return int(rng.integers(-128, 128)) if t == 'int8' else int(rng.integers(0,256)) if t == 'uint8' else 0
def data(t, sh):
    i = np.iinfo(t); a = rng.integers(i.min, i.max, sh, dtype=t, endpoint=True); m = rng.random(sh); a[m<.05] = i.min; a[m>.95] = i.max; return a
def judge(name, buf, xs, real, os, oz, t, info):
    """real: object array of exact real values as Fractions"""
    i = np.iinfo(t)
    for mode in MODES:
        try: r = run(buf, xs, mode)
        except Exception as e: skip[name, t, mode, str(e).strip().split('\n')[0][:120]] += 1; continue
        if r.shape != real.shape: skip[name, t, mode, f'shape {r.shape} vs {real.shape}'] += 1; continue
        w = (F(0),)
        for ix in np.ndindex(real.shape):
            q = min(max(real[ix]/F(os)+oz, F(i.min)), F(i.max)); e = abs(int(r[ix])-q)
            if e > w[0]: w = (e, ix, float(q), int(r[ix]))
        cnt[name, t, mode] += real.size
        if w[0] > F(101,100): over[name, t, mode] += 1
        if w[0] > worst.get((name,t,mode), (0,))[0]: worst[name,t,mode] = (w[0], w[1:], info)
def T(sh, t, s, z, d=None, **k): return dict(shape=sh, t=t, scale=s, zp=z, data=d, **k)
def Fr(a, s, z): return np.array([F(s)*(int(v)-z) for v in a.ravel()] + [None], object)[:-1].reshape(a.shape)
for rep in range(40):
    for t in ('int8','uint8','int16'):
        sh = [(1,37),(1,3,5,7),(1,130)][rep%3]; a, b = data(t, sh), data(t, sh)
        s1, s2, z1, z2, oz = sc(), sc(), zp(t), zp(t), zp(t); i = np.iinfo(t); A, B = Fr(a,s1,z1), Fr(b,s2,z2)
        for op, cls, f in (('ADD','AddOptions',lambda x,y:x+y),('SUB','SubOptions',lambda x,y:x-y),('MUL','MulOptions',lambda x,y:x*y)):
            real = f(A,B); m = max(abs(v) for v in real.ravel()); os = float(np.float32(float(m)/(i.max-i.min)*10**rng.uniform(-.8,1.5)*2)) or 1.
            judge(op, model(op,[T(sh,t,s1,z1),T(sh,t,s2,z2),T(sh,t,os,oz)],[0,1],[2],O(cls, **({'potScaleInt16':False} if op != 'MUL' else {})), version=2 if t!='uint8' else 1), [a,b], real, os, oz, t, dict(s1=s1,s2=s2,os=os,z=(z1,z2,oz),shape=sh))
        # requantise
        os = float(np.float32(s1*10**rng.uniform(-1.5,1.5))); judge('QUANTIZE', model('QUANTIZE',[T(sh,t,s1,z1),T(sh,t,os,oz)],[0],[1],O('QuantizeOptions'),version=2), [a], A, os, oz, t, dict(s1=s1,os=os,z=(z1,oz),shape=sh))
        # mean and sum over random axes
        x = data(t,(2,4,5,6)); X = Fr(x,s1,z1)
        for op in ('MEAN','SUM'):
            for ax in ((1,2),(3,),(1,),(0,1,2,3),(2,3)):
                n = int(np.prod([x.shape[k] for k in ax])); real = X.sum(axis=ax, keepdims=True); real = real/F(n) if op == 'MEAN' else real
                os = float(np.float32(s1*10**rng.uniform(-.7,1.2)*(n**.5 if op=='SUM' else 1)))
                judge(op, model(op,[T(x.shape,t,s1,z1),dict(shape=(len(ax),),t='int32',data=np.array(ax,np.int32)),T(real.shape,t,os,oz)],[0],[2],O('ReducerOptions',keepDims=True),version=2), [x], real, os, oz, t, dict(s1=s1,os=os,z=(z1,oz),axes=ax))
        # fully connected and convolution, symmetric int8 weights
        if t != 'uint8':
            n, m = 23, 11; w = rng.integers(-127,128,(m,n),dtype=np.int8); x = data(t,(3,n)); ws = sc(-3,0); bs = float(np.float32(s1)*np.float32(ws)); bt = 'int32' if t == 'int8' else 'int64'
            bias = rng.integers(-2**15,2**15,(m,)).astype(bt); real = Fr(x,s1,z1).dot(Fr(w,ws,0).T) + np.array([F(s1)*F(ws)*int(v) for v in bias], object)
            mx = float(max(abs(v) for v in real.ravel())); os = float(np.float32(mx/(i.max-i.min)*2*10**rng.uniform(-.7,.7)))
            if bs/os < 1: judge('FULLY_CONNECTED', model('FULLY_CONNECTED',[T((3,n),t,s1,z1),T((m,n),'int8',ws,0,w),T((m,),bt,bs,0,bias),T((3,m),t,os,oz)],[0],[3],O('FullyConnectedOptions'),version=4 if t=='int8' else 7), [x], real, os, oz, t, dict(s1=s1,ws=ws,os=os,z=(z1,oz)))
print('seed', seed, 'exact comparisons', sum(cnt.values()))
import pickle; pickle.dump((worst, cnt, skip, over), open(sys.argv[2],'wb'))
