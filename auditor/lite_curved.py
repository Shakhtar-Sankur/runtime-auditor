"""Curved functions, integer division, convolution, pooling, matmul. usage: lite_curved.py seed out.pkl"""
import sys, collections, math, pickle, numpy as np; from fractions import Fraction as F; from lite import *
seed = int(sys.argv[1]); rng = np.random.default_rng(100+seed); worst = {}; cnt = collections.Counter(); skip = collections.Counter(); over = collections.Counter()
def data(t, sh):
    i = np.iinfo(t); a = rng.integers(i.min, i.max, sh, dtype=t, endpoint=True); m = rng.random(sh); a[m<.05] = i.min; a[m>.95] = i.max; return a
sc = lambda lo=-3, hi=0: float(np.float32(10**rng.uniform(lo,hi))); zp = lambda t: int(rng.integers(-128,128)) if t=='int8' else int(rng.integers(0,256)) if t=='uint8' else 0
T = lambda sh,t,s,z,d=None,**k: dict(shape=sh,t=t,scale=s,zp=z,data=d,**k)
def judge(name, buf, xs, real, os, oz, t, info, lim=1.01, exact=False):
    """real: float64 (accurate far beyond one output step) or exact integers"""
    i = np.iinfo(t)
    for mode in MODES:
        try: r = run(buf, xs, mode)
        except Exception as e: skip[name,t,mode,str(e).strip().split('\n')[0][:130]] += 1; continue
        if r.shape != real.shape: skip[name,t,mode,f'shape {r.shape} vs {real.shape}'] += 1; continue
        q = real if exact else np.clip(real/np.float64(np.float32(os))+oz, i.min, i.max); e = np.abs(r.astype(q.dtype)-q) if not exact else (r != real).astype(float); k = np.unravel_index(np.argmax(e), e.shape)
        cnt[name,t,mode] += real.size; over[name,t,mode] += bool(e.max() > lim)
        if e.max() > worst.get((name,t,mode),(0,))[0]: worst[name,t,mode] = (float(e.max()), tuple(int(v) for v in k), float(q[k]), int(r[k]), info, [int(x.ravel()[0]) if x.shape != r.shape else int(x[k]) for x in xs])
gelu = np.vectorize(lambda v: v*.5*(1+math.erf(v/2**.5)))
UN = {'LOGISTIC':(lambda x:1/(1+np.exp(-x)),None,(1/256,-128)),'TANH':(np.tanh,None,(1/128,0)),'ELU':(lambda x:np.where(x<0,np.expm1(x),x),None,None),'HARD_SWISH':(lambda x:x*np.clip(x+3,0,6)/6,'HardSwishOptions',None),
 'LEAKY_RELU':(None,None,None),'ABS':(np.abs,'AbsOptions',None),'SQRT':(np.sqrt,None,None),'RSQRT':(lambda x:1/np.sqrt(x),None,None),'EXP':(np.exp,'ExpOptions',None),'LOG':(np.log,None,None),'GELU':(gelu,'GeluOptions',None),'RELU':(lambda x:np.maximum(x,0),None,None),'RELU6':(lambda x:np.clip(x,0,6),None,None),'RELU_N1_TO_1':(lambda x:np.clip(x,-1,1),None,None),'NEG':(np.negative,'NegOptions','same')}
for rep in range(30):
    for t in ('int8','uint8','int16'):
        i = np.iinfo(t); sh = (1,257)
        for op,(f,cls,fix) in UN.items():
            s = sc(-2.5,-.7) if t != 'int16' else float(2.**-rng.integers(10,14)); z = zp(t); a = data(t,sh); x = (a.astype(float)-z)*np.float64(np.float32(s)); at = {}; opt = O(cls) if cls else None
            if op in ('SQRT','RSQRT','LOG'): z = i.min if t != 'int16' else 0; a = np.where(a <= z, z+1, a).astype(t); x = (a.astype(float)-z)*np.float64(np.float32(s))
            if op == 'EXP': s = min(s, 8/(i.max-i.min)); x = (a.astype(float)-z)*np.float64(np.float32(s))
            if op == 'LEAKY_RELU': al = float(np.float32(rng.uniform(.01,1.5)))*(1 if rng.random()<.8 else -1); opt = O('LeakyReluOptions',alpha=al); y = np.where(x<0,al*x,x)
            else: y = f(x)
            if fix == 'same': os,oz = s,z
            elif fix: os,oz = (fix[0], fix[1]+(128 if t=='uint8' else 0)) if t != 'int16' else (2.**-15,0)
            else:
                lo,hi = min(0,y.min()),max(0,y.max()); os = float(np.float32((hi-lo or 1.)/(i.max-i.min)*rng.uniform(.7,2))) if t!='int16' else float(np.float32((max(-lo,hi) or 1.)/32767*rng.uniform(1,2))); oz = int(np.clip(round(i.min-lo/os),i.min,i.max)) if t!='int16' else 0
            judge(op, model(op,[T(sh,t,s,z),T(sh,t,os,oz)],[0],[1],opt,version=2), [a], y, os, oz, t, dict(s=s,os=os,z=(z,oz),**({'alpha':al} if op=='LEAKY_RELU' else {})))
        # squared difference, softmax
        a,b = data(t,sh),data(t,sh); s1,s2,z1,z2 = sc(-2.5,-1),sc(-2.5,-1),zp(t),zp(t); A,B = (a.astype(float)-z1)*np.float64(np.float32(s1)),(b.astype(float)-z2)*np.float64(np.float32(s2)); y = (A-B)**2; os = float(np.float32(y.max()/(i.max-i.min)*rng.uniform(.5,2))); oz = i.min if t!='int16' else 0
        judge('SQUARED_DIFFERENCE', model('SQUARED_DIFFERENCE',[T(sh,t,s1,z1),T(sh,t,s2,z2),T(sh,t,os,oz)],[0,1],[2],O('SquaredDifferenceOptions'),version=2), [a,b], y, os, oz, t, dict(s1=s1,s2=s2,os=os,z=(z1,z2,oz)))
        a = data(t,(3,11)); s1 = sc(-3,-.5) if t!='int16' else sc(-4.5,-3); beta = float(np.float32(rng.uniform(.3,2))); A = (a.astype(float))*np.float64(np.float32(s1))*beta; y = np.exp(A-A.max(1,keepdims=True)); y /= y.sum(1,keepdims=True); os,oz = (1/256,i.min) if t!='int16' else (2.**-15,0)
        judge('SOFTMAX', model('SOFTMAX',[T((3,11),t,s1,zp(t)),T((3,11),t,os,oz)],[0],[1],O('SoftmaxOptions',beta=beta),version=2), [a], y, os, oz, t, dict(s=s1,beta=beta))
        # average pooling with fused activation off, padding SAME (count excludes padding)
        a = data(t,(1,9,8,3)); z = zp(t); fh,fw = int(rng.integers(1,6)),int(rng.integers(1,6)); s1=sc(); A = a.astype(float)-z; H,W = 9-fh+1,8-fw+1; y = np.array([[[A[0,r:r+fh,c:c+fw,k].mean() for k in range(3)] for c in range(W)] for r in range(H)])[None]*np.float64(np.float32(s1))
        judge('AVERAGE_POOL_2D', model('AVERAGE_POOL_2D',[T(a.shape,t,s1,z),T(y.shape,t,s1,z)],[0],[1],O('Pool2DOptions',padding=1,strideW=1,strideH=1,filterWidth=fw,filterHeight=fh),version={'int8':2,'int16':3,'uint8':1}[t]), [a], y, s1, z, t, dict(f=(fh,fw),z=z))
        if t != 'uint8':
            # per-channel convolution and depthwise; batch matmul
            a = data(t,(1,7,6,4)); z1,oz = zp(t),zp(t); s1 = sc(); bt = 'int32' if t=='int8' else 'int64'; X = a[0].astype(np.int64)-z1
            for op in ('CONV_2D','DEPTHWISE_CONV_2D'):
                oc = 5 if op=='CONV_2D' else 8; w = rng.integers(-127,128,(oc,3,2,4) if op=='CONV_2D' else (1,3,2,oc),dtype=np.int8); ws = np.float32(10**rng.uniform(-3,-1,oc)); bs = np.float32(s1)*ws
                acc = np.array([[[(X[r:r+3,c:c+2,:]*w[k].astype(int)).sum() if op=='CONV_2D' else (X[r:r+3,c:c+2,k//2]*w[0,:,:,k].astype(int)).sum() for k in range(oc)] for c in range(5)] for r in range(5)])[None]
                y = acc*(np.float64(np.float32(s1))*ws.astype(float)); os = float(np.float32(np.abs(y).max()/(i.max-i.min)*2*10**rng.uniform(-.6,.6)))
                if (bs/os).max() < 1:
                    opt = O('Conv2DOptions',padding=1,strideW=1,strideH=1,dilationWFactor=1,dilationHFactor=1) if op=='CONV_2D' else O('DepthwiseConv2DOptions',padding=1,strideW=1,strideH=1,depthMultiplier=2,dilationWFactor=1,dilationHFactor=1)
                    judge(op, model(op,[T(a.shape,t,s1,z1),T(w.shape,'int8',ws,np.zeros(oc),w,qd=0 if op=='CONV_2D' else 3),T((oc,),bt,bs,np.zeros(oc),np.zeros(oc,bt)),T(y.shape,t,os,oz)],[0],[3],opt,version={'int8':3,'int16':4}[t] if op=='CONV_2D' else {'int8':3,'int16':5}[t]), [a], y, os, oz, t, dict(s1=s1,os=os,z=(z1,oz)))
            a,b = data(t,(2,5,9)),data(t,(2,9,4)); z1,z2,oz = zp(t),zp(t),zp(t); s1,s2 = sc(),sc(); y = np.matmul(a.astype(float)-z1,b.astype(float)-z2)*(np.float64(np.float32(s1))*np.float64(np.float32(s2))); os = float(np.float32(np.abs(y).max()/(i.max-i.min)*2*10**rng.uniform(-.6,.6)))
            judge('BATCH_MATMUL', model('BATCH_MATMUL',[T(a.shape,t,s1,z1),T(b.shape,t,s2,z2),T(y.shape,t,os,oz)],[0,1],[2],O('BatchMatMulOptions'),version=2 if t=='int8' else 3), [a,b], y, os, oz, t, dict(s1=s1,s2=s2,os=os,z=(z1,z2,oz)))
    # plain integers: exact answers
    for t in ('int8','int16','int32','int64','uint8'):
        i = np.iinfo(t); a,b = data(t,(1,61)),data(t,(1,61)); b[rng.random((1,61))<.5] = 3; b[b==0] = 1; b[(a==i.min)&(b==(-1 if i.min<0 else 1))] = 2; pa,pb = [int(v) for v in a[0]],[int(v) for v in b[0]]
        for op,cls,f in (('FLOOR_DIV','FloorDivOptions',lambda x,y:x//y),('FLOOR_MOD','FloorModOptions',lambda x,y:x%y),('DIV','DivOptions',lambda x,y:abs(x)//abs(y)*(1 if (x<0)==(y<0) else -1)),('MAXIMUM','MaximumMinimumOptions',max),('MINIMUM','MaximumMinimumOptions',min)):
            if op == 'DIV' and t != 'int32': continue  # small types are only supported as quantised DIV
            judge(op+' plain', model(op,[dict(shape=(1,61),t=t)]*2+[dict(shape=(1,61),t=t)],[0,1],[2],O(cls),version=2 if op!='DIV' else 2), [a,b], np.array([[f(x,y) for x,y in zip(pa,pb)]],t), 1,0,t,{}, .5, True)
        n = data(t,(3,50))//np.array(50,t); 
        for op in ('SUM','REDUCE_MAX','REDUCE_MIN','REDUCE_PROD'):
            if op == 'SUM' and t not in ('int32','int64'): continue  # small types are only supported as quantised SUM
            q = n if op!='REDUCE_PROD' else (rng.integers(0,3,(3,6)).astype(t)); ex = [ {'SUM':sum,'REDUCE_MAX':max,'REDUCE_MIN':min,'REDUCE_PROD':math.prod}[op]([int(v) for v in r]) for r in q]
            judge(op+' plain', model(op,[dict(shape=q.shape,t=t),dict(shape=(1,),t='int32',data=np.array([1],np.int32)),dict(shape=(3,),t=t)],[0],[2],O('ReducerOptions',keepDims=False),version=2), [q], np.array(ex,t), 1,0,t,{}, .5, True)
print('seed', seed, 'comparisons', sum(cnt.values())); pickle.dump((worst,cnt,skip,over), open(sys.argv[2],'wb'))
