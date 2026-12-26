"""Second probe. Every answer is computed with Python integers / Fractions. usage: int_shapes.py mlx|ort [seed]"""
import sys, collections, numpy as np
from fractions import Fraction as F
eng, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(seed); INT = ['int8','uint8','int16','uint16','int32','uint32','int64','uint64']
if eng == 'mlx':
    import mlx.core as mx; mx.set_default_device(mx.cpu); D = {t: getattr(mx, t) for t in INT+['float32','float16']}
    M = lambda a: mx.array(a)
    def run(op, xs, p, tout):
        a = [M(x) for x in xs]
        r = {'sum':lambda:mx.sum(a[0],axis=p['ax']),'prod':lambda:mx.prod(a[0],axis=p['ax']),'max':lambda:mx.max(a[0],axis=p['ax']),'min':lambda:mx.min(a[0],axis=p['ax']),
          'cumsum':lambda:mx.cumsum(a[0],axis=p['ax'],reverse=p.get('rev',False),inclusive=not p.get('exc',False)),'argmax':lambda:mx.argmax(a[0],axis=p['ax']),'argmin':lambda:mx.argmin(a[0],axis=p['ax']),
          'sort':lambda:mx.sort(a[0],axis=p['ax']),'less':lambda:a[0]<a[1],'equal':lambda:a[0]==a[1],'greater':lambda:a[0]>a[1],'pow':lambda:mx.power(a[0],a[1]),
          'shl':lambda:mx.left_shift(a[0],a[1]),'shr':lambda:mx.right_shift(a[0],a[1]),'and':lambda:mx.bitwise_and(a[0],a[1]),'xor':lambda:mx.bitwise_xor(a[0],a[1]),
          'cast':lambda:a[0].astype(D[tout]),'matmul':lambda:mx.matmul(a[0],a[1]),'clip':lambda:mx.clip(a[0],int(xs[1]),int(xs[2])),'mean':lambda:mx.mean(a[0],axis=p['ax']),'floordiv':lambda:a[0]//a[1]}[op]()
        return np.array(r)
else:
    import onnxruntime as ort; from onnx import helper as H, TensorProto as TP; ort.set_default_logger_severity(4)
    E = lambda t: getattr(TP, {'float32':'FLOAT','bool':'BOOL','float16':'FLOAT16'}.get(t, t.upper()))
    N = {'sum':'ReduceSum','prod':'ReduceProd','max':'ReduceMax','min':'ReduceMin','cumsum':'CumSum','argmax':'ArgMax','argmin':'ArgMin','sort':'TopK','less':'Less','equal':'Equal','greater':'Greater','pow':'Pow','shl':'BitShift','shr':'BitShift','and':'BitwiseAnd','xor':'BitwiseXor','cast':'Cast','matmul':'MatMul','clip':'Clip','mean':'ReduceMean'}
    def run(op, xs, p, tout):
        xs = [np.asarray(x) for x in xs]; at = {}
        if op in ('sum','prod','max','min','mean'): xs.append(np.array([p['ax']], np.int64)); at = dict(keepdims=0)
        if op == 'cumsum': xs.append(np.array(p['ax'], np.int64)); at = dict(reverse=int(p.get('rev',0)), exclusive=int(p.get('exc',0)))
        if op in ('argmax','argmin'): at = dict(axis=p['ax'], keepdims=0)
        if op == 'sort': xs.append(np.array([xs[0].shape[p['ax']]], np.int64)); at = dict(axis=p['ax'], largest=0)
        if op in ('shl','shr'): at = dict(direction='LEFT' if op == 'shl' else 'RIGHT')
        if op == 'cast': at = dict(to=E(tout))
        n = [f'x{i}' for i in range(len(xs))]; o = ['y','i'] if op == 'sort' else ['y']; ty = [tout,'int64']
        g = H.make_graph([H.make_node(N[op], n, o, **at)], 'g', [H.make_tensor_value_info(k, E(x.dtype.name), x.shape) for k, x in zip(n, xs)], [H.make_tensor_value_info(k, E(t), None) for k, t in zip(o, ty)])
        m = H.make_model(g, opset_imports=[H.make_opsetid('', 21)], ir_version=10)
        return ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider']).run(None, dict(zip(n, xs)))[0]
def rnd(t, sh, lim=None):
    i = np.iinfo(t); lo, hi = (i.min, i.max) if lim is None else (max(i.min, -lim), min(i.max, lim))
    a = rng.integers(lo, hi, sh, dtype=t, endpoint=True); m = rng.random(sh)
    a[m < .08] = lo; a[(m > .08) & (m < .16)] = hi; return a
tot = collections.Counter(); bad = collections.defaultdict(list); skip = {}
def check(op, xs, p, exact, tout, tag):
    """exact: object array of Python ints/Fractions/bools, None where the exact answer does not fit the output type"""
    try: r = run(op, xs, p, tout)
    except Exception as e: skip[op, tag] = str(e).split('\n')[0][:110]; return
    if r.shape != exact.shape: bad[op, tag].append(('SHAPE', exact.shape, r.shape)); return
    if r.dtype != np.dtype(tout) and op not in ('argmax','argmin'): skip[op, tag] = f'returned {r.dtype}'
    for ix in np.ndindex(exact.shape):
        x = exact[ix]
        if x is None: continue
        tot[op] += 1; got = r[ix].item()
        if not got == x: bad[op, tag].append((p, xs[0].shape, ix, [str(z[ix]) for z in xs if getattr(z,'shape',None) == exact.shape], str(x), str(got)))
fit = lambda x, t: x if np.iinfo(t).min <= x <= np.iinfo(t).max else None
O = lambda sh, f: (lambda a: ([a.__setitem__(ix, f(ix)) for ix in np.ndindex(sh)], a)[1])(np.empty(sh, object))
def reduce_exact(a, ax, f, t):
    b = np.moveaxis(a, ax, -1); return O(b.shape[:-1], lambda ix: fit(f([int(v) for v in b[ix]]), t))
from math import prod
for t in INT:
    i = np.iinfo(t); hi = i.max
    for sh in ((1,),(7,),(33,),(130,),(5,17),(17,5),(3,4,19),(2,70,3)):
        for ax in range(len(sh)):
            n = sh[ax]; a = rnd(t, sh); s = rnd(t, sh, max(1, hi//n))
            for op, x, f in (('sum',s,sum),('max',a,max),('min',a,min),('argmax',a,lambda v:v.index(max(v))),('argmin',a,lambda v:v.index(min(v)))):
                tout = 'int64' if op[:3] == 'arg' else t; check(op, [x], dict(ax=ax), reduce_exact(x, ax, f, tout), tout, t)
            q = rnd(t, sh, 2); check('prod', [q], dict(ax=ax), reduce_exact(q, ax, prod, t), t, t)
            b = np.moveaxis(a, ax, -1); so = np.empty(b.shape, object)
            for ix in np.ndindex(b.shape[:-1]): so[ix] = sorted(int(v) for v in b[ix])
            check('sort', [a], dict(ax=ax), np.moveaxis(so, -1, ax), t, t)
            for rev in (0,1):
                for exc in (0,1):
                    b = np.moveaxis(s, ax, -1); c = np.empty(b.shape, object)
                    for ix in np.ndindex(b.shape[:-1]):
                        v = [int(z) for z in b[ix]]; v = v[::-1] if rev else v; r = [sum(v[:k+1-exc]) for k in range(n)]; c[ix] = [fit(z, t) for z in (r[::-1] if rev else r)]
                    check('cumsum', [s], dict(ax=ax, rev=bool(rev), exc=bool(exc)), np.moveaxis(c, -1, ax), t, t)
    for sh in ((1,),(9,),(67,),(5,37)):
        a, b = rnd(t, sh), rnd(t, sh); b[rng.random(sh) < .3] = 0; e = rng.random(sh) < .3; b[e] = a[e]
        for op, f in (('less',lambda x,y:x<y),('equal',lambda x,y:x==y),('greater',lambda x,y:x>y)): check(op, [a,b], {}, O(sh, lambda ix: f(int(a[ix]), int(b[ix]))), 'bool', t)
        for op, f in (('and',lambda x,y:x&y),('xor',lambda x,y:x^y)): check(op, [a,b], {}, O(sh, lambda ix: f(int(a[ix]), int(b[ix]))), t, t)
        k = rng.integers(0, i.bits, sh).astype(t)
        check('shr', [a,k], {}, O(sh, lambda ix: int(a[ix]) >> int(k[ix])), t, t)
        check('shl', [a,k], {}, O(sh, lambda ix: fit(int(a[ix]) << int(k[ix]), t)), t, t)
        g = rnd(t, sh, 12); h = rng.integers(0, 14, sh).astype(t); check('pow', [g,h], {}, O(sh, lambda ix: fit(int(g[ix])**int(h[ix]), t)), t, t)
        big = rnd(t, sh); z = rng.integers(0, 3, sh).astype(t); check('pow', [big,z], {}, O(sh, lambda ix: fit(int(big[ix])**int(z[ix]), t)), t, t+' large base')
        lo, up = sorted((int(x) for x in rnd(t, (2,)))); check('clip', [a, np.array(lo,t), np.array(up,t)], {}, O(sh, lambda ix: min(max(int(a[ix]),lo),up)), t, t)
        for u in INT: check('cast', [a], {}, O(sh, lambda ix: fit(int(a[ix]), u)), u, f'{t}->{u}')
        f32 = rng.uniform(-1.2*hi, 1.2*hi, sh).astype('f4'); f32[rng.random(sh) < .3] = np.float32(rng.uniform(-9, 9))
        check('cast', [f32], {}, O(sh, lambda ix: fit(int(F(float(f32[ix]))), t)), t, f'float32->{t}')
        check('cast', [a], {}, O(sh, lambda ix: (lambda v: float(np.float32(v)) if abs(v) < 2**53 else None)(int(a[ix]))), 'float32', f'{t}->float32')
    for (m,k,n) in ((1,1,1),(5,7,3),(17,33,9)):
        L = max(1, int((hi//k)**.5)); a, b = rnd(t,(m,k),L), rnd(t,(k,n),L)
        check('matmul', [a,b], {}, O((m,n), lambda ix: fit(sum(int(x)*int(y) for x,y in zip(a[ix[0]], b[:,ix[1]])), t)), t, t)
print(eng, 'seed', seed, 'exact comparisons', sum(tot.values()), dict(tot))
for k, v in bad.items(): print('WRONG', k, len(v), *[str(z)[:190] for z in v[:2]], sep='\n    ')
print('NOT RUN'); [print('  ', k, v) for k, v in list(skip.items())[:40]]
