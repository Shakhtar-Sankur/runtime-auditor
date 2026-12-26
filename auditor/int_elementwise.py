"""First probe: elementwise integer and rounding ops on edge values, MLX (Apple) and ONNX Runtime (Microsoft) against
exact Python-integer answers. Values whose exact result does not fit the type are reported separately: the
specifications leave integer overflow undefined or wrapping, so those are not treated as errors."""
import numpy as np, collections, math
import mlx.core as mx, onnxruntime as ort
from onnx import helper as H, TensorProto as TP
mx.set_default_device(mx.cpu); ort.set_default_logger_severity(4)
TY = {'int8':TP.INT8,'uint8':TP.UINT8,'int16':TP.INT16,'uint16':TP.UINT16,'int32':TP.INT32,'uint32':TP.UINT32,'int64':TP.INT64,'uint64':TP.UINT64}
def edges(t):
    i = np.iinfo(t); v = {i.min, i.min+1, -128, -127, -7, -3, -2, -1, 0, 1, 2, 3, 7, 127, 128, 255, i.max//2, i.max-1, i.max, 2**24+1, 2**31-1, 2**53+1}
    return [x for x in sorted(v) if i.min <= x <= i.max]
def onnx1(op, xs, t, **a):
    n = [f'x{k}' for k in range(len(xs))]
    g = H.make_graph([H.make_node(op, n, ['y'], **a)], 'g', [H.make_tensor_value_info(k, TY[t], [None]) for k in n], [H.make_tensor_value_info('y', TY[t], [None])])
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 21)], ir_version=10)
    return ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider']).run(None, dict(zip(n, xs)))[0]
trunc = lambda a, b: abs(a)//abs(b)*(1 if (a<0)==(b<0) else -1)
BIN = {'add':(lambda a,b:a+b,'Add',mx.add),'sub':(lambda a,b:a-b,'Sub',mx.subtract),'mul':(lambda a,b:a*b,'Mul',mx.multiply),
 'max':(max,'Max',mx.maximum),'min':(min,'Min',mx.minimum),'mod(python)':(lambda a,b:a%b,'Mod',mx.remainder),
 'div(trunc)':(trunc,'Div',None),'div(floor)':(lambda a,b:a//b,None,mx.floor_divide)}
UN = {'abs':(abs,'Abs',mx.abs),'neg':(lambda a:-a,'Neg',mx.negative),'sign':(lambda a:(a>0)-(a<0),'Sign',mx.sign)}
tot = collections.Counter(); bad = collections.defaultdict(list); skip = collections.Counter()
for t in TY:
    e = edges(t); A, B = (np.array(z, dtype=t) for z in zip(*[(a,b) for a in e for b in e])); i = np.iinfo(t)
    for name, (f, on, mf) in {**BIN, **UN}.items():
        un = name in UN
        idx = [k for k in range(len(A)) if un or not (int(A[k]) == i.min and i.min < 0 and int(B[k]) == -1 and ('div' in name or 'mod' in name)) and not (('div' in name or 'mod' in name) and int(B[k]) == 0)]
        a, b = A[idx], B[idx]; ex = [f(int(x)) if un else f(int(x), int(y)) for x, y in zip(a, b)]
        for eng in ('MLX','ORT'):
            if (eng == 'MLX' and mf is None) or (eng == 'ORT' and on is None): continue
            try:
                r = (np.array(mf(mx.array(a)) if un else mf(mx.array(a), mx.array(b))) if eng == 'MLX' else onnx1(on, [a] if un else [a, b], t))
            except Exception as x: skip[eng, name, t, str(x).split('\n')[0][:70]] += 1; continue
            if r.dtype != np.dtype(t): skip[eng, name, t, f'returns {r.dtype}'] += 1
            for k, x in enumerate(ex):
                if i.min <= x <= i.max:
                    tot[eng] += 1
                    if not (float(r[k]).is_integer() and int(r[k]) == x): bad[eng, name, t].append((int(a[k]),) + (() if un else (int(b[k]),)) + (x, r[k].item()))
print('checked', dict(tot)); print('\nWRONG (exact answer fits the type):')
for k, v in bad.items(): print(' ', k, len(v), 'e.g. (inputs.., exact, got)', v[:3])
print('\nnot run / other type:'); [print('  ', k) for k in list(skip)[:14]]
