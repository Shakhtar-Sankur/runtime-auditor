"""LiteRT int16 AVERAGE_POOL_2D, MEAN and SUM add int16 values into an int32 total.
Every input value is the same, so the correct mean is that value: no reference implementation is needed.
Needs: pip install ai-edge-litert numpy flatbuffers"""
import os, sys, importlib.metadata as md
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'auditor'))
import numpy as np
from lite import model, run, O, MODES
def mean(op, t, v, h, w, mode):
    x = np.full((1, h, w, 1), v, t); q = dict(t=t, scale=1/128, zp=0); a, b = dict(shape=x.shape, **q), dict(shape=(1,1,1,1), **q)
    if op == 'AVERAGE_POOL_2D': m = model(op, [a, b], [0], [1], O('Pool2DOptions', padding=1, strideW=1, strideH=1, filterWidth=w, filterHeight=h), version={'int8':2,'int16':3,'uint8':1}[t])
    else: m = model(op, [a, dict(shape=(2,), t='int32', data=np.array([1,2], np.int32)), b], [0], [2], O('ReducerOptions', keepDims=True), version=2)
    return int(run(m, [x], mode).item())
if __name__ == '__main__':
    print('ai-edge-litert', md.version('ai-edge-litert'))
    print(f"{'operator':17}{'type':7}{'every pixel':>12}{'H x W':>14}{'pixels':>10}   mean returned (reference, optimised, xnnpack)")
    rows = [('int16',-32768,256,256),('int16',32767,2,32769),('int16',16384,512,512),('int16',8000,512,512),('int16',8200,512,512),('int8',-128,4096,4096),('int8',-128,4096,4097),('uint8',255,2902,2901),('uint8',255,2902,2903)]
    for t, v, h, w in rows:
        for op in ('AVERAGE_POOL_2D', 'MEAN'):
            r = [mean(op, t, v, h, w, m) for m in MODES]; bad = [abs(x-v) > 1 for x in r]
            print(f"{op:17}{t:7}{v:12}{f'{h} x {w}':>14}{h*w:10}   {r}{'   WRONG' if any(bad) else ''}")
