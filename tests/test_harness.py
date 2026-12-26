"""The auditor must accept a right answer and reject a planted wrong one."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'auditor'))
from fractions import Fraction as F
from lite import model, run, O, MODES
def add(mode):
    q = dict(shape=(1,4), t='int8'); a, b = np.array([[10,-20,127,-128]],np.int8), np.array([[1,2,3,4]],np.int8)
    r = run(model('ADD',[dict(q,scale=.5,zp=0),dict(q,scale=.25,zp=0),dict(q,scale=1.,zp=0)],[0,1],[2],O('AddOptions',potScaleInt16=False),version=2),[a,b],mode)
    return r, [F(1,2)*int(x)+F(1,4)*int(y) for x,y in zip(a[0],b[0])]
def test_hand_worked_add():          # 5.25, -9.5, 64.25, -63
    for m in MODES:
        r, ex = add(m); assert ex == [F(21,4),F(-19,2),F(257,4),F(-63)]; assert max(abs(int(g)-e) for g,e in zip(r[0],ex)) <= F(1,2), (m, r)
def test_planted_error_is_caught():
    for m in MODES:
        r, ex = add(m); r[0,2] += 2; assert max(abs(int(g)-e) for g,e in zip(r[0],ex)) > 1
if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
