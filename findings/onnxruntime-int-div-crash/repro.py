"""ONNX Runtime CPU: integer Div of the most negative value by -1 kills the process (x86-64).
Each case runs in its own process. Needs: pip install onnxruntime onnx numpy"""
import subprocess, sys, signal, importlib.metadata as md
C = """import numpy as np, onnxruntime as ort; from onnx import helper as H, TensorProto as T
t='{t}'; E=getattr(T,t.upper()); g=H.make_graph([H.make_node('{op}',['a','b'],['y'])],'g',[H.make_tensor_value_info(n,E,[None]) for n in 'ab'],[H.make_tensor_value_info('y',E,[None])])
m=H.make_model(g,opset_imports=[H.make_opsetid('',21)],ir_version=10)
print(ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider']).run(None,dict(a=np.array([{a}],t),b=np.array([{b}],t)))[0][0])"""
print('onnxruntime', md.version('onnxruntime'))
for t in ('int8','int16','int32','int64'):
    lo = -2**(int(t[3:])-1)
    for op, a, b in (('Div',lo,-1),('Mod',lo,-1),('Div',7,0)):
        p = subprocess.run([sys.executable,'-c',C.format(t=t,op=op,a=a,b=b)],capture_output=True,text=True)
        print(f'{t:6}{op}({a}, {b}) ->', p.stdout.strip() if p.returncode == 0 else 'process killed by '+signal.Signals(-p.returncode).name if p.returncode < 0 else 'clean error: '+('Integer division by zero' if 'by zero' in p.stderr else p.stderr[-80:]))
