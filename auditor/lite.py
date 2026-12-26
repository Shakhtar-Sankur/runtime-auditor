"""Builds one-operator LiteRT models in memory and runs them on the reference kernels, the optimised built-in kernels, and XNNPACK."""
import numpy as np, flatbuffers
from ai_edge_litert import schema_py_generated as S
from ai_edge_litert.interpreter import Interpreter, OpResolverType as R
TT = {'int8':S.TensorType.INT8,'uint8':S.TensorType.UINT8,'int16':S.TensorType.INT16,'int32':S.TensorType.INT32,'int64':S.TensorType.INT64,'float32':S.TensorType.FLOAT32,'bool':S.TensorType.BOOL}
MODES = {'reference':R.BUILTIN_REF,'optimised':R.BUILTIN_WITHOUT_DEFAULT_DELEGATES,'xnnpack':R.BUILTIN}
def model(op, tensors, inputs, outputs, opt=None, version=1, opin=None):
    """tensors: list of dict(shape, t, scale, zp, data)"""
    m = S.ModelT(); m.version = 3; m.buffers = [S.BufferT()]; g = S.SubGraphT(); g.tensors = []
    for k, d in enumerate(tensors):
        t = S.TensorT(); t.name = f't{k}'.encode(); t.shape = np.array(d['shape'], np.int32); t.type = TT[d['t']]; t.buffer = 0
        if d.get('data') is not None:
            b = S.BufferT(); b.data = np.frombuffer(np.ascontiguousarray(d['data']).tobytes(), np.uint8); m.buffers.append(b); t.buffer = len(m.buffers)-1
        if d.get('scale') is not None:
            q = S.QuantizationParametersT(); q.scale = np.atleast_1d(np.float32(d['scale'])); q.zeroPoint = np.atleast_1d(np.int64(d['zp'])); q.quantizedDimension = d.get('qd', 0); t.quantization = q
        g.tensors.append(t)
    c = S.OperatorCodeT(); code = getattr(S.BuiltinOperator, op); c.builtinCode = code; c.deprecatedBuiltinCode = min(code, 127); c.version = version; m.operatorCodes = [c]
    o = S.OperatorT(); o.opcodeIndex = 0; o.inputs = np.array(opin or [i for i in range(len(tensors)) if i not in outputs], np.int32); o.outputs = np.array(outputs, np.int32)
    if opt is not None: o.builtinOptions = opt; o.builtinOptionsType = getattr(S.BuiltinOptions, type(opt).__name__[:-1])
    g.operators = [o]; g.inputs = np.array(inputs, np.int32); g.outputs = np.array(outputs, np.int32); m.subgraphs = [g]
    f = flatbuffers.Builder(1024); f.Finish(m.Pack(f), b'TFL3'); return bytes(f.Output())
def run(buf, xs, mode, threads=1):
    it = Interpreter(model_content=buf, experimental_op_resolver_type=MODES[mode], num_threads=threads); it.allocate_tensors()
    for d, x in zip(it.get_input_details(), xs): it.set_tensor(d['index'], x)
    it.invoke(); return it.get_tensor(it.get_output_details()[0]['index']).copy()
def O(cls, **k):
    o = getattr(S, cls+'T')(); [setattr(o, a, b) for a, b in k.items()]; return o
